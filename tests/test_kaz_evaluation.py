import numpy as np
import pytest
import torch

from src.eval import belief_probe, evaluate_all


class FakeActor:
    def __init__(self, *args, **kwargs):
        self.hidden_inputs = []
        self.metric_values = iter(((0.2, 0.4), (0.4, 0.6), (0.6, 0.8)))

    def eval(self):
        return self

    def load_state_dict(self, state_dict):
        pass

    def init_hidden(self, batch_size):
        return torch.zeros(1, batch_size, 1)

    def encode_and_comm(self, obs, hidden):
        self.hidden_inputs.append(float(hidden[0, 0, 0]))
        hidden = hidden + 1
        load, entropy = next(self.metric_values)
        return obs, hidden, {"msg_load": load, "attn_entropy": entropy}

    def policy_head(self, encoded):
        return torch.zeros(encoded.shape[0], encoded.shape[1], 2)


class FakeKAZEnv:
    possible_agents = ["agent_0", "agent_1"]

    def __init__(self, **kwargs):
        self.episode = -1
        self.steps = 0
        self.closed = False

    def reset(self, seed=None):
        self.episode += 1
        self.steps = 0
        obs = {agent: np.array([0.0], dtype=np.float32) for agent in self.possible_agents}
        infos = {agent: {"global_state": np.array([1.0, 2.0], dtype=np.float32)}
                 for agent in self.possible_agents}
        return obs, infos

    def step(self, actions):
        self.steps += 1
        if self.episode == 0:
            if self.steps > 1:
                raise AssertionError("mixed termination flags should end the episode")
            rewards = {"agent_0": 2.0, "agent_1": 4.0}
            terms = {"agent_0": True, "agent_1": False}
            truncs = {"agent_0": False, "agent_1": True}
        elif self.steps == 1:
            rewards = {"agent_0": 1.0, "agent_1": 3.0}
            terms = {agent: False for agent in self.possible_agents}
            truncs = {agent: False for agent in self.possible_agents}
        else:
            rewards = {"agent_0": 3.0, "agent_1": 5.0}
            terms = {agent: True for agent in self.possible_agents}
            truncs = {agent: False for agent in self.possible_agents}

        obs = {agent: np.array([0.0], dtype=np.float32) for agent in self.possible_agents}
        infos = {agent: {"global_state": np.array([1.0, 2.0], dtype=np.float32)}
                 for agent in self.possible_agents}
        return obs, rewards, terms, truncs, infos

    def close(self):
        self.closed = True


def install_rollout_fakes(monkeypatch, cfg):
    actor = FakeActor()
    env = FakeKAZEnv()
    monkeypatch.setattr(
        belief_probe.torch,
        "load",
        lambda *args, **kwargs: {
            "config": cfg,
            "obs_dim": 1,
            "state_dim": 2,
            "act_dim": 2,
            "actor_state_dict": {},
        },
    )
    monkeypatch.setattr(belief_probe, "SharedActor", lambda *args, **kwargs: actor)
    monkeypatch.setattr(belief_probe, "KAZVisibilityWrapper", lambda **kwargs: env)
    return actor, env


def kaz_config(max_cycles=5):
    return {
        "env": "kaz",
        "encoder": "gru",
        "comm": "attention",
        "n_agents": 2,
        "vis_radius": 0.35,
        "max_cycles": max_cycles,
        "gate_tau": 0.0,
    }


def test_shared_rollout_aggregates_rewards_metrics_and_resets_gru(monkeypatch):
    actor, env = install_rollout_fakes(monkeypatch, kaz_config())

    result = belief_probe.collect_evaluation_rollouts(
        "fake.pt", n_episodes=2, seed=999, max_cycles=5
    )

    assert result["returns"].tolist() == [3.0, 6.0]
    assert result["msg_load"] == pytest.approx(0.4)
    assert result["attn_entropy"] == pytest.approx(0.6)
    assert actor.hidden_inputs == [0.0, 0.0, 1.0]
    assert env.closed


def test_probe_dataset_keeps_its_existing_return_interface(monkeypatch):
    install_rollout_fakes(monkeypatch, kaz_config(max_cycles=5))

    embeddings, states, entropy, cfg = belief_probe.collect_probe_dataset(
        "fake.pt", n_episodes=2, seed=999
    )

    assert embeddings.shape == (6, 1)
    assert states.shape == (6, 2)
    assert entropy == pytest.approx(0.6)
    assert cfg["env"] == "kaz"


def test_actor_loader_supports_legacy_one_layer_mlp():
    config = {
        "env": "kaz",
        "encoder": "mlp",
        "comm": "no_comm",
        "n_agents": 4,
        "vis_radius": 0.35,
        "gate_tau": 0.0,
    }
    legacy_actor = belief_probe.SharedActor(
        obs_dim=3,
        n_agents=4,
        act_dim=6,
        comm_type="no_comm",
        encoder_type="mlp",
        state_dim=12,
    )
    legacy_actor.encoder = torch.nn.Sequential(
        torch.nn.Linear(7, legacy_actor.hid_dim), torch.nn.Tanh()
    )
    checkpoint = {
        "config": config,
        "obs_dim": 3,
        "state_dim": 12,
        "act_dim": 6,
        "actor_state_dict": legacy_actor.state_dict(),
    }

    loaded_actor = belief_probe.build_actor_from_checkpoint(checkpoint)

    assert loaded_actor.encoder[0].weight.shape == (32, 7)
    assert "encoder.2.weight" not in loaded_actor.state_dict()


def test_visibility_discovery_separates_horizons_and_excludes_gating(tmp_path, monkeypatch):
    checkpoints = {
        "kaz_no_comm_gru_N4_r0.35_seed42.pt": {
            "env": "kaz", "comm": "no_comm", "encoder": "gru", "n_agents": 4,
            "vis_radius": 0.35, "seed": 42, "gate_tau": 0.0,
            "max_cycles": 25, "episodes_per_update": 16,
        },
        "backup/kaz_no_comm_gru_N4_r0.35_seed42.pt": {
            "env": "kaz", "comm": "no_comm", "encoder": "gru", "n_agents": 4,
            "vis_radius": 0.35, "seed": 42, "gate_tau": 0.0,
            "max_cycles": 150, "episodes_per_update": 8,
        },
        "kaz_attention_gru_N4_r0.15_tau0.15_seed42.pt": {
            "env": "kaz", "comm": "attention", "encoder": "gru", "n_agents": 4,
            "vis_radius": 0.15, "seed": 42, "gate_tau": 0.15,
            "max_cycles": 25, "episodes_per_update": 16,
        },
    }
    path_configs = {}
    for relative_path, config in checkpoints.items():
        path = tmp_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        path_configs[path] = config

    monkeypatch.setattr(
        evaluate_all.torch,
        "load",
        lambda path, **kwargs: {
            "config": path_configs[path],
            "actor_state_dict": {},
        },
    )
    monkeypatch.setattr(evaluate_all, "build_actor_from_checkpoint", lambda checkpoint: object())

    groups, gated, incompatible = evaluate_all.discover_kaz_checkpoints(tmp_path)

    assert len(groups) == 2
    assert {(key[3], key[4]) for key in groups} == {(25, 16), (150, 8)}
    assert len(gated) == 1
    assert gated[0]["gate_tau"] == pytest.approx(0.15)
    assert incompatible == []


def test_visibility_sweep_report_lists_missing_paths_and_evaluation_settings(tmp_path, monkeypatch):
    key = (0.15, "no_comm", "gru", 25, 16, "GRU")
    groups = {key: {42: tmp_path / "kaz_no_comm_gru_N4_r0.15_seed42.pt"}}
    monkeypatch.setattr(
        evaluate_all,
        "discover_kaz_checkpoints",
        lambda checkpoint_dir: (groups, [], []),
    )
    monkeypatch.setattr(
        evaluate_all,
        "collect_evaluation_rollouts",
        lambda path, **kwargs: {
            "returns": np.array([1.0, 3.0]),
            "msg_load": 0.0,
            "attn_entropy": 0.0,
        },
    )
    report_path = tmp_path / "sweep.md"

    summary, evaluations, diagnostics = evaluate_all.eval_kaz_visibility_sweep(
        checkpoint_dir=tmp_path,
        report_path=report_path,
        n_episodes=2,
        workers=1,
    )

    assert summary[key]["iqm"] == pytest.approx(2.0)
    assert summary[key]["n_seeds"] == 1
    assert evaluations[key][42]["return"] == pytest.approx(2.0)
    assert diagnostics == {"gated": [], "incompatible": [], "failures": []}
    text = report_path.read_text()
    assert "40 episodes per checkpoint" not in text
    assert "2 episodes per checkpoint" in text
    assert "fixed 150-cycle" in text
    assert "kaz_no_comm_mlp_N4_r0.5_seed42.pt" in text
    assert "degenerate interval" in text


def test_kaz_checkpoint_validation_requires_all_exact_configs(tmp_path, monkeypatch):
    for comm, _, _ in evaluate_all.PROTOCOLS:
        for seed in range(42, 47):
            (tmp_path / f"kaz_{comm}_gru_N4_r0.35_seed{seed}.pt").touch()

    def load_config(path, **kwargs):
        match = __import__("re").fullmatch(
            r"kaz_(.+)_gru_N4_r0\.35_seed(\d+)\.pt", path.name
        )
        return {"config": {
            "env": "kaz",
            "encoder": "gru",
            "n_agents": 4,
            "vis_radius": 0.35,
            "comm": match.group(1),
            "seed": int(match.group(2)),
            "gate_tau": 0.0,
        }}

    monkeypatch.setattr(evaluate_all.torch, "load", load_config)
    paths = evaluate_all.validate_kaz_checkpoints(tmp_path)
    assert all(len(paths[comm]) == 5 for comm, _, _ in evaluate_all.PROTOCOLS)

    (tmp_path / "kaz_broadcast_gru_N4_r0.35_seed46.pt").unlink()
    with pytest.raises(FileNotFoundError, match="seed 46"):
        evaluate_all.validate_kaz_checkpoints(tmp_path)

    (tmp_path / "kaz_broadcast_gru_N4_r0.35_seed46.pt").touch()

    def mismatched_config(path, **kwargs):
        checkpoint = load_config(path, **kwargs)
        if path.name.endswith("seed46.pt"):
            checkpoint["config"]["encoder"] = "mlp"
        return checkpoint

    monkeypatch.setattr(evaluate_all.torch, "load", mismatched_config)
    with pytest.raises(ValueError, match="encoder='mlp'"):
        evaluate_all.validate_kaz_checkpoints(tmp_path)


def test_kaz_report_uses_seed_level_iqm_and_saves_settings(tmp_path, monkeypatch):
    paths = {comm: {seed: tmp_path / f"{comm}_{seed}.pt" for seed in range(42, 47)}
             for comm, _, _ in evaluate_all.PROTOCOLS}
    monkeypatch.setattr(evaluate_all, "validate_kaz_checkpoints", lambda _: paths)
    monkeypatch.setattr(
        evaluate_all,
        "collect_evaluation_rollouts",
        lambda path, **kwargs: {
            "returns": np.array([float(i) for i in range(40)]),
            "msg_load": 0.5,
            "attn_entropy": 0.75,
        },
    )
    report_path = tmp_path / "kaz-eval.md"

    summary, metadata = evaluate_all.eval_kaz(
        checkpoint_dir=tmp_path,
        report_path=report_path,
        n_episodes=40,
        seed=999,
        max_cycles=150,
    )

    assert summary["attention"]["n_seeds"] == 5
    assert summary["attention"]["iqm"] == pytest.approx(19.5)
    assert metadata["attention"]["msg_load"] == pytest.approx(0.5)
    text = report_path.read_text()
    assert "40 greedy episodes" in text
    assert "150 cycles" in text
    assert "999–1038" in text
    assert "95% CI" in text