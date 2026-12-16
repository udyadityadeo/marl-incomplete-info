import argparse
import numpy as np
import torch
import torch.nn as nn
from mpe2.simple_spread import simple_spread

from src.envs.visibility_wrapper import MPEVisibilityWrapper
from src.algos.mappo import SharedActor
from src.envs.kaz_wrapper import KAZVisibilityWrapper


def build_actor_from_checkpoint(ckpt):
    cfg = ckpt["config"]
    encoder_type = cfg.get("encoder", "mlp")
    actor = SharedActor(
        obs_dim=ckpt["obs_dim"],
        n_agents=cfg["n_agents"],
        act_dim=ckpt["act_dim"],
        comm_type=cfg["comm"],
        encoder_type=encoder_type,
        state_dim=ckpt["state_dim"],
        gate_tau=cfg.get("gate_tau", 0.0),
    )

    if encoder_type == "mlp" and "encoder.2.weight" not in ckpt["actor_state_dict"]:
        actor.encoder = nn.Sequential(
            nn.Linear(ckpt["obs_dim"] + cfg["n_agents"], actor.hid_dim),
            nn.Tanh(),
        )

    actor.load_state_dict(ckpt["actor_state_dict"])
    actor.eval()
    return actor


def _collect_rollout_data(
    ckpt_path: str,
    n_episodes: int,
    seed: int | None,
    max_cycles: int | None,
    collect_probe_data: bool,
):
    ckpt = torch.load(ckpt_path, weights_only=False)
    cfg = ckpt["config"]
    encoder_type = cfg.get("encoder", "mlp")
    actor = build_actor_from_checkpoint(ckpt)

    rollout_cycles = max_cycles if max_cycles is not None else cfg["max_cycles"]
    env_name = cfg.get("env", "simple_spread")
    if seed is None:
        seed = 9000 if env_name == "cpong" else 999
    if env_name == "kaz":
        env = KAZVisibilityWrapper(
            num_archers=2,
            num_knights=2,
            max_zombies=6,
            max_cycles=rollout_cycles,
            vis_radius=cfg["vis_radius"],
        )
        agent_ids = env.possible_agents
    elif env_name == "cpong":
        from src.envs.pong_wrapper import CoopPongVisibilityWrapper

        env = CoopPongVisibilityWrapper(
            max_cycles=rollout_cycles,
            vis_radius=cfg["vis_radius"],
        )
        agent_ids = env.agents
    else:
        base_env = simple_spread.parallel_env(
            N=cfg["n_agents"],
            max_cycles=rollout_cycles,
            continuous_actions=False,
        )
        env = MPEVisibilityWrapper(base_env, vis_radius=cfg["vis_radius"])
        agent_ids = env.agents

    embeddings, states = [], []
    returns, loads, entropies = [], [], []
    with torch.no_grad():
        for ep in range(n_episodes):
            obs_dict, infos = env.reset(seed=seed + ep)
            h_gru = actor.init_hidden(batch_size=1) if encoder_type == "gru" else None
            episode_return = 0.0

            for _ in range(rollout_cycles):
                obs_t = torch.as_tensor(
                    np.stack([obs_dict[a] for a in agent_ids]),
                    dtype=torch.float32,
                ).unsqueeze(0)

                post_comm, h_gru, comm_metrics = actor.encode_and_comm(obs_t, h_gru)
                loads.append(float(comm_metrics.get("msg_load", 0.0)))
                entropies.append(float(comm_metrics.get("attn_entropy", 0.0)))
                if collect_probe_data:
                    embeddings.append(post_comm.squeeze(0))
                    global_state = torch.as_tensor(
                        infos[agent_ids[0]]["global_state"], dtype=torch.float32
                    )
                    states.append(global_state.unsqueeze(0).expand(cfg["n_agents"], -1))

                logits = actor.policy_head(post_comm).squeeze(0)
                acts = torch.argmax(logits, dim=-1)
                act_dict = {a: int(acts[i].item()) for i, a in enumerate(agent_ids)}

                obs_dict, rewards, terms, truncs, infos = env.step(act_dict)
                episode_return += sum(rewards.values()) / cfg["n_agents"]
                if all(terms.get(a, False) or truncs.get(a, False) for a in agent_ids):
                    break
            returns.append(episode_return)

    if hasattr(env, "close"):
        env.close()
    else:
        env.env.close()

    if collect_probe_data:
        return torch.cat(embeddings, dim=0), torch.cat(states, dim=0), float(np.mean(entropies)), cfg
    return {
        "returns": np.asarray(returns, dtype=np.float64),
        "msg_load": float(np.mean(loads)),
        "attn_entropy": float(np.mean(entropies)),
        "config": cfg,
    }


def collect_probe_dataset(
    ckpt_path: str,
    n_episodes: int = 40,
    seed: int | None = None,
):
    return _collect_rollout_data(
        ckpt_path,
        n_episodes=n_episodes,
        seed=seed,
        max_cycles=None,
        collect_probe_data=True,
    )


def collect_evaluation_rollouts(
    ckpt_path: str,
    n_episodes: int = 40,
    seed: int = 999,
    max_cycles: int = 150,
):
    return _collect_rollout_data(
        ckpt_path,
        n_episodes=n_episodes,
        seed=seed,
        max_cycles=max_cycles,
        collect_probe_data=False,
    )


def evaluate_belief_recovery(ckpt_path: str):
    X, Y, mean_ent, cfg = collect_probe_dataset(ckpt_path)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    Y_train, Y_test = Y[:split], Y[split:]

    probe = nn.Linear(X.shape[-1], Y.shape[-1])
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2)

    for _ in range(500):
        pred = probe(X_train)
        loss = nn.functional.mse_loss(pred, Y_train)
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        test_mse = float(nn.functional.mse_loss(probe(X_test), Y_test).item())

    enc = cfg.get("encoder", "mlp")
    print(
        f"[{cfg['comm']:16s} | {enc} | N={cfg['n_agents']} | r={cfg['vis_radius']}] "
        f"Global-State Recovery MSE: {test_mse:.4f} | Mean AttnEntropy: {mean_ent:.3f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    args = parser.parse_args()
    evaluate_belief_recovery(args.ckpt)
