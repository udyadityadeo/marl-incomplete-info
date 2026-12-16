from pathlib import Path

import numpy as np
import pytest

from src.eval import evaluate_all


def _cpong_config(comm, encoder, seed):
    return {
        "env": "cpong",
        "comm": comm,
        "encoder": encoder,
        "n_agents": 2,
        "vis_radius": 0.45,
        "gate_tau": 0.0,
        "max_cycles": 150,
        "episodes_per_update": 16,
        "updates": 1000,
        "seed": seed,
    }


def _all_checkpoints(checkpoint_dir):
    return {
        (comm, encoder): {
            seed: checkpoint_dir / f"{comm}_{encoder}_N2_r0.45_seed{seed}.pt"
            for seed in range(42, 47)
        }
        for comm, _, _ in evaluate_all.PROTOCOLS
        for encoder in evaluate_all.CPONG_ENCODERS
    }


def test_cpong_checkpoint_validation_requires_complete_exact_factorial(tmp_path, monkeypatch):
    checkpoints = _all_checkpoints(tmp_path)
    configs = {}
    for (comm, encoder), seed_paths in checkpoints.items():
        for seed, path in seed_paths.items():
            path.touch()
            configs[path] = _cpong_config(comm, encoder, seed)

    monkeypatch.setattr(
        evaluate_all.torch,
        "load",
        lambda path, **kwargs: {"config": configs[Path(path)]},
    )
    monkeypatch.setattr(evaluate_all, "build_actor_from_checkpoint", lambda checkpoint: object())

    found = evaluate_all.validate_cpong_checkpoints(tmp_path)

    assert len(found) == 8
    assert all(len(seeds) == 5 for seeds in found.values())

    bad_path = checkpoints[("attention", "gru")][42]
    configs[bad_path]["gate_tau"] = 0.15
    with pytest.raises(ValueError, match="gate_tau"):
        evaluate_all.validate_cpong_checkpoints(tmp_path)


def test_cpong_evaluation_report_aggregates_all_cells_and_logs_protocol(tmp_path, monkeypatch):
    checkpoints = _all_checkpoints(tmp_path)
    monkeypatch.setattr(evaluate_all, "validate_cpong_checkpoints", lambda _: checkpoints)

    def fake_rollout(path, n_episodes, seed, max_cycles):
        path = Path(path)
        checkpoint_seed = int(path.stem.rsplit("seed", 1)[1])
        comm = next(
            protocol
            for protocol, _, _ in evaluate_all.PROTOCOLS
            if path.name.startswith(protocol + "_")
        )
        encoder = path.name[len(comm) + 1 :].split("_", 1)[0]
        comm_offset = [protocol for protocol, _, _ in evaluate_all.PROTOCOLS].index(comm)
        encoder_offset = evaluate_all.CPONG_ENCODERS.index(encoder)
        score = checkpoint_seed + comm_offset + encoder_offset
        return {
            "returns": np.full(n_episodes, score, dtype=np.float64),
            "msg_load": comm_offset / 3,
            "attn_entropy": encoder_offset + 0.25,
        }

    monkeypatch.setattr(evaluate_all, "collect_evaluation_rollouts", fake_rollout)
    report_path = tmp_path / "runs/cpong_n2_evaluation.md"

    summary, evaluations = evaluate_all.eval_cpong_sweep(
        checkpoint_dir=tmp_path,
        report_path=report_path,
        workers=1,
    )

    assert len(summary) == 8
    assert all(item["n_seeds"] == 5 for item in summary.values())
    assert len(evaluations) == 8
    report = report_path.read_text()
    assert "40 episodes per checkpoint" in report
    assert "reset seeds 999–1038" in report
    assert "fixed 150-cycle cap" in report
    assert "10,000 resamples, bootstrap seed 42" in report
    assert report.count("| no_comm |") == 2
    assert report.count("| belief_attention |") == 2