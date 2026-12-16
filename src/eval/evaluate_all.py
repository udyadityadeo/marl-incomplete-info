import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from src.eval.belief_probe import build_actor_from_checkpoint, collect_evaluation_rollouts
from src.eval.metrics import summarize_iqm

PROTOCOLS = [
    ("no_comm", "No-Comm", "#7f8c8d"),
    ("broadcast", "Broadcast", "#2980b9"),
    ("attention", "Attention", "#e67e22"),
    ("belief_attention", "Belief-Attention", "#27ae60"),
]
KAZ_RADII = (0.15, 0.25, 0.35, 0.50)
KAZ_ENCODERS = ("gru", "mlp")
KAZ_SEEDS = tuple(range(42, 47))
CPONG_RADIUS = 0.45
CPONG_ENCODERS = ("mlp", "gru")
CPONG_SEEDS = tuple(range(42, 47))


def load_metric_runs(
    log_dir: str,
    comm: str,
    encoder: str | None,
    n_agents: int,
    vis_radius: float,
    gate_tau: float = 0.0,
    last_k: int = 20,
):
    tau_part = f"_tau{gate_tau}" if gate_tau > 0.0 else ""
    if encoder is None:
        pattern = f"{comm}_N{n_agents}_r{vis_radius}{tau_part}_seed*.csv"
    else:
        pattern = f"{comm}_{encoder}_N{n_agents}_r{vis_radius}{tau_part}_seed*.csv"

    files = sorted(Path(log_dir).glob(pattern))
    if not files:
        return None

    returns, loads, entropies = [], [], []
    for path in files:
        with open(path, mode="r") as f:
            rows = list(csv.DictReader(f))
        tail = rows[-last_k:]
        returns.append(float(np.mean([float(r["mean_return"]) for r in tail])))
        loads.append(float(np.mean([float(r["msg_load"]) for r in tail])))
        entropies.append(float(np.mean([float(r["attn_entropy"]) for r in tail])))

    return {
        "returns": np.array(returns, dtype=np.float64),
        "msg_load": float(np.mean(loads)),
        "attn_entropy": float(np.mean(entropies)),
        "n_seeds": len(files),
    }


def eval_grid(encoder: str | None, n_agents: int, vis_radius: float = 0.35, title: str = ""):
    scores, meta = {}, {}
    for key, _, _ in PROTOCOLS:
        res = load_metric_runs("runs", key, encoder, n_agents, vis_radius)
        if res is not None:
            scores[key] = res["returns"]
            meta[key] = res
    if not scores:
        return None

    summary = summarize_iqm(scores)
    print(f"\n=== {title} ===")
    for key, label, _ in PROTOCOLS:
        if key in summary:
            s = summary[key]
            m = meta[key]
            print(
                f"{label:18s} (seeds={s['n_seeds']}) | "
                f"IQM: {s['iqm']:6.2f} (95% CI: [{s['ci_low']:6.2f}, {s['ci_high']:6.2f}]) | "
                f"Load: {m['msg_load']:.2f} | Entropy: {m['attn_entropy']:.3f}"
            )
    return summary, meta


def eval_pareto(encoder: str = "gru", n_agents: int = 3, vis_radius: float = 0.35):
    taus = [0.0, 0.15, 0.30, 0.45]
    pareto = {"attention": [], "belief_attention": []}
    print(f"\n=== RQ1 Pareto Sweep (encoder={encoder}, N={n_agents}, r_vis={vis_radius}) ===")
    for comm in ("attention", "belief_attention"):
        for tau in taus:
            res = load_metric_runs("runs", comm, encoder, n_agents, vis_radius, gate_tau=tau)
            if res is not None:
                s = summarize_iqm({comm: res["returns"]})[comm]
                pareto[comm].append((res["msg_load"], s["iqm"], s["ci_low"], s["ci_high"], tau))
                print(
                    f"{comm:18s} | tau={tau:4.2f} (seeds={s['n_seeds']}) | "
                    f"Load: {res['msg_load']:.3f} | IQM: {s['iqm']:6.2f} [{s['ci_low']:6.2f}, {s['ci_high']:6.2f}]"
                )
    return pareto


def validate_kaz_checkpoints(checkpoint_dir: str | Path = "checkpoints"):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoints = {}
    for comm, _, _ in PROTOCOLS:
        checkpoints[comm] = {}
        for seed in range(42, 47):
            path = checkpoint_dir / f"kaz_{comm}_gru_N4_r0.35_seed{seed}.pt"
            if not path.is_file():
                raise FileNotFoundError(f"Missing KAZ checkpoint for {comm}, seed {seed}: {path}")
            try:
                config = torch.load(path, map_location="cpu", weights_only=False)["config"]
            except Exception as exc:
                raise ValueError(f"Could not read checkpoint config from {path}") from exc

            expected = {
                "env": "kaz",
                "comm": comm,
                "encoder": "gru",
                "n_agents": 4,
                "vis_radius": 0.35,
                "seed": seed,
                "gate_tau": 0.0,
            }
            mismatches = []
            for key, value in expected.items():
                actual = config.get(key, 0.0 if key == "gate_tau" else None)
                if key == "vis_radius":
                    matches = actual is not None and np.isclose(float(actual), value, rtol=0.0, atol=1e-8)
                elif key == "gate_tau":
                    matches = np.isclose(float(actual), value, rtol=0.0, atol=1e-8)
                else:
                    matches = actual == value
                if not matches:
                    mismatches.append(f"{key}={actual!r} (expected {value!r})")
            if mismatches:
                raise ValueError(f"Incompatible KAZ checkpoint {path}: {', '.join(mismatches)}")
            checkpoints[comm][seed] = path
    return checkpoints


def eval_kaz(
    checkpoint_dir: str | Path = "checkpoints",
    report_path: str | Path = "runs/kaz_n4_gru_r0.35_evaluation.md",
    n_episodes: int = 40,
    seed: int = 999,
    max_cycles: int = 150,
):
    checkpoints = validate_kaz_checkpoints(checkpoint_dir)
    scores, metadata = {}, {}
    for comm, _, _ in PROTOCOLS:
        seed_returns, loads, entropies = [], [], []
        for run_seed in range(42, 47):
            rollout = collect_evaluation_rollouts(
                str(checkpoints[comm][run_seed]),
                n_episodes=n_episodes,
                seed=seed,
                max_cycles=max_cycles,
            )
            episode_returns = np.asarray(rollout["returns"], dtype=np.float64)
            if len(episode_returns) != n_episodes or not np.isfinite(episode_returns).all():
                raise ValueError(
                    f"Invalid evaluation returns for {comm}, checkpoint seed {run_seed}: "
                    f"expected {n_episodes} finite episodes, got {len(episode_returns)}"
                )
            if not np.isfinite([rollout["msg_load"], rollout["attn_entropy"]]).all():
                raise ValueError(f"Non-finite communication metrics for {comm}, seed {run_seed}")
            seed_returns.append(float(np.mean(episode_returns)))
            loads.append(float(rollout["msg_load"]))
            entropies.append(float(rollout["attn_entropy"]))

        scores[comm] = np.asarray(seed_returns, dtype=np.float64)
        metadata[comm] = {
            "msg_load": float(np.mean(loads)),
            "msg_load_sd": float(np.std(loads, ddof=1)),
            "attn_entropy": float(np.mean(entropies)),
            "attn_entropy_sd": float(np.std(entropies, ddof=1)),
        }

    summary = summarize_iqm(scores, reps=10000, seed=42)
    seed_end = seed + n_episodes - 1
    lines = [
        "# KAZ Greedy Rollout Evaluation",
        "",
        "Environment: PettingZoo `knights_archers_zombies_v11` through `KAZVisibilityWrapper`; "
        "N=4, visibility radius=0.35, GRU, ungated communication, five checkpoint seeds (42–46).",
        f"Evaluation: {n_episodes} greedy episodes per checkpoint, reset seeds {seed}–{seed_end}, "
        f"{max_cycles} cycles maximum per episode. The environment and rollout both use this fixed "
        "cycle limit regardless of each checkpoint's training horizon; the GRU state resets each episode.",
        "Each episode return is the sum of per-cycle mean rewards across the four fixed agent slots. "
        "Each checkpoint contributes its mean episode return; IQM and 95% bootstrap confidence "
        "intervals use `summarize_iqm` across the five checkpoint-seed means (10,000 resamples, seed 42). "
        "Load and attention entropy are averaged over rollout timesteps within each checkpoint and "
        "reported as mean ± sample SD across the five checkpoint seeds.",
        "",
        "| Protocol | Checkpoints | IQM [95% CI] | Message load (mean ± SD) | Attention entropy (mean ± SD) |",
        "|---|---:|---:|---:|---:|",
    ]
    for comm, label, _ in PROTOCOLS:
        stats = summary[comm]
        metrics = metadata[comm]
        lines.append(
            f"| {label} | {stats['n_seeds']} | {stats['iqm']:.3f} "
            f"[{stats['ci_low']:.3f}, {stats['ci_high']:.3f}] | "
            f"{metrics['msg_load']:.3f} ± {metrics['msg_load_sd']:.3f} | "
            f"{metrics['attn_entropy']:.3f} ± {metrics['attn_entropy_sd']:.3f} |"
        )

    text = "\n".join(lines) + "\n"
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text)
    print(text, end="")
    print(f"Saved {report_path}")
    return summary, metadata


def _checkpoint_architecture(ckpt, encoder):
    if encoder == "gru":
        return "GRU"
    if encoder == "mlp":
        if "encoder.2.weight" in ckpt["actor_state_dict"]:
            return "MLP-2-layer"
        return "MLP-1-layer"
    return f"unknown ({encoder})"


def _kaz_value_matches(actual, expected):
    return actual == expected


def discover_kaz_checkpoints(
    checkpoint_dir: str | Path = "checkpoints",
    radii: tuple[float, ...] = KAZ_RADII,
    seeds: tuple[int, ...] = KAZ_SEEDS,
):
    """Find compatible ungated KAZ N=4 checkpoints and retain separate training cohorts."""
    checkpoint_dir = Path(checkpoint_dir)
    groups = {}
    gated = []
    incompatible = []
    duplicate_seeds = {}
    for path in sorted(checkpoint_dir.rglob("kaz_*.pt")):
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            cfg = ckpt["config"]
        except Exception as exc:
            incompatible.append(f"{path}: could not read checkpoint/config ({exc})")
            continue
        if not isinstance(cfg, dict):
            incompatible.append(f"{path}: checkpoint config is not a dictionary")
            continue

        try:
            is_target = int(cfg.get("n_agents", -1)) == 4
            radius = float(cfg.get("vis_radius"))
        except (TypeError, ValueError):
            if cfg.get("env") == "kaz":
                incompatible.append(f"{path}: missing or invalid KAZ agent/radius metadata")
            continue
        if not is_target or not any(np.isclose(radius, r, rtol=0.0, atol=1e-8) for r in radii):
            continue
        if cfg.get("env") != "kaz":
            incompatible.append(f"{path}: environment metadata {cfg.get('env')!r} (expected 'kaz')")
            continue

        comm = cfg.get("comm")
        encoder = cfg.get("encoder", "mlp")
        try:
            seed = int(cfg["seed"])
            gate_tau = float(cfg.get("gate_tau", 0.0))
        except (KeyError, TypeError, ValueError):
            incompatible.append(f"{path}: missing or invalid seed/gate metadata")
            continue
        if comm not in {protocol for protocol, _, _ in PROTOCOLS}:
            incompatible.append(f"{path}: unsupported communication protocol {comm!r}")
            continue
        if encoder not in KAZ_ENCODERS or seed not in seeds:
            incompatible.append(
                f"{path}: unsupported encoder/seed combination encoder={encoder!r}, seed={seed}"
            )
            continue
        if not _kaz_value_matches(cfg.get("env"), "kaz") or not _kaz_value_matches(
            cfg.get("n_agents"), 4
        ) or not any(np.isclose(radius, r, rtol=0.0, atol=1e-8) for r in radii):
            incompatible.append(f"{path}: checkpoint metadata does not match the requested KAZ N=4 sweep")
            continue
        if not np.isclose(gate_tau, 0.0, rtol=0.0, atol=1e-8):
            gated.append({"path": path, "radius": radius, "comm": comm, "encoder": encoder,
                          "seed": seed, "gate_tau": gate_tau})
            continue

        expected = {
            "comm": comm,
            "encoder": encoder,
            "seed": seed,
        }
        mismatch = [
            f"{key}={cfg.get(key)!r} (expected {value!r})"
            for key, value in expected.items()
            if not _kaz_value_matches(cfg.get(key), value)
        ]
        if not any(np.isclose(radius, r, rtol=0.0, atol=1e-8) for r in radii):
            mismatch.append(f"vis_radius={radius!r} (not requested)")
        if mismatch:
            incompatible.append(f"{path}: " + ", ".join(mismatch))
            continue
        try:
            build_actor_from_checkpoint(ckpt)
        except Exception as exc:
            incompatible.append(f"{path}: actor architecture/state-dict mismatch ({exc})")
            continue

        matched_radius = next(r for r in radii if np.isclose(radius, r, rtol=0.0, atol=1e-8))
        architecture = _checkpoint_architecture(ckpt, encoder)
        cohort = (
            cfg.get("max_cycles"),
            cfg.get("episodes_per_update"),
            architecture,
        )
        key = (matched_radius, comm, encoder, *cohort)
        groups.setdefault(key, {})
        duplicate_seeds.setdefault(key, set())
        if seed in duplicate_seeds[key]:
            incompatible.append(
                f"{path}: repeated duplicate checkpoint for radius={matched_radius}, "
                f"protocol={comm}, encoder={encoder}, seed={seed}, cohort={cohort}"
            )
            continue
        if seed in groups[key]:
            incompatible.append(
                f"{path}: duplicate checkpoint for radius={matched_radius}, protocol={comm}, "
                f"encoder={encoder}, seed={seed}, cohort={cohort} (also {groups[key][seed]})"
            )
            del groups[key][seed]
            duplicate_seeds[key].add(seed)
            continue
        groups[key][seed] = path

    return groups, gated, incompatible


def eval_kaz_visibility_sweep(
    checkpoint_dir: str | Path = "checkpoints",
    report_path: str | Path = "runs/kaz_n4_visibility_evaluation.md",
    n_episodes: int = 40,
    seed: int = 999,
    max_cycles: int = 150,
    workers: int = 4,
):
    if n_episodes < 1 or max_cycles < 1 or workers < 1:
        raise ValueError("n_episodes, max_cycles, and workers must all be positive")

    groups, gated, incompatible = discover_kaz_checkpoints(checkpoint_dir)
    jobs = []
    for group_key, checkpoints in groups.items():
        radius, comm, encoder, train_cycles, train_episodes, architecture = group_key
        for checkpoint_seed, path in checkpoints.items():
            jobs.append((group_key, checkpoint_seed, path))

    evaluations = {}
    failures = []

    def run_checkpoint(job):
        group_key, checkpoint_seed, path = job
        result = collect_evaluation_rollouts(
            str(path), n_episodes=n_episodes, seed=seed, max_cycles=max_cycles
        )
        returns = np.asarray(result["returns"], dtype=np.float64)
        metrics = np.asarray([result["msg_load"], result["attn_entropy"]], dtype=np.float64)
        if len(returns) != n_episodes or not np.isfinite(returns).all():
            raise ValueError(f"expected {n_episodes} finite episode returns, got {len(returns)}")
        if not np.isfinite(metrics).all():
            raise ValueError("non-finite message-load/attention-entropy metric")
        return group_key, checkpoint_seed, path, float(np.mean(returns)), *metrics.tolist()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_checkpoint, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                failures.append(f"{job[2]}: evaluation failed ({exc})")
                continue
            group_key, checkpoint_seed, path, mean_return, load, entropy = result
            evaluations.setdefault(group_key, {})[checkpoint_seed] = {
                "path": path,
                "return": mean_return,
                "msg_load": load,
                "attn_entropy": entropy,
            }

    score_map = {
        repr(key): np.asarray([row["return"] for _, row in sorted(values.items())], dtype=np.float64)
        for key, values in evaluations.items()
        if values
    }
    summaries = summarize_iqm(score_map, reps=10000, seed=42) if score_map else {}
    summary_by_group = {key: summaries[repr(key)] for key in evaluations if repr(key) in summaries}

    lines = [
        "# KAZ N=4 Visibility and Encoder Evaluation",
        "",
        "Environment: PettingZoo `knights_archers_zombies_v11` via `KAZVisibilityWrapper`; "
        "all results are fresh greedy evaluation rollouts, not training-log returns.",
        f"Protocol: {n_episodes} episodes per checkpoint, reset seeds {seed}–{seed + n_episodes - 1}, "
        f"and a fixed {max_cycles}-cycle maximum per episode. All cohorts use these same held-out "
        "evaluation settings regardless of their training horizon; GRU state is reset at every episode.",
        "Each episode return sums the per-cycle mean reward across the four fixed agent slots. "
        "The IQM and 95% bootstrap interval use `summarize_iqm` over the checkpoint-level mean returns "
        "(10,000 resamples, bootstrap seed 42); each checkpoint is one seed-level unit. Load and "
        "attention entropy are timestep means within checkpoint, then reported as mean ± sample SD "
        "across checkpoint seeds.",
        "",
        "## Results",
        "",
        "A singleton cohort has a degenerate interval from `summarize_iqm`; interpret its uncertainty cautiously.",
        "",
        "| Radius | Protocol | Encoder / actor | Training cohort (cycles / episodes per update) | Seeds | IQM [95% CI] | Message load (mean ± SD) | Attention entropy (mean ± SD) |",
        "|---:|---|---|---|---:|---:|---:|---:|",
    ]

    def cohort_sort(item):
        return tuple(str(value) for value in item)

    for group_key in sorted(evaluations, key=cohort_sort):
        radius, comm, encoder, train_cycles, train_episodes, architecture = group_key
        values = evaluations[group_key]
        summary = summary_by_group.get(group_key)
        if summary is None:
            continue
        loads = np.asarray([entry["msg_load"] for _, entry in sorted(values.items())])
        entropies = np.asarray([entry["attn_entropy"] for _, entry in sorted(values.items())])
        load_sd = float(np.std(loads, ddof=1)) if len(loads) > 1 else 0.0
        entropy_sd = float(np.std(entropies, ddof=1)) if len(entropies) > 1 else 0.0
        cohort_text = f"{train_cycles if train_cycles is not None else 'unknown'} / {train_episodes if train_episodes is not None else 'unknown'}"
        lines.append(
            f"| {radius:.2f} | {comm} | {encoder} ({architecture}) | {cohort_text} | "
            f"{summary['n_seeds']} | {summary['iqm']:.3f} [{summary['ci_low']:.3f}, {summary['ci_high']:.3f}] | "
            f"{float(np.mean(loads)):.3f} ± {load_sd:.3f} | "
            f"{float(np.mean(entropies)):.3f} ± {entropy_sd:.3f} |"
        )
        missing_in_cohort = sorted(set(KAZ_SEEDS) - set(values))
        if missing_in_cohort:
            lines.append(
                f"| ↳ missing | {comm} | {encoder} ({architecture}) | {cohort_text} | "
                f"{', '.join(map(str, missing_in_cohort))} | — | — | — |"
            )

    lines.extend(["", "## Missing requested checkpoints", ""])
    found_by_config = {}
    for group_key, values in groups.items():
        radius, comm, encoder = group_key[:3]
        found_by_config.setdefault((radius, comm, encoder), set()).update(values)
    missing_count = 0
    for radius in KAZ_RADII:
        for comm, _, _ in PROTOCOLS:
            for encoder in KAZ_ENCODERS:
                missing = sorted(set(KAZ_SEEDS) - found_by_config.get((radius, comm, encoder), set()))
                if missing:
                    missing_count += len(missing)
                    radius_name = f"{radius:g}"
                    paths = ", ".join(
                        f"`{Path(checkpoint_dir) / f'kaz_{comm}_{encoder}_N4_r{radius_name}_seed{s}.pt'}`"
                        for s in missing
                    )
                    lines.append(
                        f"- Radius {radius:.2f}, `{comm}`, `{encoder}`: missing seeds "
                        f"{', '.join(map(str, missing))}; expected {paths}."
                    )
    if not missing_count:
        lines.append("- None.")

    lines.extend(["", "## Exclusions and checkpoint differences", ""])
    if gated:
        lines.append(f"- Excluded {len(gated)} gated checkpoints (not pooled with ungated evaluation):")
        for item in sorted(gated, key=lambda x: (x["radius"], x["comm"], x["gate_tau"], x["seed"])):
            lines.append(
                f"  - `{item['path']}`: radius={item['radius']:.2f}, `{item['comm']}`, "
                f"`{item['encoder']}`, seed {item['seed']}, gate_tau={item['gate_tau']:.2f}."
            )
    else:
        lines.append("- No gated target checkpoints found.")
    if incompatible:
        lines.append(f"- Incompatible/unreadable checkpoints or duplicate configurations ({len(incompatible)}):")
        lines.extend(f"  - {issue}" for issue in incompatible)
    else:
        lines.append("- No incompatible target checkpoints found.")
    if failures:
        lines.append(f"- Evaluation failures ({len(failures)}):")
        lines.extend(f"  - {issue}" for issue in failures)
    else:
        lines.append("- No evaluation failures.")

    cohort_inventory = {}
    for group_key, paths in groups.items():
        train_cycles, train_episodes, architecture = group_key[3:]
        cohort_inventory.setdefault((train_cycles, train_episodes, architecture), 0)
        cohort_inventory[(train_cycles, train_episodes, architecture)] += len(paths)
    lines.extend(["", "Training cohorts discovered (evaluation remains fixed across cohorts):"])
    for (train_cycles, train_episodes, architecture), count in sorted(cohort_inventory.items(), key=lambda x: str(x[0])):
        lines.append(
            f"- {architecture}: `max_cycles={train_cycles}`, `episodes_per_update={train_episodes}` "
            f"({count} ungated checkpoints)."
        )
    if not cohort_inventory:
        lines.append("- No compatible ungated checkpoint cohorts discovered.")

    text = "\n".join(lines) + "\n"
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text)
    print(text, end="")
    print(f"Saved {report_path}")
    return summary_by_group, evaluations, {"gated": gated, "incompatible": incompatible, "failures": failures}


def validate_cpong_checkpoints(checkpoint_dir: str | Path = "checkpoints/cpong"):
    checkpoint_dir = Path(checkpoint_dir)
    expected_paths = {}
    for comm, _, _ in PROTOCOLS:
        for encoder in CPONG_ENCODERS:
            key = (comm, encoder)
            expected_paths[key] = {
                seed: checkpoint_dir / f"{comm}_{encoder}_N2_r{CPONG_RADIUS}_seed{seed}.pt"
                for seed in CPONG_SEEDS
            }

    expected_files = {path for seeds in expected_paths.values() for path in seeds.values()}
    actual_files = set(checkpoint_dir.rglob("*.pt")) if checkpoint_dir.exists() else set()
    missing = sorted(expected_files - actual_files)
    unexpected = sorted(actual_files - expected_files)
    errors = []
    if missing:
        errors.append("missing expected checkpoints: " + ", ".join(map(str, missing)))
    if unexpected:
        errors.append("unexpected checkpoint files: " + ", ".join(map(str, unexpected)))

    expected_config = {
        "env": "cpong",
        "n_agents": 2,
        "vis_radius": CPONG_RADIUS,
        "max_cycles": 150,
        "episodes_per_update": 16,
        "updates": 1000,
        "gate_tau": 0.0,
    }
    for (comm, encoder), seed_paths in expected_paths.items():
        for seed, path in seed_paths.items():
            if not path.is_file():
                continue
            try:
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                config = checkpoint["config"]
                if not isinstance(config, dict):
                    raise ValueError("config is not a dictionary")
                required = {
                    **expected_config,
                    "comm": comm,
                    "encoder": encoder,
                    "seed": seed,
                }
                mismatches = []
                for field, expected in required.items():
                    actual = config.get(field)
                    if field == "vis_radius":
                        matches = actual is not None and np.isclose(
                            float(actual), expected, rtol=0.0, atol=1e-8
                        )
                    else:
                        matches = actual == expected
                    if not matches:
                        mismatches.append(f"{field}={actual!r} (expected {expected!r})")
                if mismatches:
                    raise ValueError(", ".join(mismatches))
                build_actor_from_checkpoint(checkpoint)
            except Exception as exc:
                errors.append(f"{path}: incompatible checkpoint ({exc})")

    if errors:
        raise ValueError("Invalid cpong checkpoint set:\n- " + "\n- ".join(errors))
    return expected_paths


def _evaluate_cpong_checkpoint(job):
    (comm, encoder), seed, path, n_episodes, evaluation_seed, max_cycles = job
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    result = collect_evaluation_rollouts(
        str(path),
        n_episodes=n_episodes,
        seed=evaluation_seed,
        max_cycles=max_cycles,
    )
    returns = np.asarray(result["returns"], dtype=np.float64)
    if len(returns) != n_episodes or not np.isfinite(returns).all():
        raise ValueError(f"expected {n_episodes} finite episode returns, got {len(returns)}")
    metrics = np.asarray([result["msg_load"], result["attn_entropy"]], dtype=np.float64)
    if not np.isfinite(metrics).all():
        raise ValueError("non-finite message-load/attention-entropy metric")
    return (comm, encoder), seed, float(np.mean(returns)), *metrics.tolist()


def eval_cpong_sweep(
    checkpoint_dir: str | Path = "checkpoints/cpong",
    report_path: str | Path = "runs/cpong/cpong_n2_evaluation.md",
    n_episodes: int = 40,
    seed: int = 999,
    max_cycles: int = 150,
    workers: int = 8,
):
    if n_episodes != 40 or seed != 999 or max_cycles != 150:
        raise ValueError("cpong sweep requires 40 episodes, reset seeds 999–1038, and max_cycles=150")
    if workers < 1:
        raise ValueError("workers must be positive")

    checkpoints = validate_cpong_checkpoints(checkpoint_dir)
    jobs = [
        ((comm, encoder), checkpoint_seed, path, n_episodes, seed, max_cycles)
        for comm, _, _ in PROTOCOLS
        for encoder in CPONG_ENCODERS
        for checkpoint_seed, path in checkpoints[(comm, encoder)].items()
    ]
    evaluations = {}
    failures = []

    if workers == 1:
        for job in jobs:
            try:
                key, checkpoint_seed, mean_return, load, entropy = _evaluate_cpong_checkpoint(job)
                evaluations.setdefault(key, {})[checkpoint_seed] = {
                    "return": mean_return,
                    "msg_load": load,
                    "attn_entropy": entropy,
                }
            except Exception as exc:
                failures.append(f"{job[2]}: {exc}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_evaluate_cpong_checkpoint, job): job for job in jobs}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    key, checkpoint_seed, mean_return, load, entropy = future.result()
                    evaluations.setdefault(key, {})[checkpoint_seed] = {
                        "return": mean_return,
                        "msg_load": load,
                        "attn_entropy": entropy,
                    }
                except Exception as exc:
                    failures.append(f"{job[2]}: {exc}")
    if failures:
        raise RuntimeError("cpong evaluation failures:\n- " + "\n- ".join(failures))

    score_map = {
        f"{comm}/{encoder}": np.asarray(
            [entry["return"] for _, entry in sorted(evaluations[(comm, encoder)].items())],
            dtype=np.float64,
        )
        for comm, _, _ in PROTOCOLS
        for encoder in CPONG_ENCODERS
    }
    summary = summarize_iqm(score_map, reps=10000, seed=42)
    lines = [
        "# Cooperative Pong v5 — N=2 Evaluation",
        "",
        "Environment: PettingZoo `cooperative_pong_v5`, wrapped with compact state observations; "
        "all results are fresh greedy evaluation rollouts, not training-log returns.",
        "Protocol: 40 episodes per checkpoint, reset seeds 999–1038, fixed 150-cycle cap, and "
        "GRU hidden state reset at each episode.",
        "Each episode return sums the per-cycle mean reward across both agents. IQM and 95% "
        "bootstrap confidence intervals use `summarize_iqm` over the five checkpoint-level mean "
        "returns (10,000 resamples, bootstrap seed 42). Message load and attention entropy are "
        "timestep means within each checkpoint and are reported as mean ± sample SD across seeds.",
        "",
        "| Protocol | Encoder | Seeds | IQM [95% CI] | Message load (mean ± SD) | Attention entropy (mean ± SD) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for comm, _, _ in PROTOCOLS:
        for encoder in CPONG_ENCODERS:
            key = (comm, encoder)
            values = evaluations[key]
            stats = summary[f"{comm}/{encoder}"]
            loads = np.asarray([entry["msg_load"] for _, entry in sorted(values.items())])
            entropies = np.asarray([entry["attn_entropy"] for _, entry in sorted(values.items())])
            lines.append(
                f"| {comm} | {encoder} | {stats['n_seeds']} | "
                f"{stats['iqm']:.3f} [{stats['ci_low']:.3f}, {stats['ci_high']:.3f}] | "
                f"{np.mean(loads):.3f} ± {np.std(loads, ddof=1):.3f} | "
                f"{np.mean(entropies):.3f} ± {np.std(entropies, ddof=1):.3f} |"
            )
    text = "\n".join(lines) + "\n"
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text)
    print(text, end="")
    print(f"Saved {report_path}")
    return summary, evaluations


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kaz",
        action="store_true",
        help="Evaluate the five-seed N=4 KAZ GRU checkpoints at visibility radius 0.35",
    )
    parser.add_argument(
        "--kaz-visibility-sweep",
        action="store_true",
        help="Evaluate available ungated KAZ N=4 checkpoints across radii and encoders",
    )
    parser.add_argument("--kaz-checkpoint-dir", default="checkpoints")
    parser.add_argument("--kaz-report", default="runs/kaz_n4_visibility_evaluation.md")
    parser.add_argument("--kaz-workers", type=int, default=4)
    parser.add_argument(
        "--cpong-sweep",
        action="store_true",
        help="Evaluate all uniform PettingZoo Cooperative Pong v5 N=2 checkpoints",
    )
    parser.add_argument("--cpong-checkpoint-dir", default="checkpoints/cpong")
    parser.add_argument("--cpong-report", default="runs/cpong/cpong_n2_evaluation.md")
    parser.add_argument("--cpong-workers", type=int, default=8)
    args = parser.parse_args(argv)
    if sum((args.kaz, args.kaz_visibility_sweep, args.cpong_sweep)) > 1:
        parser.error("--kaz, --kaz-visibility-sweep, and --cpong-sweep are mutually exclusive")
    if args.kaz:
        eval_kaz()
        return
    if args.kaz_visibility_sweep:
        eval_kaz_visibility_sweep(
            checkpoint_dir=args.kaz_checkpoint_dir,
            report_path=args.kaz_report,
            workers=args.kaz_workers,
        )
        return
    if args.cpong_sweep:
        eval_cpong_sweep(
            checkpoint_dir=args.cpong_checkpoint_dir,
            report_path=args.cpong_report,
            workers=args.cpong_workers,
        )
        return

    mlp_n3 = eval_grid(None, n_agents=3, vis_radius=0.35, title="Experiment 0: MLP Baseline (N=3, r_vis=0.35)")
    gru_n3 = eval_grid("gru", n_agents=3, vis_radius=0.35, title="Experiment 1: GRU Memory (N=3, r_vis=0.35)")
    gru_n5 = eval_grid("gru", n_agents=5, vis_radius=0.35, title="Experiment 2: Team Scaling (GRU, N=5, r_vis=0.35)")
    mlp_n5 = eval_grid("mlp", n_agents=5, vis_radius=0.35, title="Experiment 2B: Team Scaling (MLP, N=5, r_vis=0.35)")
    pareto = eval_pareto(encoder="gru", n_agents=3, vis_radius=0.35)

    Path("figures").mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel 1: 2x4 MLP vs GRU at N=3
    ax = axes[0]
    if mlp_n3 and gru_n3:
        x = np.arange(len(PROTOCOLS))
        w = 0.36
        mlp_iqm = [mlp_n3[0][k]["iqm"] for k, _, _ in PROTOCOLS]
        gru_iqm = [gru_n3[0][k]["iqm"] for k, _, _ in PROTOCOLS]
        ax.bar(x - w / 2, mlp_iqm, width=w, label="Feedforward MLP", color="#95a5a6")
        ax.bar(x + w / 2, gru_iqm, width=w, label="Recurrent GRU", color="#2c3e50")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in PROTOCOLS], rotation=15, fontsize=8.5)
        ax.set_ylabel("IQM Team Return")
        ax.set_title("Exp 1: Memory Ablation ($N=3$)")
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)

    # Panel 2: Team Scaling N=3 vs N=5 (GRU)
    ax = axes[1]
    if gru_n5:
        x = np.arange(len(PROTOCOLS))
        iqms = [gru_n5[0][k]["iqm"] for k, _, _ in PROTOCOLS]
        err_l = [gru_n5[0][k]["iqm"] - gru_n5[0][k]["ci_low"] for k, _, _ in PROTOCOLS]
        err_h = [gru_n5[0][k]["ci_high"] - gru_n5[0][k]["iqm"] for k, _, _ in PROTOCOLS]
        colors = [c for _, _, c in PROTOCOLS]
        ax.bar(x, iqms, color=colors, width=0.55)
        ax.errorbar(x, iqms, yerr=[err_l, err_h], fmt="none", ecolor="black", capsize=4)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in PROTOCOLS], rotation=15, fontsize=8.5)
        ax.set_title("Exp 2: Team Scaling ($N=5$, GRU)")
        ax.grid(axis="y", alpha=0.25)

    # Panel 3: RQ1 Bandwidth Pareto Frontier
    ax = axes[2]
    for comm, label, color in [("attention", "Attention (TarMAC)", "#e67e22"), ("belief_attention", "Belief-Attention (Ours)", "#27ae60")]:
        pts = sorted(pareto.get(comm, []), key=lambda t: t[0])
        if pts:
            loads = [p[0] for p in pts]
            iqms = [p[1] for p in pts]
            ax.plot(loads, iqms, marker="o", linewidth=2.0, color=color, label=label)
            for ld, val, _, _, tau in pts:
                ax.annotate(f"$\\tau={tau}$", (ld, val), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5)
    if gru_n3 and "no_comm" in gru_n3[0]:
        ax.axhline(gru_n3[0]["no_comm"]["iqm"], linestyle="--", color="#7f8c8d", label="No-Comm (Load=0)")
    ax.set_xlabel("Effective Message Load (Normalized Bandwidth)")
    ax.set_ylabel("IQM Team Return")
    ax.set_title("Exp 3: RQ1 Bandwidth Pareto Frontier")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig("figures/extended_results.pdf", bbox_inches="tight")
    plt.savefig("figures/extended_results.png", dpi=300, bbox_inches="tight")
    print("\nSaved figures/extended_results.pdf and figures/extended_results.png")


if __name__ == "__main__":
    main()
