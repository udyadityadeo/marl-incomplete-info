import csv
from pathlib import Path
import numpy as np


def load_final_returns(log_dir: str, comm: str, n_agents: int, vis_radius: float, tail_k: int = 20) -> np.ndarray:
    """Loads the mean return over the last `tail_k` updates for each seed matching the config."""
    pattern = f"{comm}_N{n_agents}_r{vis_radius}_seed*.csv"
    files = sorted(Path(log_dir).glob(pattern))
    if not files:
        raise FileNotFoundError(f"No CSV logs found matching {Path(log_dir) / pattern}")

    seed_scores = []
    for path in files:
        with open(path, mode="r") as f:
            rows = list(csv.DictReader(f))
        tail = [float(r["mean_return"]) for r in rows[-tail_k:]]
        seed_scores.append(np.mean(tail))

    return np.array(seed_scores, dtype=np.float64)


def compute_iqm(scores: np.ndarray) -> float:
    """Computes Interquartile Mean (25% trimmed mean across runs)."""
    sorted_s = np.sort(scores)
    n = len(sorted_s)
    low = int(np.floor(0.25 * n))
    high = int(np.ceil(0.75 * n))
    trimmed = sorted_s[low:high] if high > low else sorted_s
    return float(np.mean(trimmed))


def summarize_iqm(scores_dict: dict[str, np.ndarray], reps: int = 10000, seed: int = 42):
    """Computes IQM and 95% bootstrap confidence intervals across algorithms."""
    rng = np.random.default_rng(seed)
    summary = {}
    for alg, scores in scores_dict.items():
        n = len(scores)
        point = compute_iqm(scores)
        if n == 1:
            summary[alg] = {"iqm": point, "ci_low": point, "ci_high": point, "n_seeds": 1}
        else:
            boot_samples = rng.choice(scores, size=(reps, n), replace=True)
            boot_iqms = np.array([compute_iqm(row) for row in boot_samples])
            low, high = np.percentile(boot_iqms, [2.5, 97.5])
            summary[alg] = {"iqm": point, "ci_low": float(low), "ci_high": float(high), "n_seeds": n}
    return summary


if __name__ == "__main__":
    for r_vis in (0.8, 0.35):
        scores = {}
        for protocol in ("no_comm", "broadcast", "attention", "belief_attention"):
            try:
                scores[protocol] = load_final_returns("runs", comm=protocol, n_agents=3, vis_radius=r_vis)
            except FileNotFoundError:
                pass

        if scores:
            results = summarize_iqm(scores)
            print(f"\n=== IQM Summary (N=3, r_vis={r_vis}) ===")
            for alg, stats in results.items():
                print(
                    f"{alg:10s} (seeds={stats['n_seeds']}) | "
                    f"IQM: {stats['iqm']:.2f} (95% CI: [{stats['ci_low']:.2f}, {stats['ci_high']:.2f}])"
                )
