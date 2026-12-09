import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from src.eval.evaluate_all import load_metric_runs, eval_pareto
from src.eval.metrics import summarize_iqm

PROTOCOLS = [
    ("no_comm", "No-Comm", "#7f8c8d"),
    ("broadcast", "Broadcast", "#2980b9"),
    ("attention", "Attention (TarMAC)", "#e67e22"),
    ("belief_attention", "Belief-Attention", "#27ae60"),
]


def load_learning_curves(pattern: str, smooth: int = 30):
    files = sorted(Path("runs").glob(pattern))
    all_steps, all_rets = [], []
    for path in files:
        with open(path, mode="r") as f:
            rows = list(csv.DictReader(f))
        steps = np.array([float(r["env_steps"]) / 1e3 for r in rows])
        rets = np.array([float(r["mean_return"]) for r in rows])
        kernel = np.ones(smooth) / smooth
        rets_smooth = np.convolve(rets, kernel, mode="valid")
        all_steps.append(steps[smooth - 1 :])
        all_rets.append(rets_smooth)
    return all_steps[0], np.stack(all_rets, axis=0)


def main():
    Path("figures").mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))

    # --- Panel A: N=3 vs N=5 Scaling Gain Over No-Comm (Delta IQM) ---
    ax = axes[0]
    n3_scores = {k: load_metric_runs("runs", k, None, 3, 0.35)["returns"] for k, _, _ in PROTOCOLS}
    n5_scores = {k: load_metric_runs("runs", k, "mlp", 5, 0.35)["returns"] for k, _, _ in PROTOCOLS}
    s3 = summarize_iqm(n3_scores)
    s5 = summarize_iqm(n5_scores)

    comm_keys = ["broadcast", "attention", "belief_attention"]
    comm_labels = ["Broadcast", "Attention\n(TarMAC)", "Belief-Attention\n(Ours)"]
    x = np.arange(len(comm_keys))
    w = 0.36

    gain_n3 = [s3[k]["iqm"] - s3["no_comm"]["iqm"] for k in comm_keys]
    gain_n5 = [s5[k]["iqm"] - s5["no_comm"]["iqm"] for k in comm_keys]

    ax.bar(x - w / 2, gain_n3, width=w, label="$N = 3$ Agents", color="#5dade2")
    ax.bar(x + w / 2, gain_n5, width=w, label="$N = 5$ Agents", color="#1e8449")
    ax.axhline(0.0, color="#7f8c8d", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(comm_labels, fontsize=9)
    ax.set_ylabel("IQM Gain Over No-Comm ($\\Delta$ Return)")
    ax.set_title("A. Team-Size Scaling ($r_{\\mathrm{vis}} = 0.35$)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel B: N=5 Learning Curves (5 Seeds) ---
    ax = axes[1]
    for key, label, color in PROTOCOLS:
        steps, curves = load_learning_curves(f"{key}_mlp_N5_r0.35_seed*.csv", smooth=30)
        mean_c = curves.mean(axis=0)
        se_c = curves.std(axis=0) / np.sqrt(len(curves))
        ax.plot(steps, mean_c, label=label, color=color, linewidth=2.0)
        ax.fill_between(steps, mean_c - se_c, mean_c + se_c, color=color, alpha=0.16)
    ax.set_title("B. $N = 5$ Learning Curves (5 Seeds)")
    ax.set_xlabel("Environment Steps (Thousands)")
    ax.set_ylabel("Mean Team Return")
    ax.legend(frameon=False, fontsize=8.2, loc="lower right")
    ax.grid(alpha=0.25)

    # --- Panel C: RQ1 Bandwidth Pareto Frontier ---
    ax = axes[2]
    pareto = eval_pareto(encoder="gru", n_agents=3, vis_radius=0.35)
    for comm, label, color in [
        ("attention", "Attention (TarMAC)", "#e67e22"),
        ("belief_attention", "Belief-Attention (Ours)", "#27ae60"),
    ]:
        pts = sorted(pareto[comm], key=lambda t: t[0])
        loads = [p[0] for p in pts]
        iqms = [p[1] for p in pts]
        ax.plot(loads, iqms, marker="o", linewidth=2.0, color=color, label=label)
        offsets = {0.0: (-8, -12), 0.15: (-14, 6), 0.3: (0, 7), 0.45: (12, 6)}
        for ld, val, _, _, tau in pts:
            dx, dy = offsets.get(tau, (0, 6))
            ax.annotate(f"$\\tau={tau}$", (ld, val), textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=7.5)

    no_comm_gru = load_metric_runs("runs", "no_comm", "gru", 3, 0.35)["returns"]
    ax.axhline(summarize_iqm({"nc": no_comm_gru})["nc"]["iqm"], linestyle="--", color="#7f8c8d", label="No-Comm (Load=0)")
    ax.set_xlim(0.48, 1.07)
    ax.set_ylim(-22.15, -20.65)
    ax.set_xlabel("Effective Message Load (Normalized Bandwidth)")
    ax.set_ylabel("IQM Team Return")
    ax.set_title("C. Bandwidth Pareto Frontier (RQ1)")
    ax.legend(frameon=False, fontsize=8.2, loc="lower left")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig("figures/master_results.pdf", bbox_inches="tight")
    plt.savefig("figures/master_results.png", dpi=300, bbox_inches="tight")
    print("Saved figures/master_results.pdf and figures/master_results.png")


if __name__ == "__main__":
    main()
