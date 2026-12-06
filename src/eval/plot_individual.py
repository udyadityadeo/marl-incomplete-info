import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from src.eval.evaluate_all import load_metric_runs, eval_pareto
from src.eval.metrics import summarize_iqm

PROTOCOLS = [
    ("no_comm", "No-Comm", "#7f8c8d"),
    ("broadcast", "Broadcast (CommNet)", "#2980b9"),
    ("attention", "Attention (TarMAC)", "#e67e22"),
    ("belief_attention", "Belief-Attention", "#27ae60"),
]

SHORT_PROTOCOLS = [
    ("no_comm", "No-Comm", "#7f8c8d"),
    ("broadcast", "Broadcast", "#2980b9"),
    ("attention", "Attention", "#e67e22"),
    ("belief_attention", "Belief-Attention", "#27ae60"),
]


def set_style():
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlepad": 10,
    })


def save_fig(fig, stem: str):
    out_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures/{stem}.pdf and .png")


def load_curves(pattern: str, smooth: int = 25):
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


def plot_n3_r035_curves():
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for key, label, color in PROTOCOLS:
        steps, curves = load_curves(f"{key}_N3_r0.35_seed*.csv", smooth=25)
        mean_c = curves.mean(axis=0)
        se_c = curves.std(axis=0) / np.sqrt(len(curves))
        ax.plot(steps, mean_c, label=label, color=color, linewidth=2.0)
        ax.fill_between(steps, mean_c - se_c, mean_c + se_c, color=color, alpha=0.18)

    ax.set_title("Learning Curves ($N = 3$, $r_{\\mathrm{vis}} = 0.35$, 5 Seeds)")
    ax.set_xlabel("Environment Steps (Thousands)")
    ax.set_ylabel("Mean Team Return")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    save_fig(fig, "n3_r035_learning_curves")


def plot_n3_r035_iqm():
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    scores = {k: load_metric_runs("runs", k, None, 3, 0.35)["returns"] for k, _, _ in PROTOCOLS}
    summary = summarize_iqm(scores)

    labels = [
        "No-Comm",
        "Broadcast\n(CommNet)",
        "Attention\n(TarMAC)",
        "Belief-Attention",
    ]
    colors = [p[2] for p in PROTOCOLS]
    iqms = [summary[p[0]]["iqm"] for p in PROTOCOLS]
    err_low = [summary[p[0]]["iqm"] - summary[p[0]]["ci_low"] for p in PROTOCOLS]
    err_high = [summary[p[0]]["ci_high"] - summary[p[0]]["iqm"] for p in PROTOCOLS]

    x = np.arange(len(PROTOCOLS))
    ax.bar(x, iqms, color=colors, width=0.55, alpha=0.92)
    ax.errorbar(x, iqms, yerr=[err_low, err_high], fmt="none", ecolor="black", elinewidth=1.4, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(-23.0, -19.5)
    ax.set_ylabel("IQM Team Return")
    ax.set_title("Final IQM Return ($N = 3$, 95% Bootstrap CI)")
    ax.grid(axis="y", alpha=0.25)
    save_fig(fig, "n3_r035_iqm_bars")


def plot_scaling_n3_vs_n5():
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    n3_scores = {k: load_metric_runs("runs", k, None, 3, 0.35)["returns"] for k, _, _ in PROTOCOLS}
    n5_scores = {k: load_metric_runs("runs", k, "mlp", 5, 0.35)["returns"] for k, _, _ in PROTOCOLS}
    s3 = summarize_iqm(n3_scores)
    s5 = summarize_iqm(n5_scores)

    comm_keys = ["broadcast", "attention", "belief_attention"]
    comm_labels = ["Broadcast\n(CommNet)", "Attention\n(TarMAC)", "Belief-Attention"]
    x = np.arange(len(comm_keys))
    w = 0.35

    gain_n3 = [s3[k]["iqm"] - s3["no_comm"]["iqm"] for k in comm_keys]
    gain_n5 = [s5[k]["iqm"] - s5["no_comm"]["iqm"] for k in comm_keys]

    ax.bar(x - w / 2, gain_n3, width=w, label="$N = 3$ Agents", color="#5dade2")
    ax.bar(x + w / 2, gain_n5, width=w, label="$N = 5$ Agents", color="#1e8449")
    ax.axhline(0.0, color="#7f8c8d", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(comm_labels, fontsize=9.5)
    ax.set_ylabel("IQM Gain Over No-Comm ($\\Delta$ Return)")
    ax.set_title("Team-Size Scaling ($r_{\\mathrm{vis}} = 0.35$)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    save_fig(fig, "scaling_n3_vs_n5")


def plot_n5_r035_curves():
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for key, label, color in PROTOCOLS:
        steps, curves = load_curves(f"{key}_mlp_N5_r0.35_seed*.csv", smooth=30)
        mean_c = curves.mean(axis=0)
        se_c = curves.std(axis=0) / np.sqrt(len(curves))
        ax.plot(steps, mean_c, label=label, color=color, linewidth=2.0)
        ax.fill_between(steps, mean_c - se_c, mean_c + se_c, color=color, alpha=0.16)

    ax.set_title("Learning Curves ($N = 5$, $r_{\\mathrm{vis}} = 0.35$, 5 Seeds)")
    ax.set_xlabel("Environment Steps (Thousands)")
    ax.set_ylabel("Mean Team Return")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(alpha=0.25)
    save_fig(fig, "n5_r035_learning_curves")


def plot_rq1_pareto():
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    pareto = eval_pareto(encoder="gru", n_agents=3, vis_radius=0.35)
    for comm, label, color in [
        ("attention", "Attention (TarMAC)", "#e67e22"),
        ("belief_attention", "Belief-Attention", "#27ae60"),
    ]:
        pts = sorted(pareto[comm], key=lambda t: t[0])
        loads = [p[0] for p in pts]
        iqms = [p[1] for p in pts]
        ax.plot(loads, iqms, marker="o", linewidth=2.0, color=color, label=label)
        offsets = {0.0: (-8, -13), 0.15: (-15, 6), 0.3: (0, 7), 0.45: (12, 6)}
        for ld, val, _, _, tau in pts:
            dx, dy = offsets.get(tau, (0, 6))
            ax.annotate(f"$\\tau={tau}$", (ld, val), textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=8)

    no_comm_gru = load_metric_runs("runs", "no_comm", "gru", 3, 0.35)["returns"]
    ax.axhline(summarize_iqm({"nc": no_comm_gru})["nc"]["iqm"], linestyle="--", color="#7f8c8d", label="No-Comm (Load=0)")
    ax.set_xlim(0.48, 1.07)
    ax.set_ylim(-22.15, -20.65)
    ax.set_xlabel("Effective Message Load (Normalized Bandwidth)")
    ax.set_ylabel("IQM Team Return")
    ax.set_title("Bandwidth Pareto Frontier (RQ1)")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.grid(alpha=0.25)
    save_fig(fig, "rq1_pareto_frontier")


def plot_memory_ablation():
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    mlp_s = summarize_iqm({k: load_metric_runs("runs", k, None, 3, 0.35)["returns"] for k, _, _ in SHORT_PROTOCOLS})
    gru_s = summarize_iqm({k: load_metric_runs("runs", k, "gru", 3, 0.35)["returns"] for k, _, _ in SHORT_PROTOCOLS})

    x = np.arange(len(SHORT_PROTOCOLS))
    w = 0.36
    mlp_iqm = [mlp_s[k]["iqm"] for k, _, _ in SHORT_PROTOCOLS]
    gru_iqm = [gru_s[k]["iqm"] for k, _, _ in SHORT_PROTOCOLS]

    ax.bar(x - w / 2, mlp_iqm, width=w, label="Feedforward MLP", color="#95a5a6")
    ax.bar(x + w / 2, gru_iqm, width=w, label="Recurrent GRU", color="#2c3e50")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in SHORT_PROTOCOLS], fontsize=9.5)
    ax.set_ylabel("IQM Team Return")
    ax.set_title("Memory Ablation ($N = 3$, $r_{\\mathrm{vis}} = 0.35$)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    save_fig(fig, "ablation_mlp_vs_gru")


def plot_n5_gru_bars():
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    gru_s = summarize_iqm({k: load_metric_runs("runs", k, "gru", 5, 0.35)["returns"] for k, _, _ in SHORT_PROTOCOLS})

    x = np.arange(len(SHORT_PROTOCOLS))
    iqms = [gru_s[k]["iqm"] for k, _, _ in SHORT_PROTOCOLS]
    err_l = [gru_s[k]["iqm"] - gru_s[k]["ci_low"] for k, _, _ in SHORT_PROTOCOLS]
    err_h = [gru_s[k]["ci_high"] - gru_s[k]["iqm"] for k, _, _ in SHORT_PROTOCOLS]
    colors = [c for _, _, c in SHORT_PROTOCOLS]

    ax.bar(x, iqms, color=colors, width=0.55)
    ax.errorbar(x, iqms, yerr=[err_l, err_h], fmt="none", ecolor="black", elinewidth=1.4, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in SHORT_PROTOCOLS], fontsize=9.5)
    ax.set_ylabel("IQM Team Return")
    ax.set_title("Team Scaling ($N = 5$, GRU, 95% CI)")
    ax.grid(axis="y", alpha=0.25)
    save_fig(fig, "n5_gru_iqm_bars")


def main():
    set_style()
    plot_n3_r035_curves()
    plot_n3_r035_iqm()
    plot_scaling_n3_vs_n5()
    plot_n5_r035_curves()
    plot_rq1_pareto()
    plot_memory_ablation()
    plot_n5_gru_bars()


if __name__ == "__main__":
    main()
