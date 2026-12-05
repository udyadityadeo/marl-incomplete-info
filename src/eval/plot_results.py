import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from src.eval.metrics import load_final_returns, summarize_iqm

PROTOCOLS = [
    ("no_comm", "No-Comm", "#7f8c8d"),
    ("broadcast", "Broadcast (CommNet)", "#2980b9"),
    ("attention", "Attention (TarMAC)", "#e67e22"),
    ("belief_attention", "Belief-Attention (Ours)", "#27ae60"),
]


def load_curves(log_dir: str, comm: str, n_agents: int = 3, vis_radius: float = 0.35, smooth: int = 25):
    files = sorted(Path(log_dir).glob(f"{comm}_N{n_agents}_r{vis_radius}_seed*.csv"))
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})

    scores = {}
    for key, label, color in PROTOCOLS:
        steps, curves = load_curves("runs", key, n_agents=3, vis_radius=0.35)
        mean_c = curves.mean(axis=0)
        se_c = curves.std(axis=0) / np.sqrt(len(curves))
        ax1.plot(steps, mean_c, label=label, color=color, linewidth=2.0)
        ax1.fill_between(steps, mean_c - se_c, mean_c + se_c, color=color, alpha=0.18)
        scores[key] = load_final_returns("runs", comm=key, n_agents=3, vis_radius=0.35)

    ax1.set_title("Learning Curves ($r_{\\mathrm{vis}} = 0.35$, 5 Seeds)")
    ax1.set_xlabel("Environment Steps (Thousands)")
    ax1.set_ylabel("Mean Team Return")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False, fontsize=9)

    summary = summarize_iqm(scores)
    labels = [p[1].replace(" (", "\n(") for p in PROTOCOLS]
    colors = [p[2] for p in PROTOCOLS]
    iqms = [summary[p[0]]["iqm"] for p in PROTOCOLS]
    err_low = [summary[p[0]]["iqm"] - summary[p[0]]["ci_low"] for p in PROTOCOLS]
    err_high = [summary[p[0]]["ci_high"] - summary[p[0]]["iqm"] for p in PROTOCOLS]

    x = np.arange(len(PROTOCOLS))
    ax2.bar(x, iqms, color=colors, width=0.58, alpha=0.9)
    ax2.errorbar(x, iqms, yerr=[err_low, err_high], fmt="none", ecolor="black", elinewidth=1.4, capsize=4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(-23.0, -19.5)
    ax2.set_title("Final IQM Return (95% Bootstrap CI)")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig("figures/r035_results.pdf", bbox_inches="tight")
    plt.savefig("figures/r035_results.png", dpi=300, bbox_inches="tight")
    print("Saved figures/r035_results.pdf and figures/r035_results.png")


if __name__ == "__main__":
    main()
