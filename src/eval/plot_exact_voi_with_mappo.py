from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

labels = [
    "DP No-Comm\n(0 bits)",
    "MAPPO\nNo-Comm",
    "DP 1-Bit\nGating",
    "MAPPO\nAttention",
    "MAPPO\nBelief-Attn",
    "DP Full\nOracle",
]
means = [13.11, 11.70, 10.94, 9.89, 8.32, 8.27]
errs  = [0.00,  0.74,  0.00,  2.15, 0.04, 0.00]
colors = ["#95a5a6", "#7f8c8d", "#5dade2", "#e67e22", "#16a085", "#2c3e50"]

fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=300)
x = np.arange(len(labels))
bars = ax.bar(x, means, yerr=errs, capsize=4, color=colors, width=0.56, error_kw={"elinewidth": 1.3, "ecolor": "#2c3e50"})

ax.axhline(8.27, linestyle="--", color="#2c3e50", alpha=0.65, linewidth=1.1, label="Exact Full-Observability DP Lower Bound ($J_0^* = 8.27$)")

for bar, val, err in zip(bars, means, errs):
    y_pos = val + err + 0.22
    ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:.2f}", ha="center", fontsize=9, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Expected Cumulative Cost $J_0$ ($\\downarrow$ Better)")
ax.set_title("Exact Belief-Space DP Bounds vs. Empirical Deep MARL ($4\\times 4$ Grid, $r_{\\mathrm{vis}}=1$)", fontweight="bold")
ax.set_ylim(0, 15.2)
ax.grid(axis="y", linestyle="--", alpha=0.28)
ax.legend(frameon=False, loc="upper right", fontsize=9)

Path("figures").mkdir(exist_ok=True)
plt.tight_layout()
plt.savefig("figures/exact_voi_gap.pdf", bbox_inches="tight")
plt.savefig("figures/exact_voi_gap.png", bbox_inches="tight")
plt.close(fig)
print("Updated figures/exact_voi_gap.pdf and .png")
