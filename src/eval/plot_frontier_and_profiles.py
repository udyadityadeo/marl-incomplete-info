import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11.5,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "no_comm": "#7f8c8d",
    "broadcast": "#2980b9",
    "attention": "#e67e22",
    "belief_attention": "#16a085",
}
LABELS = {
    "no_comm": "NoComm",
    "broadcast": "Broadcast",
    "attention": "Attention (TarMAC)",
    "belief_attention": "BeliefAttention",
}
MARKERS = {
    "simple_spread": "o",
    "kaz": "s",
    "cooperative_pong": "^",
}
SEEDS = tuple(range(42, 52))


def load_frontier_data(summary_path: Path):
    """Use the ten-seed summary, never stale hard-coded experiment values."""
    summary = json.loads(summary_path.read_text())
    specs = {
        "simple_spread": ("mlp", 0.35, "simple_spread (MLP, N=3, r=0.35)\ntraining"),
        "kaz": ("gru", 0.35, "KAZ (GRU, N=4, r=0.35)\ntraining"),
        "cooperative_pong": ("gru", 0.45, "cooperative_pong (GRU, N=2, r=0.45)\nheld-out"),
    }
    data = {}
    for env, (encoder, radius, label) in specs.items():
        summary_env = "cpong" if env == "cooperative_pong" else env
        data[env] = {"label": label + ", n=10", "iqm": {}, "mse": {}}
        for comm in COLORS:
            key = f"{summary_env}/{encoder}/r{radius}/{comm}"
            stats = summary["summaries"][key]
            values = summary["metrics"][key]
            if stats["n_seeds"] != len(SEEDS) or any(
                len(values[field]) != len(SEEDS)
                for field in ("returns", "probe_mse", "loads", "entropies")
            ):
                raise ValueError(f"Expected ten seed-level values for {key}")
            data[env]["iqm"][comm] = float(stats["iqm"])
            data[env]["mse"][comm] = float(np.mean(values["probe_mse"]))
        if data[env]["mse"]["no_comm"] <= 0:
            raise ValueError(f"Cannot normalize by nonpositive baseline MSE for {env}")
    return data


def plot_belief_performance_frontier(out_dir: Path):
    """
    Plots Normalized IQM Return (up) vs. Normalized State-Recovery MSE (down)
    across all 3 environments (simple_spread, KAZ, cooperative_pong).
    Normalize each environment separately:
      - NMSE = MSE / MSE(no_comm)  (1.0 = NoComm baseline, lower is better)
      - NormScore = (IQM - IQM_min) / (IQM_max - IQM_min) per environment
    """
    data = load_frontier_data(Path("runs/ten_seed_all_envs_data.json"))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), dpi=300)

    for ax, (env_key, env_data) in zip(axes, data.items()):
        base_mse = env_data["mse"]["no_comm"]
        vals = list(env_data["iqm"].values())
        v_min, v_max = min(vals), max(vals)

        # Connect protocols in architectural progression
        order = ["no_comm", "broadcast", "attention", "belief_attention"]
        xs = [env_data["mse"][c] / base_mse for c in order]
        ys = [(env_data["iqm"][c] - v_min) / (v_max - v_min + 1e-8) for c in order]
        ax.plot(xs, ys, color="#bdc3c7", linestyle="--", linewidth=1.1, zorder=1)

        for c in order:
            x = env_data["mse"][c] / base_mse
            y = (env_data["iqm"][c] - v_min) / (v_max - v_min + 1e-8)
            ax.scatter(
                x, y,
                color=COLORS[c],
                marker=MARKERS[env_key],
                s=95 if c == "belief_attention" else 70,
                edgecolors="black" if c == "belief_attention" else "white",
                linewidths=1.0,
                label=LABELS[c],
                zorder=3,
            )
            ax.annotate(
                f"{env_data['iqm'][c]:.2f}",
                (x, y),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
                color="#2c3e50",
            )

        ax.axvline(1.0, color="#95a5a6", linestyle=":", linewidth=0.9)
        ax.set_title(env_data["label"], fontweight="bold")
        ax.set_xlabel(r"Normalized State MSE ($\downarrow$, rel. to NoComm)")
        ax.set_ylim(-0.15, 1.18)
        ax.grid(True, linestyle="--", alpha=0.3)

    axes[0].set_ylabel(r"Normalized Task Return ($\uparrow$)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    plt.tight_layout()
    plt.subplots_adjust(top=0.84)

    fig.savefig(out_dir / "belief_performance_frontier.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "belief_performance_frontier.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_dir / 'belief_performance_frontier.pdf'}")


def load_r035_runs(runs_dir: Path):
    """Loads final scores and attention entropy curves for simple_spread N=3, r=0.35."""
    protocols = ["no_comm", "broadcast", "attention", "belief_attention"]
    final_scores = {}
    entropy_curves = {}

    for c in protocols:
        files = [runs_dir / f"{c}_mlp_N3_r0.35_seed{seed}.csv" for seed in SEEDS]

        scores, curves = [], []
        for p in files:
            with open(p, "r") as f:
                rows = list(csv.DictReader(f))
            if len(rows) != 1000 or [int(row["update"]) for row in rows] != list(range(1, 1001)):
                raise ValueError(f"Expected 1,000 ordered updates in {p}")
            rets = [float(r["mean_return"]) for r in rows]
            ents = [float(r["attn_entropy"]) for r in rows]
            scores.append(np.mean(rets[-20:]))
            curves.append(ents)

        final_scores[c] = np.array(scores, dtype=float)
        if curves:
            min_len = min(len(x) for x in curves)
            entropy_curves[c] = np.array([x[:min_len] for x in curves], dtype=float)

    return final_scores, entropy_curves


def plot_profiles_and_entropy(runs_dir: Path, out_dir: Path):
    """
    Panel A: rliable Performance Profile P(Normalized Score > tau)
    Panel B: Attention Shannon Entropy H(alpha_t^i) over training updates
    """
    final_scores, entropy_curves = load_r035_runs(runs_dir)
    all_vals = np.concatenate([v for v in final_scores.values() if len(v) > 0])
    s_min, s_max = float(np.min(all_vals)), float(np.max(all_vals))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=300)

    # Panel A: rliable Performance Profiles
    taus = np.linspace(0.0, 1.0, 200)
    for c, vals in final_scores.items():
        if len(vals) == 0:
            continue
        norm_vals = (vals - s_min) / (s_max - s_min + 1e-8)
        profile = [np.mean(norm_vals >= t) for t in taus]
        ax1.plot(
            taus, profile,
            color=COLORS[c],
            linewidth=2.2 if c == "belief_attention" else 1.8,
            label=f"{LABELS[c]} (n={len(vals)})",
        )

    ax1.set_title(r"Performance Profile ($N=3, r_{\mathrm{vis}}=0.35$)", fontweight="bold")
    ax1.set_xlabel(r"Normalized Score Threshold $\tau$")
    ax1.set_ylabel(r"Fraction of Runs $\mathbb{P}(\mathrm{Score} \geq \tau)$")
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.9)

    # Panel B: Attention Entropy Trajectories
    for c in ["broadcast", "attention", "belief_attention"]:
        mat = entropy_curves.get(c)
        if mat is None or len(mat) == 0:
            continue
        updates = np.arange(1, mat.shape[1] + 1)
        # Smooth with a 25-update moving window for clean readability
        kernel = np.ones(25) / 25.0
        smoothed = np.array([np.convolve(row, kernel, mode="valid") for row in mat])
        x_sm = updates[12 : 12 + smoothed.shape[1]]
        mean = smoothed.mean(axis=0)
        std = smoothed.std(axis=0)

        ax2.plot(x_sm, mean, color=COLORS[c], linewidth=2.0, label=LABELS[c])
        ax2.fill_between(x_sm, mean - std, mean + std, color=COLORS[c], alpha=0.16)

    ax2.axhline(np.log(2), color="#2980b9", linestyle=":", linewidth=1.0)
    ax2.set_title(r"Attention Routing Entropy $\mathcal{H}(\alpha_t^i)$ Over Training", fontweight="bold")
    ax2.set_xlabel("PPO Training Update")
    ax2.set_ylabel("Shannon Entropy (nats)")
    ax2.set_ylim(0.20, 0.78)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(out_dir / "profiles_and_entropy.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "profiles_and_entropy.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_dir / 'profiles_and_entropy.pdf'}")


if __name__ == "__main__":
    out = Path("figures")
    out.mkdir(exist_ok=True)
    plot_belief_performance_frontier(out)
    plot_profiles_and_entropy(Path("runs"), out)
