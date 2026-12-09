import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from src.eval.metrics import summarize_iqm

PROTOCOLS = [
    ("no_comm", "No-Comm", "#7f8c8d"),
    ("broadcast", "Broadcast", "#2980b9"),
    ("attention", "Attention", "#e67e22"),
    ("belief_attention", "Belief-Attention", "#27ae60"),
]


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


def main():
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
