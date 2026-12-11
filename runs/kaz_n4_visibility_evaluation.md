# KAZ N=4 Visibility and Encoder Evaluation

Environment: PettingZoo `knights_archers_zombies_v11` via `KAZVisibilityWrapper`; all results are fresh greedy evaluation rollouts, not training-log returns.
Protocol: 40 episodes per checkpoint, reset seeds 999–1038, and a fixed 150-cycle maximum per episode. All cohorts use these same held-out evaluation settings regardless of their training horizon; GRU state is reset at every episode.
Each episode return sums the per-cycle mean reward across the four fixed agent slots. The IQM and 95% bootstrap interval use `summarize_iqm` over the checkpoint-level mean returns (10,000 resamples, bootstrap seed 42); each checkpoint is one seed-level unit. Load and attention entropy are timestep means within checkpoint, then reported as mean ± sample SD across checkpoint seeds.

## Results

A singleton cohort has a degenerate interval from `summarize_iqm`; interpret its uncertainty cautiously.

| Radius | Protocol | Encoder / actor | Training cohort (cycles / episodes per update) | Seeds | IQM [95% CI] | Message load (mean ± SD) | Attention entropy (mean ± SD) |
|---:|---|---|---|---:|---:|---:|---:|
| 0.15 | attention | gru (GRU) | 25 / 16 | 5 | 0.725 [0.604, 0.846] | 1.000 ± 0.000 | 0.372 ± 0.296 |
| 0.15 | belief_attention | gru (GRU) | 25 / 16 | 5 | 0.527 [0.323, 0.940] | 1.000 ± 0.000 | 0.630 ± 0.283 |
| 0.15 | broadcast | gru (GRU) | 25 / 16 | 5 | 0.821 [0.398, 1.029] | 1.000 ± 0.000 | 1.099 ± 0.000 |
| 0.15 | no_comm | gru (GRU) | 25 / 16 | 5 | 0.787 [0.558, 1.023] | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 0.25 | attention | gru (GRU) | 25 / 16 | 5 | 0.737 [0.198, 1.042] | 1.000 ± 0.000 | 0.488 ± 0.149 |
| 0.25 | belief_attention | gru (GRU) | 25 / 16 | 5 | 0.446 [0.360, 0.731] | 1.000 ± 0.000 | 0.404 ± 0.296 |
| 0.25 | broadcast | gru (GRU) | 25 / 16 | 5 | 0.700 [0.377, 0.898] | 1.000 ± 0.000 | 1.099 ± 0.000 |
| 0.25 | no_comm | gru (GRU) | 25 / 16 | 5 | 0.783 [0.454, 1.008] | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 0.35 | attention | gru (GRU) | 150 / 8 | 5 | 1.121 [0.888, 1.246] | 1.000 ± 0.000 | 0.768 ± 0.238 |
| 0.35 | attention | gru (GRU) | 25 / 16 | 5 | 0.510 [0.040, 0.929] | 1.000 ± 0.000 | 0.647 ± 0.223 |
| 0.35 | belief_attention | gru (GRU) | 150 / 8 | 5 | 1.065 [0.948, 1.144] | 1.000 ± 0.000 | 1.048 ± 0.043 |
| 0.35 | belief_attention | gru (GRU) | 25 / 16 | 5 | 0.679 [0.423, 0.879] | 1.000 ± 0.000 | 0.843 ± 0.193 |
| 0.35 | broadcast | gru (GRU) | 150 / 8 | 5 | 1.008 [0.902, 1.106] | 1.000 ± 0.000 | 1.099 ± 0.000 |
| 0.35 | broadcast | gru (GRU) | 25 / 16 | 5 | 0.433 [0.167, 0.721] | 1.000 ± 0.000 | 1.099 ± 0.000 |
| 0.35 | no_comm | gru (GRU) | 150 / 8 | 5 | 0.996 [0.838, 1.165] | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 0.35 | no_comm | gru (GRU) | 25 / 16 | 5 | 0.733 [0.373, 0.908] | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 0.50 | attention | gru (GRU) | 25 / 16 | 5 | 0.531 [0.308, 0.827] | 1.000 ± 0.000 | 0.487 ± 0.374 |
| 0.50 | belief_attention | gru (GRU) | 25 / 16 | 5 | 0.677 [0.275, 0.971] | 1.000 ± 0.000 | 0.480 ± 0.173 |
| 0.50 | broadcast | gru (GRU) | 25 / 16 | 5 | 0.825 [0.760, 0.950] | 1.000 ± 0.000 | 1.099 ± 0.000 |
| 0.50 | no_comm | gru (GRU) | 25 / 16 | 5 | 0.652 [0.233, 0.871] | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Missing requested checkpoints

- Radius 0.15, `no_comm`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_no_comm_mlp_N4_r0.15_seed42.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.15_seed43.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.15_seed44.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.15_seed45.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.15_seed46.pt`.
- Radius 0.15, `broadcast`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_broadcast_mlp_N4_r0.15_seed42.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.15_seed43.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.15_seed44.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.15_seed45.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.15_seed46.pt`.
- Radius 0.15, `attention`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_attention_mlp_N4_r0.15_seed42.pt`, `checkpoints/kaz_attention_mlp_N4_r0.15_seed43.pt`, `checkpoints/kaz_attention_mlp_N4_r0.15_seed44.pt`, `checkpoints/kaz_attention_mlp_N4_r0.15_seed45.pt`, `checkpoints/kaz_attention_mlp_N4_r0.15_seed46.pt`.
- Radius 0.15, `belief_attention`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_belief_attention_mlp_N4_r0.15_seed42.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.15_seed43.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.15_seed44.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.15_seed45.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.15_seed46.pt`.
- Radius 0.25, `no_comm`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_no_comm_mlp_N4_r0.25_seed42.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.25_seed43.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.25_seed44.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.25_seed45.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.25_seed46.pt`.
- Radius 0.25, `broadcast`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_broadcast_mlp_N4_r0.25_seed42.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.25_seed43.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.25_seed44.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.25_seed45.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.25_seed46.pt`.
- Radius 0.25, `attention`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_attention_mlp_N4_r0.25_seed42.pt`, `checkpoints/kaz_attention_mlp_N4_r0.25_seed43.pt`, `checkpoints/kaz_attention_mlp_N4_r0.25_seed44.pt`, `checkpoints/kaz_attention_mlp_N4_r0.25_seed45.pt`, `checkpoints/kaz_attention_mlp_N4_r0.25_seed46.pt`.
- Radius 0.25, `belief_attention`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_belief_attention_mlp_N4_r0.25_seed42.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.25_seed43.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.25_seed44.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.25_seed45.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.25_seed46.pt`.
- Radius 0.35, `no_comm`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_no_comm_mlp_N4_r0.35_seed42.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.35_seed43.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.35_seed44.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.35_seed45.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.35_seed46.pt`.
- Radius 0.35, `broadcast`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_broadcast_mlp_N4_r0.35_seed42.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.35_seed43.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.35_seed44.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.35_seed45.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.35_seed46.pt`.
- Radius 0.35, `attention`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_attention_mlp_N4_r0.35_seed42.pt`, `checkpoints/kaz_attention_mlp_N4_r0.35_seed43.pt`, `checkpoints/kaz_attention_mlp_N4_r0.35_seed44.pt`, `checkpoints/kaz_attention_mlp_N4_r0.35_seed45.pt`, `checkpoints/kaz_attention_mlp_N4_r0.35_seed46.pt`.
- Radius 0.35, `belief_attention`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_belief_attention_mlp_N4_r0.35_seed42.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.35_seed43.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.35_seed44.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.35_seed45.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.35_seed46.pt`.
- Radius 0.50, `no_comm`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_no_comm_mlp_N4_r0.5_seed42.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.5_seed43.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.5_seed44.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.5_seed45.pt`, `checkpoints/kaz_no_comm_mlp_N4_r0.5_seed46.pt`.
- Radius 0.50, `broadcast`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_broadcast_mlp_N4_r0.5_seed42.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.5_seed43.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.5_seed44.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.5_seed45.pt`, `checkpoints/kaz_broadcast_mlp_N4_r0.5_seed46.pt`.
- Radius 0.50, `attention`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_attention_mlp_N4_r0.5_seed42.pt`, `checkpoints/kaz_attention_mlp_N4_r0.5_seed43.pt`, `checkpoints/kaz_attention_mlp_N4_r0.5_seed44.pt`, `checkpoints/kaz_attention_mlp_N4_r0.5_seed45.pt`, `checkpoints/kaz_attention_mlp_N4_r0.5_seed46.pt`.
- Radius 0.50, `belief_attention`, `mlp`: missing seeds 42, 43, 44, 45, 46; expected `checkpoints/kaz_belief_attention_mlp_N4_r0.5_seed42.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.5_seed43.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.5_seed44.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.5_seed45.pt`, `checkpoints/kaz_belief_attention_mlp_N4_r0.5_seed46.pt`.

## Exclusions and checkpoint differences

- Excluded 36 gated checkpoints (not pooled with ungated evaluation):
  - `checkpoints/kaz_attention_gru_N4_r0.15_tau0.15_seed42.pt`: radius=0.15, `attention`, `gru`, seed 42, gate_tau=0.15.
  - `checkpoints/kaz_attention_gru_N4_r0.15_tau0.15_seed43.pt`: radius=0.15, `attention`, `gru`, seed 43, gate_tau=0.15.
  - `checkpoints/kaz_attention_gru_N4_r0.15_tau0.15_seed44.pt`: radius=0.15, `attention`, `gru`, seed 44, gate_tau=0.15.
  - `checkpoints/kaz_attention_gru_N4_r0.15_tau0.3_seed42.pt`: radius=0.15, `attention`, `gru`, seed 42, gate_tau=0.30.
  - `checkpoints/kaz_attention_gru_N4_r0.15_tau0.3_seed43.pt`: radius=0.15, `attention`, `gru`, seed 43, gate_tau=0.30.
  - `checkpoints/kaz_attention_gru_N4_r0.15_tau0.3_seed44.pt`: radius=0.15, `attention`, `gru`, seed 44, gate_tau=0.30.
  - `checkpoints/kaz_attention_gru_N4_r0.15_tau0.45_seed42.pt`: radius=0.15, `attention`, `gru`, seed 42, gate_tau=0.45.
  - `checkpoints/kaz_attention_gru_N4_r0.15_tau0.45_seed43.pt`: radius=0.15, `attention`, `gru`, seed 43, gate_tau=0.45.
  - `checkpoints/kaz_attention_gru_N4_r0.15_tau0.45_seed44.pt`: radius=0.15, `attention`, `gru`, seed 44, gate_tau=0.45.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.15_tau0.15_seed42.pt`: radius=0.15, `belief_attention`, `gru`, seed 42, gate_tau=0.15.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.15_tau0.15_seed43.pt`: radius=0.15, `belief_attention`, `gru`, seed 43, gate_tau=0.15.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.15_tau0.15_seed44.pt`: radius=0.15, `belief_attention`, `gru`, seed 44, gate_tau=0.15.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.15_tau0.3_seed42.pt`: radius=0.15, `belief_attention`, `gru`, seed 42, gate_tau=0.30.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.15_tau0.3_seed43.pt`: radius=0.15, `belief_attention`, `gru`, seed 43, gate_tau=0.30.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.15_tau0.3_seed44.pt`: radius=0.15, `belief_attention`, `gru`, seed 44, gate_tau=0.30.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.15_tau0.45_seed42.pt`: radius=0.15, `belief_attention`, `gru`, seed 42, gate_tau=0.45.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.15_tau0.45_seed43.pt`: radius=0.15, `belief_attention`, `gru`, seed 43, gate_tau=0.45.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.15_tau0.45_seed44.pt`: radius=0.15, `belief_attention`, `gru`, seed 44, gate_tau=0.45.
  - `checkpoints/kaz_attention_gru_N4_r0.25_tau0.15_seed42.pt`: radius=0.25, `attention`, `gru`, seed 42, gate_tau=0.15.
  - `checkpoints/kaz_attention_gru_N4_r0.25_tau0.15_seed43.pt`: radius=0.25, `attention`, `gru`, seed 43, gate_tau=0.15.
  - `checkpoints/kaz_attention_gru_N4_r0.25_tau0.15_seed44.pt`: radius=0.25, `attention`, `gru`, seed 44, gate_tau=0.15.
  - `checkpoints/kaz_attention_gru_N4_r0.25_tau0.3_seed42.pt`: radius=0.25, `attention`, `gru`, seed 42, gate_tau=0.30.
  - `checkpoints/kaz_attention_gru_N4_r0.25_tau0.3_seed43.pt`: radius=0.25, `attention`, `gru`, seed 43, gate_tau=0.30.
  - `checkpoints/kaz_attention_gru_N4_r0.25_tau0.3_seed44.pt`: radius=0.25, `attention`, `gru`, seed 44, gate_tau=0.30.
  - `checkpoints/kaz_attention_gru_N4_r0.25_tau0.45_seed42.pt`: radius=0.25, `attention`, `gru`, seed 42, gate_tau=0.45.
  - `checkpoints/kaz_attention_gru_N4_r0.25_tau0.45_seed43.pt`: radius=0.25, `attention`, `gru`, seed 43, gate_tau=0.45.
  - `checkpoints/kaz_attention_gru_N4_r0.25_tau0.45_seed44.pt`: radius=0.25, `attention`, `gru`, seed 44, gate_tau=0.45.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.25_tau0.15_seed42.pt`: radius=0.25, `belief_attention`, `gru`, seed 42, gate_tau=0.15.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.25_tau0.15_seed43.pt`: radius=0.25, `belief_attention`, `gru`, seed 43, gate_tau=0.15.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.25_tau0.15_seed44.pt`: radius=0.25, `belief_attention`, `gru`, seed 44, gate_tau=0.15.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.25_tau0.3_seed42.pt`: radius=0.25, `belief_attention`, `gru`, seed 42, gate_tau=0.30.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.25_tau0.3_seed43.pt`: radius=0.25, `belief_attention`, `gru`, seed 43, gate_tau=0.30.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.25_tau0.3_seed44.pt`: radius=0.25, `belief_attention`, `gru`, seed 44, gate_tau=0.30.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.25_tau0.45_seed42.pt`: radius=0.25, `belief_attention`, `gru`, seed 42, gate_tau=0.45.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.25_tau0.45_seed43.pt`: radius=0.25, `belief_attention`, `gru`, seed 43, gate_tau=0.45.
  - `checkpoints/kaz_belief_attention_gru_N4_r0.25_tau0.45_seed44.pt`: radius=0.25, `belief_attention`, `gru`, seed 44, gate_tau=0.45.
- No incompatible target checkpoints found.
- No evaluation failures.

Training cohorts discovered (evaluation remains fixed across cohorts):
- GRU: `max_cycles=150`, `episodes_per_update=8` (20 ungated checkpoints).
- GRU: `max_cycles=25`, `episodes_per_update=16` (80 ungated checkpoints).
