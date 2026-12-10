# Broad-spectrum visibility sweep

Each score is the mean return over the final 20 updates of each of five seeds (42–46). IQM and 95% confidence intervals use 10,000 bootstrap resamples (seed 42).

For MLP at radius 0.35, seeds 43–46 were copied from validated, pre-existing two-layer encoder runs to encoder-qualified filenames; original files were retained. All seed-42 logs in these tables use encoder-qualified filenames; no legacy-named seed-42 logs are included.

## MLP

| Radius | Protocol | Seeds | IQM | 95% CI |
|---:|---|---:|---:|---:|
| 0.20 | no_comm | 5 | -22.41 | [-23.21, -21.54] |
| 0.20 | broadcast | 5 | -21.76 | [-22.11, -21.32] |
| 0.20 | attention | 5 | -21.92 | [-22.34, -21.23] |
| 0.20 | belief_attention | 5 | -21.30 | [-21.77, -21.08] |
| 0.35 | no_comm | 5 | -21.44 | [-21.76, -21.27] |
| 0.35 | broadcast | 5 | -20.89 | [-21.11, -20.55] |
| 0.35 | attention | 5 | -21.16 | [-21.85, -20.51] |
| 0.35 | belief_attention | 5 | -20.72 | [-21.11, -20.36] |
| 0.55 | no_comm | 5 | -18.67 | [-18.86, -18.34] |
| 0.55 | broadcast | 5 | -18.72 | [-19.19, -17.94] |
| 0.55 | attention | 5 | -18.20 | [-18.47, -17.74] |
| 0.55 | belief_attention | 5 | -17.97 | [-18.65, -17.51] |
| 0.80 | no_comm | 5 | -16.97 | [-18.32, -16.66] |
| 0.80 | broadcast | 5 | -16.82 | [-17.17, -16.66] |
| 0.80 | attention | 5 | -17.18 | [-17.57, -16.85] |
| 0.80 | belief_attention | 5 | -16.56 | [-16.94, -16.42] |

## GRU

| Radius | Protocol | Seeds | IQM | 95% CI |
|---:|---|---:|---:|---:|
| 0.20 | no_comm | 5 | -22.21 | [-22.93, -22.04] |
| 0.20 | broadcast | 5 | -21.82 | [-22.56, -21.43] |
| 0.20 | attention | 5 | -21.96 | [-22.36, -21.23] |
| 0.20 | belief_attention | 5 | -21.82 | [-22.05, -21.12] |
| 0.35 | no_comm | 5 | -22.03 | [-22.11, -21.86] |
| 0.35 | broadcast | 5 | -21.35 | [-21.80, -20.89] |
| 0.35 | attention | 5 | -21.82 | [-22.36, -21.60] |
| 0.35 | belief_attention | 5 | -21.36 | [-21.68, -20.67] |
| 0.55 | no_comm | 5 | -19.41 | [-20.00, -18.88] |
| 0.55 | broadcast | 5 | -18.89 | [-19.33, -18.19] |
| 0.55 | attention | 5 | -18.72 | [-19.30, -18.56] |
| 0.55 | belief_attention | 5 | -18.75 | [-20.35, -18.08] |
| 0.80 | no_comm | 5 | -17.27 | [-17.66, -16.80] |
| 0.80 | broadcast | 5 | -17.29 | [-17.77, -16.74] |
| 0.80 | attention | 5 | -17.35 | [-18.45, -17.13] |
| 0.80 | belief_attention | 5 | -16.86 | [-17.16, -16.58] |

