KITTI 00, software backend. Query frames: known 614, new 1561, excluded 96 (boundary 4, guard 92, band 0). 314 keyframes.
The gate fires on a LOW score. Positive: new location. Negative: known location.
Values with a range are the mean over seeds (min-max). The interval is a block-bootstrap 95% interval of the AUROC; for gates with seeds it is the envelope over the seeds.

| Gate | Seeds | AUROC | 95% interval | False wakes at 90% detected (oracle threshold) | Calibrated threshold: detected / false wakes on the other 70% | CPU ms per frame |
|---|---|---|---|---|---|---|
| Low-resolution descriptor distance, HOG 64x32 | 1 | 0.91 | 0.84-0.96 | 0.14 | 0.93 / 0.12 | 0.83 |
| VPRTempo-style network | 3 | 0.91 (0.89-0.92) | 0.84-0.96 | 0.20 (0.20-0.22) | 0.90 (0.88-0.93) / 0.18 (0.16-0.19) | 0.97 |
| SAD on 64x32 grey | 1 | 0.89 | 0.83-0.95 | 0.18 | 0.90 / 0.16 | 2.38 |
| Akida gate, 96x64, trained from scratch | 3 | 0.88 (0.86-0.90) | 0.80-0.94 | 0.37 (0.30-0.49) | 0.95 (0.95-0.96) / 0.56 (0.52-0.65) | 2.65 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 1 | 0.78 | 0.70-0.85 | 0.54 | 0.98 / 0.59 | 22.97 |

Wake fraction w = p_new * TPR + (1 - p_new) * FPR at the 90%-detected point, when a share p_new of the stream is new.
Relocalization wakes are extra: the distance trigger (200 m) on this stream's poses, 2024 m long.

| Gate | w at p_new=0.5 | w at p_new=0.2 | w at p_new=0.1 | w at p_new=0.05 | w at p_new=0.01 | Relocalization wakes (on known / new / excluded frames) |
|---|---|---|---|---|---|---|
| Low-resolution descriptor distance, HOG 64x32 | 0.52 | 0.29 | 0.22 | 0.18 | 0.15 | 7 (2 / 5 / 0) |
| VPRTempo-style network | 0.55 (0.55-0.56) | 0.34 (0.34-0.35) | 0.27 (0.27-0.29) | 0.24 (0.23-0.25) | 0.21 (0.20-0.23) | 9 (3 / 6 / 0) |
| SAD on 64x32 grey | 0.54 | 0.32 | 0.25 | 0.22 | 0.19 | 8 (3 / 5 / 0) |
| Akida gate, 96x64, trained from scratch | 0.64 (0.60-0.69) | 0.48 (0.42-0.57) | 0.42 (0.36-0.53) | 0.40 (0.33-0.51) | 0.38 (0.31-0.49) | 7 (2 / 5 / 0) |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 0.72 | 0.61 | 0.58 | 0.56 | 0.54 | 7 (3 / 4 / 0) |

Energy per detected event: not measured for any gate (needs the board and the GPU).
