KITTI 06, software backend. Query frames: known 270, new 184, excluded 97 (boundary 0, guard 97, band 0). 106 keyframes.
The gate fires on a LOW score. Positive: new location. Negative: known location.
Values with a range are the mean over seeds (min-max). The interval is a block-bootstrap 95% interval of the AUROC; for gates with seeds it is the envelope over the seeds.

| Gate | Seeds | AUROC | 95% interval | False wakes at 90% detected (oracle threshold) | Calibrated threshold: detected / false wakes on the other 70% | CPU ms per frame |
|---|---|---|---|---|---|---|
| Low-resolution descriptor distance, SALAD at 126x126 | 1 | 1.00 | 1.00-1.00 | 0.00 | 0.76 / 0.00 | not timed |
| Low-resolution descriptor distance, HOG 64x32 | 1 | 0.98 | 0.96-1.00 | 0.05 | 0.16 / 0.00 | 0.86 |
| SAD on 64x32 grey | 1 | 0.98 | 0.92-1.00 | 0.04 | 0.43 / 0.03 | 1.72 |
| Akida gate, 96x64, trained from scratch | 3 | 0.93 (0.91-0.94) | 0.84-0.98 | 0.20 (0.14-0.27) | 0.79 (0.70-0.96) / 0.17 (0.08-0.35) | 2.37 |
| VPRTempo-style network | 3 | 0.92 (0.91-0.93) | 0.79-0.99 | 0.17 (0.15-0.20) | 0.95 (0.93-0.96) / 0.19 (0.16-0.23) | 0.77 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 1 | 0.78 | 0.63-0.91 | 0.48 | 0.49 / 0.25 | 20.11 |
| Akida gate, pretrained backbone + on-chip learning, 160x160 | 1 | 0.78 | 0.61-0.90 | 0.46 | 0.79 / 0.31 | 16.29 |

Wake fraction w = p_new * TPR + (1 - p_new) * FPR at the 90%-detected point, when a share p_new of the stream is new.
Relocalization wakes are extra: the distance trigger (200 m) on this stream's poses, 640 m long.

| Gate | w at p_new=0.5 | w at p_new=0.2 | w at p_new=0.1 | w at p_new=0.05 | w at p_new=0.01 | Relocalization wakes (on known / new / excluded frames) |
|---|---|---|---|---|---|---|
| Low-resolution descriptor distance, SALAD at 126x126 | 0.45 | 0.18 | 0.09 | 0.04 | 0.01 | 3 (2 / 1 / 0) |
| Low-resolution descriptor distance, HOG 64x32 | 0.47 | 0.22 | 0.14 | 0.09 | 0.06 | 3 (2 / 1 / 0) |
| SAD on 64x32 grey | 0.47 | 0.21 | 0.12 | 0.08 | 0.05 | 2 (1 / 1 / 0) |
| Akida gate, 96x64, trained from scratch | 0.55 (0.52-0.59) | 0.34 (0.29-0.40) | 0.27 (0.22-0.34) | 0.23 (0.18-0.31) | 0.20 (0.15-0.28) | 3 (2 / 1 / 0) |
| VPRTempo-style network | 0.53 (0.52-0.55) | 0.32 (0.30-0.34) | 0.24 (0.22-0.27) | 0.21 (0.19-0.23) | 0.18 (0.16-0.20) | 3 (2 / 1 / 0) |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 0.69 | 0.57 | 0.52 | 0.50 | 0.49 | 2 (1 / 1 / 0) |
| Akida gate, pretrained backbone + on-chip learning, 160x160 | 0.68 | 0.55 | 0.50 | 0.48 | 0.46 | 2 (1 / 1 / 0) |

Energy per detected event: not measured for any gate (needs the board and the GPU).
