KITTI 05, software backend. Query frames: known 259, new 1024, excluded 98 (boundary 0, guard 98, band 0). 185 keyframes.
The gate fires on a LOW score. Positive: new location. Negative: known location.
Values with a range are the mean over seeds (min-max). The interval is a block-bootstrap 95% interval of the AUROC; for gates with seeds it is the envelope over the seeds.

| Gate | Seeds | AUROC | 95% interval | False wakes at 90% detected (oracle threshold) | Calibrated threshold: detected / false wakes on the other 70% | CPU ms per frame |
|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 3 | 0.90 (0.89-0.92) | 0.79-0.98 | 0.17 (0.14-0.20) | 0.83 (0.74-0.94) / 0.18 (0.13-0.22) | 2.39 |
| Low-resolution descriptor distance, HOG 64x32 | 1 | 0.86 | 0.73-0.96 | 0.25 | 0.93 / 0.23 | 0.83 |
| SAD on 64x32 grey | 1 | 0.83 | 0.71-0.93 | 0.37 | 0.82 / 0.26 | 1.80 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 1 | 0.71 | 0.57-0.84 | 0.65 | 0.87 / 0.40 | 22.80 |
| VPRTempo-style network | 3 | 0.68 (0.66-0.70) | 0.52-0.84 | 0.54 (0.53-0.56) | 0.84 (0.68-0.92) / 0.45 (0.34-0.52) | 0.81 |

Wake fraction w = p_new * TPR + (1 - p_new) * FPR at the 90%-detected point, when a share p_new of the stream is new.
Relocalization wakes are extra: the distance trigger (200 m) on this stream's poses, 1203 m long.

| Gate | w at p_new=0.5 | w at p_new=0.2 | w at p_new=0.1 | w at p_new=0.05 | w at p_new=0.01 | Relocalization wakes (on known / new / excluded frames) |
|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 0.54 (0.52-0.55) | 0.32 (0.29-0.34) | 0.25 (0.22-0.27) | 0.21 (0.18-0.23) | 0.18 (0.15-0.20) | 5 (0 / 5 / 0) |
| Low-resolution descriptor distance, HOG 64x32 | 0.57 | 0.38 | 0.31 | 0.28 | 0.25 | 5 (1 / 4 / 0) |
| SAD on 64x32 grey | 0.64 | 0.48 | 0.43 | 0.40 | 0.38 | 4 (1 / 3 / 0) |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 0.78 | 0.70 | 0.67 | 0.66 | 0.65 | 4 (1 / 3 / 0) |
| VPRTempo-style network | 0.72 (0.72-0.73) | 0.61 (0.61-0.63) | 0.58 (0.57-0.59) | 0.56 (0.55-0.58) | 0.55 (0.54-0.56) | 5 (2 / 3 / 0) |

Energy per detected event: not measured for any gate (needs the board and the GPU).
