GardensPoint Walking, keyframes day_left, query day_right, software backend, mapped framing.
The gate fires on a LOW score. Positive: new location (100 frames per fold). Negative: known location (100 frames).
Folds A / B. Values with a range are the mean over seeds or repeats (min-max). The interval is a block-bootstrap 95%
interval of the AUROC (blocks of 20 frames, so only 10 blocks per fold: the intervals are coarse); with several runs it is
the envelope. Thresholds are the oracle ones (set on the scored frames).

| Gate | Runs | AUROC, fold A | 95% interval A | AUROC, fold B | 95% interval B | False wakes at 90% detected, A / B | Recall@1 within 2, A / B |
|---|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 3 | 0.93 (0.91-0.95) | 0.80-0.99 | 0.85 (0.81-0.89) | 0.58-1.00 | 0.13 (0.08-0.18) / 0.26 (0.20-0.29) | 0.84 (0.83-0.84) / 0.69 (0.61-0.74) |
| Akida gate, the draft's saved model (one run) | 1 | 0.93 | 0.87-0.98 | 0.88 | 0.66-1.00 | 0.25 / 0.22 | 0.79 / 0.75 |
| SAD on 64x32 grey | 1 | 0.78 | 0.56-0.97 | 0.89 | 0.74-0.98 | 0.44 / 0.24 | 0.55 / 0.52 |
| Low-resolution descriptor distance, HOG 64x32 | 1 | 0.80 | 0.58-0.96 | 0.82 | 0.61-0.98 | 0.52 / 0.41 | 0.73 / 0.47 |
| VPRTempo-style network | 3 | 0.66 (0.60-0.72) | 0.34-0.91 | 0.37 (0.21-0.53) | 0.05-0.69 | 0.64 (0.53-0.79) / 0.95 (0.88-1.00) | 0.18 (0.17-0.19) / 0.17 (0.13-0.22) |
| Akida gate, pretrained backbone + on-chip learning, 224x224 (repeats, no seed) | 3 | 0.91 (0.91-0.92) | 0.74-1.00 | 0.84 (0.84-0.84) | 0.67-0.97 | 0.18 (0.17-0.20) / 0.35 (0.34-0.36) | 0.74 (0.73-0.75) / 0.51 (0.49-0.53) |

Akida gate (trained here, 3 seeds) above the other gate with separate intervals: fold A: SAD no, HOG no; fold B: SAD no, HOG no.

Low-resolution descriptor distance with SALAD at 126x126: not run on GardensPoint.
Energy per detected event: not measured.
