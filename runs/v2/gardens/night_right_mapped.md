GardensPoint Walking, keyframes day_left, query night_right, software backend, mapped framing. THE HARD CASE: night query against day keyframes.
The gate fires on a LOW score. Positive: new location (100 frames per fold). Negative: known location (100 frames).
Folds A / B. Values with a range are the mean over seeds or repeats (min-max). The interval is a block-bootstrap 95%
interval of the AUROC (blocks of 20 frames, so only 10 blocks per fold: the intervals are coarse); with several runs it is
the envelope. Thresholds are the oracle ones (set on the scored frames).

| Gate | Runs | AUROC, fold A | 95% interval A | AUROC, fold B | 95% interval B | False wakes at 90% detected, A / B | Recall@1 within 2, A / B |
|---|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 3 | 0.67 (0.60-0.71) | 0.40-0.93 | 0.45 (0.37-0.54) | 0.23-0.77 | 0.63 (0.51-0.70) / 0.93 (0.86-1.00) | 0.08 (0.06-0.11) / 0.09 (0.08-0.11) |
| Akida gate, the draft's saved model (one run) | 1 | 0.68 | 0.46-0.89 | 0.43 | 0.21-0.66 | 0.57 / 0.86 | 0.08 / 0.08 |
| SAD on 64x32 grey | 1 | 0.46 | 0.31-0.61 | 0.54 | 0.33-0.78 | 0.91 / 1.00 | 0.18 / 0.07 |
| Low-resolution descriptor distance, HOG 64x32 | 1 | 0.57 | 0.27-0.85 | 0.53 | 0.29-0.76 | 0.83 / 0.79 | 0.24 / 0.14 |
| VPRTempo-style network | 3 | 0.59 (0.50-0.63) | 0.33-0.87 | 0.53 (0.45-0.57) | 0.33-0.75 | 0.94 (0.91-0.97) / 0.93 (0.80-0.99) | 0.10 (0.08-0.13) / 0.06 (0.03-0.09) |
| Akida gate, pretrained backbone + on-chip learning, 224x224 (repeats, no seed) | 3 | 0.73 (0.73-0.74) | 0.44-0.97 | 0.57 (0.57-0.57) | 0.29-0.81 | 0.62 (0.61-0.63) / 0.75 (0.74-0.75) | 0.37 (0.34-0.40) / 0.22 (0.21-0.23) |

Akida gate (trained here, 3 seeds) above the other gate with separate intervals: fold A: SAD no, HOG no; fold B: SAD no, HOG no.

Low-resolution descriptor distance with SALAD at 126x126: not run on GardensPoint.
Energy per detected event: not measured.
