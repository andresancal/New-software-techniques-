ST LUCIA, keyframes from 100909_0845, software backend, mapped framing.
The gate fires on a LOW score. Positive: new location. Negative: known location (GPS: a keyframe within 10 m, same heading). New: no keyframe within 25 m. In between: excluded.
Cell: AUROC, mean over seeds or repeats (min-max) [95% block-bootstrap interval, envelope over the runs], then the
false-wake rate at 90% detected with the ORACLE threshold (set on the scored frames).

Fold A: keyframes from 0-2000 m of the route

| Gate | Runs | query 100909_1000 | query 100909_1210 | query 100909_1410 |
|---|---|---|---|---|
| frames: known / new / excluded | | 1451 / 771 / 38 | 1419 / 691 / 29 | 1408 / 785 / 36 |
| Akida gate, 96x64, trained from scratch | 3 | 0.79 (0.73-0.83) [0.66-0.88], 0.46 | 0.54 (0.52-0.56) [0.43-0.64], 0.79 | 0.49 (0.43-0.63) [0.34-0.71], 0.90 |
| SAD on 64x32 grey | 1 | 0.89 [0.84-0.93], 0.26 | 0.75 [0.67-0.83], 0.59 | 0.61 [0.53-0.71], 0.81 |
| Low-resolution descriptor distance, HOG 64x32 | 1 | 0.92 [0.88-0.96], 0.15 | 0.79 [0.72-0.85], 0.45 | 0.42 [0.33-0.51], 0.88 |
| VPRTempo-style network | 3 | 0.74 (0.71-0.76) [0.63-0.82], 0.40 | 0.78 (0.77-0.79) [0.71-0.84], 0.48 | 0.60 (0.57-0.63) [0.51-0.70], 0.78 |
| Low-resolution descriptor distance, SALAD at 126x126 | 1 | 1.00 [1.00-1.00], 0.00 | 1.00 [1.00-1.00], 0.00 | 1.00 [0.99-1.00], 0.00 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 (repeats, no seed) | 3 | 0.60 (0.59-0.61) [0.51-0.69], 0.81 | 0.52 (0.51-0.52) [0.42-0.61], 0.85 | 0.52 (0.52-0.53) [0.45-0.61], 0.91 |

Fold A, Akida gate (trained here) above the other gate with separate intervals: 100909_1000: SAD no, HOG no; 100909_1210: SAD no, HOG no; 100909_1410: SAD no, HOG no.

Fold B: keyframes from 2000-4000 m of the route

| Gate | Runs | query 100909_1000 | query 100909_1210 | query 100909_1410 |
|---|---|---|---|---|
| frames: known / new / excluded | | 1427 / 769 / 64 | 1312 / 703 / 124 | 1502 / 670 / 57 |
| Akida gate, 96x64, trained from scratch | 3 | 0.72 (0.70-0.75) [0.62-0.82], 0.67 | 0.58 (0.55-0.60) [0.46-0.69], 0.83 | 0.58 (0.58-0.59) [0.47-0.68], 0.88 |
| SAD on 64x32 grey | 1 | 0.89 [0.83-0.94], 0.33 | 0.76 [0.68-0.83], 0.54 | 0.60 [0.50-0.69], 0.76 |
| Low-resolution descriptor distance, HOG 64x32 | 1 | 0.90 [0.85-0.94], 0.25 | 0.71 [0.63-0.78], 0.55 | 0.57 [0.48-0.65], 0.77 |
| VPRTempo-style network | 3 | 0.87 (0.85-0.87) [0.80-0.92], 0.25 | 0.77 (0.76-0.78) [0.68-0.84], 0.45 | 0.60 (0.56-0.66) [0.50-0.72], 0.69 |
| Low-resolution descriptor distance, SALAD at 126x126 | 1 | 1.00 [1.00-1.00], 0.00 | 1.00 [0.99-1.00], 0.00 | 1.00 [1.00-1.00], 0.00 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 (repeats, no seed) | 3 | 0.67 (0.67-0.67) [0.60-0.74], 0.66 | 0.64 (0.64-0.64) [0.56-0.73], 0.76 | 0.76 (0.75-0.76) [0.69-0.83], 0.56 |

Fold B, Akida gate (trained here) above the other gate with separate intervals: 100909_1000: SAD no, HOG no; 100909_1210: SAD no, HOG no; 100909_1410: SAD no, HOG no.

Akida gate above BOTH SAD and HOG with separate intervals (fold/query): none.

SALAD at 126x126 runs on a CPU here: only its distances are used, its energy is not measured.
Energy per detected event: not measured.
