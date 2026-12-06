COLD-Freiburg, part A. Software backend, mapped framing: the gate fires on a LOW score.
Training runs: cloudy1, cloudy2, night1, night2, sunny1, sunny2, sunny3. Held-out runs (never used for training or tuning): cloudy3, night3, sunny4; extended path: extended cloudy1, extended sunny1.
Cell: AUROC of new against known on the 5-frame mean, mean over seeds (min-max) [95% block-bootstrap interval, envelope over seeds],
then the false-wake rate at 90% of the new frames detected with the ORACLE threshold (set on the scored frames).

## Split A: left out of the map: ST-A, TL-A (119 keyframes)

Held-out runs of the standard path:

| Setting | Gate | Runs | cloudy3 | night3 | sunny4 | held-out runs pooled |
|---|---|---|---|---|---|---|
| | frames: known / new | | 607 / 135 | 583 / 138 | 642 / 140 | 1832 / 413 |
| 1 | Akida gate | 3 | 0.54 (0.44-0.67) [0.23-0.82], 0.82 | 0.55 (0.44-0.72) [0.23-0.92], 0.83 | 0.72 (0.58-0.80) [0.39-0.91], 0.56 | 0.60 (0.48-0.73) [0.36-0.83], 0.76 |
| 1 | SAD | 1 | 0.69 [0.54-0.81], 0.54 | 0.69 [0.54-0.83], 0.57 | 0.72 [0.59-0.84], 0.40 | 0.70 [0.63-0.77], 0.50 |
| 1 | HOG | 1 | 0.97 [0.91-1.00], 0.13 | 0.94 [0.87-0.98], 0.15 | 0.95 [0.89-0.99], 0.14 | 0.95 [0.92-0.98], 0.15 |
| all | Akida gate | 3 | 1.00 (0.99-1.00) [0.99-1.00], 0.01 | 0.98 (0.98-0.98) [0.95-1.00], 0.05 | 0.94 (0.92-0.96) [0.85-0.99], 0.15 | 0.97 (0.96-0.98) [0.94-0.99], 0.07 |
| all | SAD | 1 | 0.88 [0.81-0.94], 0.21 | 0.87 [0.76-0.95], 0.29 | 0.84 [0.74-0.91], 0.21 | 0.86 [0.82-0.91], 0.24 |
| all | HOG | 1 | 0.97 [0.94-0.99], 0.07 | 0.97 [0.94-0.99], 0.06 | 0.94 [0.89-0.98], 0.14 | 0.96 [0.93-0.98], 0.09 |
| all_notmap | Akida gate, margin against 'not in the map' | 3 | 1.00 (1.00-1.00) [0.99-1.00], 0.00 | 1.00 (1.00-1.00) [0.99-1.00], 0.01 | 1.00 (0.99-1.00) [0.98-1.00], 0.01 | 1.00 (0.99-1.00) [0.99-1.00], 0.01 |
| all_notmap | Akida gate, keyframe outputs only | 3 | 1.00 (1.00-1.00) [0.99-1.00], 0.00 | 0.99 (0.98-1.00) [0.96-1.00], 0.03 | 0.98 (0.97-0.99) [0.94-1.00], 0.05 | 0.99 (0.98-0.99) [0.96-1.00], 0.02 |
| all_notmap | SAD, margin against 'not in the map' | 1 | 0.99 [0.96-1.00], 0.02 | 0.99 [0.98-1.00], 0.02 | 0.99 [0.97-1.00], 0.04 | 0.99 [0.98-1.00], 0.03 |
| all_notmap | HOG, margin against 'not in the map' | 1 | 0.97 [0.94-0.99], 0.07 | 0.96 [0.91-0.99], 0.10 | 0.97 [0.93-1.00], 0.08 | 0.97 [0.95-0.98], 0.09 |

Extended path (known = on route + off route; new = rooms left out + rooms only the extended path enters). Last columns, pooled runs: share of the frames of each kind on which the gate fires at the oracle threshold, and the AUROC of new against the off-route known frames only.

| Setting | Gate | extended cloudy1 | extended sunny1 | extended runs pooled | Fires: on route / off route / new left out / new other rooms | AUROC, new against off route only |
|---|---|---|---|---|---|---|
| | frames: known on route / off route / new | 667 / 57 / 306 | 541 / 98 / 478 | | | |
| 1 | Akida gate | 0.72 (0.67-0.74) [0.55-0.84], 0.65 | 0.57 (0.48-0.63) [0.36-0.75], 0.85 | 0.63 (0.57-0.68) [0.49-0.76], 0.77 | 0.75 / 0.92 / 0.98 / 0.85 | 0.36 (0.33-0.38) [0.22-0.50] |
| 1 | SAD | 0.72 [0.60-0.83], 0.74 | 0.69 [0.58-0.79], 0.79 | 0.70 [0.62-0.78], 0.79 | 0.77 / 0.97 / 1.00 / 0.85 | 0.53 [0.41-0.64] |
| 1 | HOG | 0.92 [0.87-0.96], 0.21 | 0.87 [0.80-0.92], 0.35 | 0.89 [0.85-0.93], 0.27 | 0.22 / 0.65 / 0.97 / 0.86 | 0.74 [0.61-0.85] |
| all | Akida gate | 0.90 (0.88-0.92) [0.78-0.97], 0.28 | 0.83 (0.81-0.88) [0.70-0.94], 0.51 | 0.87 (0.85-0.90) [0.78-0.94], 0.44 | 0.39 / 0.80 / 1.00 / 0.85 | 0.61 (0.52-0.70) [0.38-0.80] |
| all | SAD | 0.87 [0.78-0.95], 0.38 | 0.81 [0.70-0.89], 0.55 | 0.84 [0.76-0.89], 0.52 | 0.47 / 0.93 / 1.00 / 0.85 | 0.54 [0.42-0.66] |
| all | HOG | 0.95 [0.91-0.98], 0.13 | 0.90 [0.83-0.94], 0.24 | 0.92 [0.88-0.95], 0.18 | 0.10 / 0.74 / 0.96 / 0.87 | 0.68 [0.56-0.81] |
| all_notmap | Akida gate, margin against 'not in the map' | 0.97 (0.95-0.98) [0.90-0.99], 0.10 | 0.93 (0.91-0.94) [0.84-0.98], 0.21 | 0.95 (0.93-0.96) [0.89-0.98], 0.15 | 0.10 / 0.55 / 1.00 / 0.85 | 0.81 (0.77-0.86) [0.65-0.94] |
| all_notmap | Akida gate, keyframe outputs only | 0.95 (0.95-0.95) [0.90-0.99], 0.12 | 0.90 (0.89-0.92) [0.80-0.97], 0.24 | 0.92 (0.92-0.94) [0.87-0.96], 0.18 | 0.11 / 0.78 / 1.00 / 0.85 | 0.68 (0.61-0.77) [0.48-0.86] |
| all_notmap | SAD, margin against 'not in the map' | 0.93 [0.88-0.97], 0.17 | 0.91 [0.85-0.96], 0.21 | 0.92 [0.88-0.95], 0.19 | 0.11 / 0.80 / 1.00 / 0.85 | 0.64 [0.50-0.76] |
| all_notmap | HOG, margin against 'not in the map' | 0.93 [0.89-0.97], 0.17 | 0.88 [0.80-0.94], 0.28 | 0.90 [0.86-0.94], 0.22 | 0.15 / 0.77 / 0.97 / 0.86 | 0.67 [0.56-0.78] |

Recall@1 within 2 keyframes on the known frames with a keyframe at their pose (mean over seeds):

| Setting | Gate | cloudy3 | night3 | sunny4 | extended cloudy1 | extended sunny1 |
|---|---|---|---|---|---|---|
| 1 | Akida gate | 0.44 | 0.36 | 0.47 | 0.82 | 0.83 |
| 1 | SAD | 0.54 | 0.49 | 0.61 | 0.56 | 0.60 |
| 1 | HOG | 0.62 | 0.55 | 0.60 | 0.68 | 0.69 |
| all | Akida gate | 0.96 | 0.94 | 0.82 | 0.97 | 0.93 |
| all | SAD | 0.82 | 0.84 | 0.84 | 0.90 | 0.85 |
| all | HOG | 0.91 | 0.86 | 0.78 | 0.90 | 0.88 |
| all_notmap | Akida gate | 0.95 | 0.95 | 0.80 | 0.96 | 0.95 |
| all_notmap | SAD | 0.82 | 0.84 | 0.84 | 0.90 | 0.85 |
| all_notmap | HOG | 0.91 | 0.86 | 0.78 | 0.90 | 0.88 |

Setting all_notmap, the rule with no threshold (fire when the output 'not in the map' is the largest on the 5-frame mean): detected / false wakes

| Gate | cloudy3 | night3 | sunny4 | held-out runs pooled | extended cloudy1 | extended sunny1 | extended runs pooled |
|---|---|---|---|---|---|---|---|
| Akida gate, margin against 'not in the map' | 0.99 / 0.02 | 0.90 / 0.01 | 1.00 / 0.07 | 0.96 / 0.03 | 0.68 / 0.02 | 0.75 / 0.09 | 0.72 / 0.05 |
| SAD, margin against 'not in the map' | 0.97 / 0.05 | 0.91 / 0.02 | 0.95 / 0.07 | 0.94 / 0.05 | 0.60 / 0.08 | 0.65 / 0.10 | 0.63 / 0.09 |
| HOG, margin against 'not in the map' | 0.81 / 0.05 | 0.61 / 0.04 | 0.84 / 0.05 | 0.75 / 0.05 | 0.55 / 0.04 | 0.54 / 0.09 | 0.54 / 0.06 |

Akida gate against SAD and HOG with the same images, separate intervals (above / BELOW / no):

- 1, Akida gate: cloudy3: SAD no, HOG BELOW; night3: SAD no, HOG no; sunny4: SAD no, HOG no; held-out runs pooled: SAD no, HOG BELOW; extended cloudy1: SAD no, HOG BELOW; extended sunny1: SAD no, HOG BELOW; extended runs pooled: SAD no, HOG BELOW
- all, Akida gate: cloudy3: SAD above, HOG no; night3: SAD no, HOG no; sunny4: SAD no, HOG no; held-out runs pooled: SAD above, HOG no; extended cloudy1: SAD no, HOG no; extended sunny1: SAD no, HOG no; extended runs pooled: SAD no, HOG no
- all_notmap, Akida gate, margin against 'not in the map': cloudy3: SAD no, HOG no; night3: SAD no, HOG above; sunny4: SAD no, HOG no; held-out runs pooled: SAD no, HOG above; extended cloudy1: SAD no, HOG no; extended sunny1: SAD no, HOG no; extended runs pooled: SAD no, HOG no
- all_notmap, Akida gate, keyframe outputs only: cloudy3: SAD no, HOG no; night3: SAD no, HOG no; sunny4: SAD no, HOG no; held-out runs pooled: SAD no, HOG no; extended cloudy1: SAD no, HOG no; extended sunny1: SAD no, HOG no; extended runs pooled: SAD no, HOG no
- held-out runs pooled: best HOG row is all_notmap, HOG, margin against 'not in the map' (0.97). Network rows against it: 1, Akida gate 0.60 BELOW; all, Akida gate 0.97 no; all_notmap, Akida gate, margin against 'not in the map' 1.00 above; all_notmap, Akida gate, keyframe outputs only 0.99 no
- extended runs pooled: best HOG row is all, HOG (0.92). Network rows against it: 1, Akida gate 0.63 BELOW; all, Akida gate 0.87 no; all_notmap, Akida gate, margin against 'not in the map' 0.95 no; all_notmap, Akida gate, keyframe outputs only 0.92 no

## Split B: left out of the map: PA-A, 2PO1-A (117 keyframes)

Held-out runs of the standard path:

| Setting | Gate | Runs | cloudy3 | night3 | sunny4 | held-out runs pooled |
|---|---|---|---|---|---|---|
| | frames: known / new | | 609 / 146 | 599 / 155 | 592 / 183 | 1800 / 484 |
| 1 | Akida gate | 3 | 0.67 (0.63-0.70) [0.46-0.82], 0.61 | 0.59 (0.54-0.62) [0.33-0.78], 0.74 | 0.64 (0.55-0.72) [0.41-0.83], 0.66 | 0.62 (0.56-0.66) [0.47-0.74], 0.68 |
| 1 | SAD | 1 | 0.93 [0.88-0.98], 0.18 | 0.86 [0.78-0.92], 0.31 | 0.91 [0.83-0.96], 0.23 | 0.90 [0.86-0.93], 0.24 |
| 1 | HOG | 1 | 0.94 [0.88-0.98], 0.14 | 0.81 [0.68-0.90], 0.32 | 0.90 [0.83-0.95], 0.21 | 0.88 [0.83-0.92], 0.22 |
| all | Akida gate | 3 | 0.92 (0.90-0.94) [0.80-0.99], 0.24 | 0.85 (0.79-0.92) [0.53-0.97], 0.52 | 0.77 (0.70-0.82) [0.56-0.91], 0.45 | 0.85 (0.84-0.85) [0.77-0.92], 0.35 |
| all | SAD | 1 | 0.99 [0.98-1.00], 0.03 | 0.98 [0.95-0.99], 0.07 | 0.96 [0.91-0.99], 0.09 | 0.98 [0.96-0.99], 0.07 |
| all | HOG | 1 | 0.99 [0.97-1.00], 0.03 | 0.98 [0.96-1.00], 0.05 | 0.97 [0.94-0.99], 0.07 | 0.98 [0.96-0.99], 0.07 |
| all_notmap | Akida gate, margin against 'not in the map' | 3 | 0.97 (0.95-0.97) [0.88-1.00], 0.15 | 0.96 (0.92-0.99) [0.82-1.00], 0.17 | 0.87 (0.84-0.89) [0.72-0.96], 0.34 | 0.93 (0.92-0.95) [0.87-0.97], 0.20 |
| all_notmap | Akida gate, keyframe outputs only | 3 | 0.98 (0.95-1.00) [0.89-1.00], 0.06 | 0.95 (0.88-0.99) [0.78-1.00], 0.18 | 0.90 (0.87-0.93) [0.78-0.98], 0.22 | 0.94 (0.93-0.97) [0.88-0.98], 0.17 |
| all_notmap | SAD, margin against 'not in the map' | 1 | 0.96 [0.92-0.99], 0.08 | 0.97 [0.94-1.00], 0.05 | 0.93 [0.87-0.97], 0.15 | 0.95 [0.93-0.97], 0.09 |
| all_notmap | HOG, margin against 'not in the map' | 1 | 0.96 [0.92-0.99], 0.09 | 0.99 [0.97-1.00], 0.04 | 0.93 [0.88-0.97], 0.16 | 0.96 [0.94-0.98], 0.10 |

Extended path (known = on route + off route; new = rooms left out + rooms only the extended path enters). Last columns, pooled runs: share of the frames of each kind on which the gate fires at the oracle threshold, and the AUROC of new against the off-route known frames only.

| Setting | Gate | extended cloudy1 | extended sunny1 | extended runs pooled | Fires: on route / off route / new left out / new other rooms | AUROC, new against off route only |
|---|---|---|---|---|---|---|
| | frames: known on route / off route / new | 627 / 57 / 299 | 571 / 105 / 429 | | | |
| 1 | Akida gate | 0.69 (0.61-0.75) [0.49-0.86], 0.73 | 0.63 (0.57-0.66) [0.47-0.75], 0.78 | 0.66 (0.59-0.70) [0.51-0.77], 0.76 | 0.74 / 0.91 / 0.91 / 0.90 | 0.38 (0.31-0.42) [0.22-0.57] |
| 1 | SAD | 0.90 [0.83-0.96], 0.27 | 0.84 [0.78-0.91], 0.40 | 0.87 [0.81-0.91], 0.33 | 0.26 / 0.78 / 0.98 / 0.87 | 0.70 [0.60-0.79] |
| 1 | HOG | 0.94 [0.90-0.97], 0.18 | 0.84 [0.78-0.90], 0.35 | 0.89 [0.85-0.93], 0.26 | 0.21 / 0.62 / 0.91 / 0.89 | 0.76 [0.65-0.84] |
| all | Akida gate | 0.92 (0.89-0.93) [0.83-0.97], 0.18 | 0.86 (0.83-0.89) [0.77-0.94], 0.33 | 0.89 (0.86-0.91) [0.82-0.94], 0.25 | 0.19 / 0.71 / 0.92 / 0.89 | 0.65 (0.58-0.74) [0.47-0.83] |
| all | SAD | 0.96 [0.91-0.99], 0.11 | 0.90 [0.84-0.95], 0.25 | 0.92 [0.89-0.96], 0.18 | 0.11 / 0.75 / 0.96 / 0.88 | 0.69 [0.58-0.80] |
| all | HOG | 0.97 [0.94-0.99], 0.10 | 0.94 [0.90-0.97], 0.14 | 0.95 [0.93-0.97], 0.13 | 0.06 / 0.59 / 0.88 / 0.91 | 0.77 [0.68-0.86] |
| all_notmap | Akida gate, margin against 'not in the map' | 0.98 (0.97-0.98) [0.95-1.00], 0.07 | 0.94 (0.90-0.97) [0.84-0.99], 0.19 | 0.96 (0.94-0.98) [0.90-0.99], 0.13 | 0.07 / 0.52 / 0.91 / 0.90 | 0.85 (0.77-0.89) [0.67-0.95] |
| all_notmap | Akida gate, keyframe outputs only | 0.97 (0.97-0.98) [0.93-1.00], 0.07 | 0.93 (0.92-0.97) [0.86-0.99], 0.19 | 0.95 (0.94-0.97) [0.91-0.99], 0.14 | 0.07 / 0.62 / 0.91 / 0.90 | 0.78 (0.68-0.86) [0.58-0.92] |
| all_notmap | SAD, margin against 'not in the map' | 0.95 [0.91-0.98], 0.11 | 0.92 [0.88-0.96], 0.21 | 0.94 [0.91-0.96], 0.16 | 0.09 / 0.67 / 0.95 / 0.88 | 0.72 [0.64-0.80] |
| all_notmap | HOG, margin against 'not in the map' | 0.94 [0.90-0.98], 0.14 | 0.92 [0.88-0.96], 0.16 | 0.93 [0.90-0.96], 0.13 | 0.07 / 0.59 / 0.91 / 0.89 | 0.74 [0.64-0.82] |

Recall@1 within 2 keyframes on the known frames with a keyframe at their pose (mean over seeds):

| Setting | Gate | cloudy3 | night3 | sunny4 | extended cloudy1 | extended sunny1 |
|---|---|---|---|---|---|---|
| 1 | Akida gate | 0.48 | 0.38 | 0.51 | 0.83 | 0.82 |
| 1 | SAD | 0.54 | 0.43 | 0.56 | 0.57 | 0.56 |
| 1 | HOG | 0.62 | 0.46 | 0.59 | 0.67 | 0.64 |
| all | Akida gate | 0.96 | 0.92 | 0.81 | 0.96 | 0.93 |
| all | SAD | 0.83 | 0.82 | 0.82 | 0.88 | 0.82 |
| all | HOG | 0.87 | 0.86 | 0.79 | 0.93 | 0.86 |
| all_notmap | Akida gate | 0.94 | 0.92 | 0.81 | 0.95 | 0.91 |
| all_notmap | SAD | 0.83 | 0.82 | 0.82 | 0.88 | 0.82 |
| all_notmap | HOG | 0.87 | 0.86 | 0.79 | 0.93 | 0.86 |

Setting all_notmap, the rule with no threshold (fire when the output 'not in the map' is the largest on the 5-frame mean): detected / false wakes

| Gate | cloudy3 | night3 | sunny4 | held-out runs pooled | extended cloudy1 | extended sunny1 | extended runs pooled |
|---|---|---|---|---|---|---|---|
| Akida gate, margin against 'not in the map' | 0.75 / 0.03 | 0.66 / 0.01 | 0.61 / 0.12 | 0.67 / 0.05 | 0.83 / 0.03 | 0.84 / 0.12 | 0.83 / 0.08 |
| SAD, margin against 'not in the map' | 0.60 / 0.04 | 0.52 / 0.02 | 0.53 / 0.06 | 0.55 / 0.04 | 0.51 / 0.04 | 0.66 / 0.08 | 0.60 / 0.06 |
| HOG, margin against 'not in the map' | 0.83 / 0.07 | 0.67 / 0.02 | 0.57 / 0.06 | 0.68 / 0.05 | 0.53 / 0.04 | 0.59 / 0.08 | 0.57 / 0.06 |

Akida gate against SAD and HOG with the same images, separate intervals (above / BELOW / no):

- 1, Akida gate: cloudy3: SAD BELOW, HOG BELOW; night3: SAD BELOW, HOG no; sunny4: SAD no, HOG BELOW; held-out runs pooled: SAD BELOW, HOG BELOW; extended cloudy1: SAD no, HOG BELOW; extended sunny1: SAD BELOW, HOG BELOW; extended runs pooled: SAD BELOW, HOG BELOW
- all, Akida gate: cloudy3: SAD no, HOG no; night3: SAD no, HOG no; sunny4: SAD no, HOG BELOW; held-out runs pooled: SAD BELOW, HOG BELOW; extended cloudy1: SAD no, HOG no; extended sunny1: SAD no, HOG no; extended runs pooled: SAD no, HOG no
- all_notmap, Akida gate, margin against 'not in the map': cloudy3: SAD no, HOG no; night3: SAD no, HOG no; sunny4: SAD no, HOG no; held-out runs pooled: SAD no, HOG no; extended cloudy1: SAD no, HOG no; extended sunny1: SAD no, HOG no; extended runs pooled: SAD no, HOG no
- all_notmap, Akida gate, keyframe outputs only: cloudy3: SAD no, HOG no; night3: SAD no, HOG no; sunny4: SAD no, HOG no; held-out runs pooled: SAD no, HOG no; extended cloudy1: SAD no, HOG no; extended sunny1: SAD no, HOG no; extended runs pooled: SAD no, HOG no
- held-out runs pooled: best HOG row is all, HOG (0.98). Network rows against it: 1, Akida gate 0.62 BELOW; all, Akida gate 0.85 BELOW; all_notmap, Akida gate, margin against 'not in the map' 0.93 no; all_notmap, Akida gate, keyframe outputs only 0.94 no
- extended runs pooled: best HOG row is all, HOG (0.95). Network rows against it: 1, Akida gate 0.66 BELOW; all, Akida gate 0.89 no; all_notmap, Akida gate, margin against 'not in the map' 0.96 no; all_notmap, Akida gate, keyframe outputs only 0.95 no

## The trained models

Fit on the AKD1000 device model (MapMode.Minimal); agreement of the Akida model with the 4-bit Keras model on the frames of one held-out run;
accuracy of the Akida model on its own training images as seen at inference (keyframe within 2; for the class 'not in the map': named as such).

| Split | Setting | Seed | Images | Steps float + QAT | Processors of 78 | Akida vs Keras: correlation / top-1 | Own keyframes within 2 | All training images within 2 | 'Not in the map' images named so / keyframe images named so | Loss float first -> last | Loss QAT first -> last | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 1 | 0 | 119 | 3000 + 1500 | 4 | 0.9987 / 0.853 | 1.00 | 1.00 | - | 2.80 -> 1.61 | 1.68 -> 1.63 | 8 |
| A | 1 | 1 | 119 | 3000 + 1500 | 4 | 0.9981 / 0.821 | 1.00 | 1.00 | - | 2.81 -> 1.63 | 1.73 -> 1.65 | 8 |
| A | 1 | 2 | 119 | 3000 + 1500 | 4 | 0.9987 / 0.876 | 1.00 | 1.00 | - | 2.75 -> 1.60 | 1.68 -> 1.62 | 9 |
| A | all | 0 | 772 | 19460 + 9730 | 4 | 0.9977 / 0.870 | 1.00 | 0.99 | - | 2.35 -> 1.67 | 1.79 -> 1.71 | 43 |
| A | all | 1 | 772 | 19460 + 9730 | 4 | 0.9978 / 0.865 | 0.98 | 0.99 | - | 2.37 -> 1.67 | 1.78 -> 1.73 | 44 |
| A | all | 2 | 772 | 19460 + 9730 | 4 | 0.9979 / 0.898 | 1.00 | 0.99 | - | 2.31 -> 1.67 | 1.77 -> 1.71 | 49 |
| A | all_notmap | 0 | 1129 | 28460 + 14230 | 4 | 0.9975 / 0.906 | 0.99 | 0.99 | 1.00 / 0.00 | 1.81 -> 1.16 | 1.26 -> 1.20 | 74 |
| A | all_notmap | 1 | 1129 | 28460 + 14230 | 4 | 0.9975 / 0.890 | 1.00 | 1.00 | 1.00 / 0.00 | 1.77 -> 1.16 | 1.27 -> 1.20 | 73 |
| A | all_notmap | 2 | 1129 | 28460 + 14230 | 4 | 0.9975 / 0.898 | 0.99 | 0.98 | 1.00 / 0.01 | 1.77 -> 1.16 | 1.26 -> 1.19 | 73 |
| B | 1 | 0 | 117 | 3000 + 1500 | 4 | 0.9985 / 0.872 | 1.00 | 1.00 | - | 2.70 -> 1.61 | 1.68 -> 1.62 | 9 |
| B | 1 | 1 | 117 | 3000 + 1500 | 4 | 0.9988 / 0.872 | 0.99 | 0.99 | - | 2.80 -> 1.63 | 1.73 -> 1.65 | 8 |
| B | 1 | 2 | 117 | 3000 + 1500 | 4 | 0.9988 / 0.861 | 1.00 | 1.00 | - | 2.75 -> 1.61 | 1.68 -> 1.62 | 6 |
| B | all | 0 | 779 | 19970 + 9990 | 4 | 0.9981 / 0.895 | 1.00 | 0.99 | - | 2.31 -> 1.67 | 1.76 -> 1.70 | 50 |
| B | all | 1 | 779 | 19970 + 9990 | 4 | 0.9981 / 0.877 | 1.00 | 0.99 | - | 2.35 -> 1.67 | 1.77 -> 1.72 | 49 |
| B | all | 2 | 779 | 19970 + 9990 | 4 | 0.9980 / 0.891 | 1.00 | 1.00 | - | 2.30 -> 1.67 | 1.76 -> 1.70 | 50 |
| B | all_notmap | 0 | 1130 | 28970 + 14490 | 4 | 0.9975 / 0.898 | 0.98 | 0.99 | 1.00 / 0.01 | 1.82 -> 1.19 | 1.29 -> 1.23 | 74 |
| B | all_notmap | 1 | 1130 | 28970 + 14490 | 4 | 0.9982 / 0.908 | 1.00 | 0.98 | 0.98 / 0.01 | 1.84 -> 1.20 | 1.30 -> 1.25 | 68 |
| B | all_notmap | 2 | 1130 | 28970 + 14490 | 4 | 0.9978 / 0.879 | 0.98 | 0.99 | 0.99 / 0.01 | 1.84 -> 1.20 | 1.29 -> 1.24 | 68 |

Loss per epoch of every model: loss_curves.png and results.json (key chip).

Not run here: the pretrained gate, the VPRTempo-style gate, SALAD, the calibrated threshold, energy, the board.
