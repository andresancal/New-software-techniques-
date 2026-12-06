# Results summary

Written by `python make_summary.py` from the stored result files. Nothing here is estimated.

- **software backend**: an Akida model run on the Akida software backend on a CPU. Not the chip.
- **CPU, not an Akida model**: SAD, HOG, the VPRTempo-style network and SALAD, computed with NumPy or PyTorch on a CPU.
- **board**: measured on the AKD1000. No board run has been made yet, so every board row says "not measured".
- **GPU**: the heavy descriptor (SALAD) on a GPU. Not run yet either.
- **not measured**: there is no number. The command that would produce it is in `BOARD_CHECKLIST.md`.

Cells of the AUROC tables: AUROC of new against known on the 5-frame mean, mean over seeds (min-max) [95% block-bootstrap
interval], then the false-wake rate at 90% of the new frames detected with the oracle threshold. Mapped framing: the gate
fires on a low score. Details of each experiment: `README.md`.

## GardensPoint Walking

Keyframes `day_left`, 100 per fold. Cells: fold A / fold B.

Query `day_right` (same location, looks somewhat different)

| Measured on | Gate | Runs | AUROC, A / B | 95% interval, A / B | False wakes at 90% detected, A / B | Recall@1 within 2, A / B |
|---|---|---|---|---|---|---|
| software backend | Akida, trained from scratch | 3 seeds | 0.93 (0.91-0.95) / 0.85 (0.81-0.89) | 0.80-0.99 / 0.58-1.00 | 0.13 (0.08-0.18) / 0.26 (0.20-0.29) | 0.84 / 0.69 (0.61-0.74) |
| software backend | Akida, the draft's saved model | 1 | 0.93 / 0.88 | 0.87-0.98 / 0.66-1.00 | 0.25 / 0.22 | 0.79 / 0.75 |
| CPU, not an Akida model | SAD | 1 | 0.78 / 0.89 | 0.56-0.97 / 0.74-0.98 | 0.44 / 0.24 | 0.55 / 0.52 |
| CPU, not an Akida model | HOG | 1 | 0.80 / 0.82 | 0.58-0.96 / 0.61-0.98 | 0.52 / 0.41 | 0.73 / 0.47 |
| CPU, not an Akida model | VPRTempo-style | 3 seeds | 0.66 (0.60-0.72) / 0.37 (0.21-0.53) | 0.34-0.91 / 0.05-0.69 | 0.64 / 0.95 | 0.18 / 0.17 |
| software backend | Pretrained 224x224 | 3 repeats | 0.91 (0.91-0.92) / 0.84 (0.84-0.84) | 0.74-1.00 / 0.67-0.97 | 0.18 / 0.35 | 0.74 / 0.51 |

Query `night_right` (**the hard case**: a night query against day keyframes)

| Measured on | Gate | Runs | AUROC, A / B | 95% interval, A / B | False wakes at 90% detected, A / B | Recall@1 within 2, A / B |
|---|---|---|---|---|---|---|
| software backend | Akida, trained from scratch | 3 seeds | 0.67 (0.60-0.71) / 0.45 (0.37-0.54) | 0.40-0.93 / 0.23-0.77 | 0.63 (0.51-0.70) / 0.93 (0.86-1.00) | 0.08 / 0.09 |
| software backend | Akida, the draft's saved model | 1 | 0.68 / 0.43 | 0.46-0.89 / 0.21-0.66 | 0.57 / 0.86 | 0.08 / 0.08 |
| CPU, not an Akida model | SAD | 1 | 0.46 / 0.54 | 0.31-0.61 / 0.33-0.78 | 0.91 / 1.00 | 0.18 / 0.07 |
| CPU, not an Akida model | HOG | 1 | 0.57 / 0.53 | 0.27-0.85 / 0.29-0.76 | 0.83 / 0.79 | 0.24 / 0.14 |
| CPU, not an Akida model | VPRTempo-style | 3 seeds | 0.59 (0.50-0.63) / 0.53 (0.45-0.57) | 0.33-0.87 / 0.33-0.75 | 0.94 / 0.93 | 0.10 / 0.06 |
| software backend | Pretrained 224x224 | 3 repeats | 0.73 (0.73-0.74) / 0.57 (0.57-0.57) | 0.44-0.97 / 0.29-0.81 | 0.62 / 0.75 | 0.37 / 0.22 |

Software dry run of the gates that go on the board (`hil_run.py`, oracle threshold):

| Measured on | Quantity | `gardens_A` | `gardens_B` |
|---|---|---|---|
| software backend | Model | `draft_reference/gate_A.fbz` | `draft_reference/gate_B.fbz` |
| software backend | Sequence, frames | gardens_A_day_right, 200 | gardens_B_day_right, 200 |
| software backend | AUROC, new against known | 0.93 | 0.88 |
| software backend | Oracle threshold | 4.3450 | 5.1086 |
| software backend | Wakes at that threshold | 115 | 112 |
| software backend | `predict()` per frame on the host CPU, median ms | 2.56 | 2.76 |

On the AKD1000 (`run_board_all.sh`, results in `runs/v2/board_<name>/`):

| Measured on | Quantity | `gardens_A` | `gardens_B` |
|---|---|---|---|
| board | Device version | not measured | not measured |
| board | `predict()` per frame seen from the host, median ms | not measured | not measured |
| board | Frames per second of the chip for a batch (`model.statistics`) | not measured | not measured |
| board | Idle floor before inference, mW | not measured | not measured |
| board | Energy per frame with the floor, mJ (board statistics) | not measured | not measured |
| board | Energy per frame without the floor, mJ (board statistics) | not measured | not measured |
| board | Energy per frame at the replay rate with the floor, mJ | not measured | not measured |
| board | Energy per frame at the replay rate without the floor, mJ | not measured | not measured |
| board | Board against software: correlation of the raw scores | not measured | not measured |
| board | Board against software: largest absolute score difference | not measured | not measured |
| board | Board against software: frames with another wake decision | not measured | not measured |
| GPU | Descriptor (SALAD on a GPU), mJ per frame | not measured | not measured |
| board and GPU | Energy per detected event, mJ | not measured | not measured |
| board and GPU | Utility criterion Eg < (1 - w) Ed holds | not measured | not measured |

## St Lucia

One view per keyframe: keyframes from the 08:45 traverse, queries the later traverses of the same day.

Fold A (keyframes: 0 to 2000 m of the route, 340 keyframes)

| Measured on | Gate | Query 10:00 (1 h 15 later) | Query 12:10 | Query 14:10 |
|---|---|---|---|---|
| software backend | Akida, trained (3 seeds) | 0.79 [0.66-0.88], 0.46. Seeds 0.73, 0.83, 0.80 | 0.54 [0.43-0.64], 0.79. Seeds 0.53, 0.56, 0.52 | 0.49 [0.34-0.71], 0.90. Seeds 0.43, 0.43, 0.63 |
| CPU, not an Akida model | SAD | 0.89 [0.84-0.93], 0.26 | 0.75 [0.67-0.83], 0.59 | 0.61 [0.53-0.71], 0.81 |
| CPU, not an Akida model | HOG | 0.92 [0.88-0.96], 0.15 | 0.79 [0.72-0.85], 0.45 | 0.42 [0.33-0.51], 0.88 |
| CPU, not an Akida model | VPRTempo-style (3 seeds) | 0.74 [0.63-0.82], 0.40 | 0.78 [0.71-0.84], 0.48 | 0.60 [0.51-0.70], 0.78 |
| software backend | Pretrained 224x224 (3 repeats) | 0.60 [0.51-0.69], 0.81 | 0.52 [0.42-0.61], 0.85 | 0.52 [0.45-0.61], 0.91 |
| CPU, not an Akida model | SALAD at 126x126 (CPU) | 1.00 [1.00-1.00], 0.00 | 1.00 [1.00-1.00], 0.00 | 1.00 [0.99-1.00], 0.00 |

Fold B (keyframes: 2000 to 4000 m, 332 keyframes)

| Measured on | Gate | Query 10:00 | Query 12:10 | Query 14:10 |
|---|---|---|---|---|
| software backend | Akida, trained (3 seeds) | 0.72 [0.62-0.82], 0.67. Seeds 0.71, 0.70, 0.75 | 0.58 [0.46-0.69], 0.83. Seeds 0.55, 0.60, 0.60 | 0.58 [0.47-0.68], 0.88. Seeds 0.58, 0.59, 0.58 |
| CPU, not an Akida model | SAD | 0.89 [0.83-0.94], 0.33 | 0.76 [0.68-0.83], 0.54 | 0.60 [0.50-0.69], 0.76 |
| CPU, not an Akida model | HOG | 0.90 [0.85-0.94], 0.25 | 0.71 [0.63-0.78], 0.55 | 0.57 [0.48-0.65], 0.77 |
| CPU, not an Akida model | VPRTempo-style (3 seeds) | 0.87 [0.80-0.92], 0.25 | 0.77 [0.68-0.84], 0.45 | 0.60 [0.50-0.72], 0.69 |
| software backend | Pretrained 224x224 (3 repeats) | 0.67 [0.60-0.74], 0.66 | 0.64 [0.56-0.73], 0.76 | 0.76 [0.69-0.83], 0.56 |
| CPU, not an Akida model | SALAD at 126x126 (CPU) | 1.00 [1.00-1.00], 0.00 | 1.00 [0.99-1.00], 0.00 | 1.00 [1.00-1.00], 0.00 |

Several views per keyframe: all four traverses in training, parts of each held out (`stlucia_mv_eval.py`).

Split A: segments not in the map [2, 7, 12]. Columns: the query traverse.

| Measured on | Gate | Runs | 08:45 | 10:00 | 12:10 | 14:10 | all traverses pooled |
|---|---|---|---|---|---|---|---|
|  | frames: known / new | | 601 / 312 | 267 / 367 | 318 / 236 | 255 / 294 | 1441 / 1209 |
| software backend | Akida gate | 3 | 0.88 (0.80-0.92) [0.68-0.97], 0.34 | 0.98 (0.98-1.00) [0.95-1.00], 0.06 | 0.95 (0.93-0.97) [0.86-0.99], 0.13 | 0.86 (0.81-0.92) [0.67-0.99], 0.33 | 0.92 (0.89-0.94) [0.84-0.97], 0.23 |
| CPU, not an Akida model | SAD | 1 | 0.74 [0.57-0.88], 0.74 | 0.87 [0.76-0.95], 0.39 | 0.94 [0.87-0.98], 0.18 | 0.89 [0.76-0.97], 0.43 | 0.84 [0.78-0.89], 0.49 |
| CPU, not an Akida model | HOG | 1 | 0.72 [0.59-0.84], 0.42 | 0.97 [0.93-1.00], 0.09 | 0.99 [0.98-1.00], 0.03 | 0.95 [0.90-0.99], 0.15 | 0.85 [0.78-0.91], 0.23 |

Recall@1 within 2 keyframes on the known frames:

| Measured on | Gate | 08:45 | 10:00 | 12:10 | 14:10 |
|---|---|---|---|---|---|
| software backend | Akida gate | 0.80 | 0.96 | 0.94 | 0.78 |
| CPU, not an Akida model | SAD | 0.90 | 0.93 | 0.98 | 0.90 |
| CPU, not an Akida model | HOG | 0.81 | 0.96 | 0.88 | 0.73 |

Split B: segments not in the map [4, 9, 14]. Columns: the query traverse.

| Measured on | Gate | Runs | 08:45 | 10:00 | 12:10 | 14:10 | all traverses pooled |
|---|---|---|---|---|---|---|---|
|  | frames: known / new | | 379 / 240 | 340 / 226 | 489 / 209 | 263 / 217 | 1471 / 892 |
| software backend | Akida gate | 3 | 0.95 (0.92-0.97) [0.84-0.99], 0.18 | 0.97 (0.93-0.99) [0.86-1.00], 0.11 | 0.94 (0.92-0.96) [0.85-0.99], 0.18 | 0.74 (0.72-0.77) [0.56-0.90], 0.60 | 0.92 (0.89-0.94) [0.85-0.97], 0.24 |
| CPU, not an Akida model | SAD | 1 | 0.82 [0.66-0.95], 0.73 | 0.90 [0.82-0.97], 0.19 | 0.80 [0.67-0.91], 0.48 | 0.84 [0.69-0.94], 0.39 | 0.84 [0.78-0.89], 0.40 |
| CPU, not an Akida model | HOG | 1 | 0.89 [0.79-0.97], 0.34 | 0.95 [0.89-0.99], 0.15 | 0.91 [0.84-0.96], 0.20 | 0.78 [0.61-0.91], 0.54 | 0.89 [0.84-0.93], 0.30 |

Recall@1 within 2 keyframes on the known frames:

| Measured on | Gate | 08:45 | 10:00 | 12:10 | 14:10 |
|---|---|---|---|---|---|
| software backend | Akida gate | 0.85 | 0.98 | 0.94 | 0.81 |
| CPU, not an Akida model | SAD | 0.90 | 0.97 | 0.93 | 0.97 |
| CPU, not an Akida model | HOG | 0.91 | 0.94 | 0.89 | 0.83 |

Per traverse, Akida gate against SAD and HOG with the same training views: 16 comparisons (4 traverses, 2 splits, 2 baselines).
By mean AUROC the Akida gate is higher in 11 and lower in 5 (12:10 against HOG, split A; 14:10 against SAD, split A; 14:10 against HOG, split A; 14:10 against SAD, split B; 14:10 against HOG, split B).
Criterion for "above": the 95% block-bootstrap interval of the Akida gate (envelope over its seeds) lies entirely above the
baseline's interval. By that criterion it is above in 1 (10:00 against SAD, split A), below in 0, and in the other 15 the intervals overlap.

Board gate of St Lucia: several views per keyframe, split A, seed 0, query traverse 08:45 (7 pieces of the drive).

Software dry run of the gates that go on the board (`hil_run.py`, oracle threshold):

| Measured on | Quantity | `stlucia_mv_A` |
|---|---|---|
| software backend | Model | `runs/v3/stlucia_mv_A/seed0/gate.fbz` |
| software backend | Sequence, frames | stlucia_mv_A_100909_0845, 1041 |
| software backend | AUROC, new against known | 0.80 |
| software backend | Oracle threshold | 5.1862 |
| software backend | Wakes at that threshold | 740 |
| software backend | `predict()` per frame on the host CPU, median ms | 2.23 |

On the AKD1000 (`run_board_all.sh`, results in `runs/v2/board_<name>/`):

| Measured on | Quantity | `stlucia_mv_A` |
|---|---|---|
| board | Device version | not measured |
| board | `predict()` per frame seen from the host, median ms | not measured |
| board | Frames per second of the chip for a batch (`model.statistics`) | not measured |
| board | Idle floor before inference, mW | not measured |
| board | Energy per frame with the floor, mJ (board statistics) | not measured |
| board | Energy per frame without the floor, mJ (board statistics) | not measured |
| board | Energy per frame at the replay rate with the floor, mJ | not measured |
| board | Energy per frame at the replay rate without the floor, mJ | not measured |
| board | Board against software: correlation of the raw scores | not measured |
| board | Board against software: largest absolute score difference | not measured |
| board | Board against software: frames with another wake decision | not measured |
| GPU | Descriptor (SALAD on a GPU), mJ per frame | not measured |
| board and GPU | Energy per detected event, mJ | not measured |
| board and GPU | Utility criterion Eg < (1 - w) Ed holds | not measured |

## COLD-Freiburg

First protocol: training light cloudy and night, held-out light sunny (four runs). Stairs area and toilet not in the map.

| Measured on | Views per keyframe | Gate | Runs | sunny1 | sunny2 | sunny3 | sunny4 | all held-out runs |
|---|---|---|---|---|---|---|---|---|
|  | | frames: known / new / excluded | | 562 / 157 / 80 | 577 / 122 / 58 | 549 / 136 / 91 | 642 / 140 / 107 | 2330 / 555 / 336 |
| software backend | 1 (1 runs, 119 images) | Akida gate, 96x64, trained from scratch | 3 | 0.60 (0.53-0.70) [0.37-0.88], 0.81 | 0.78 (0.64-0.92) [0.42-0.99], 0.58 | 0.85 (0.72-0.93) [0.55-0.99], 0.35 | 0.72 (0.58-0.80) [0.39-0.91], 0.56 | 0.73 (0.67-0.82) [0.59-0.88], 0.60 |
| CPU, not an Akida model | 1 (1 runs, 119 images) | SAD on 64x32 grey | 1 | 0.61 [0.46-0.76], 0.64 | 0.77 [0.65-0.89], 0.40 | 0.77 [0.65-0.88], 0.33 | 0.72 [0.59-0.84], 0.40 | 0.72 [0.66-0.78], 0.45 |
| CPU, not an Akida model | 1 (1 runs, 119 images) | Low-resolution descriptor distance, HOG 64x32 | 1 | 0.93 [0.86-0.98], 0.16 | 0.97 [0.92-1.00], 0.11 | 0.95 [0.90-0.99], 0.11 | 0.95 [0.89-0.99], 0.14 | 0.95 [0.92-0.97], 0.15 |
| software backend | 2 (2 runs, 231 images) | Akida gate, 96x64, trained from scratch | 3 | 0.58 (0.54-0.64) [0.37-0.81], 0.74 | 0.78 (0.71-0.85) [0.54-0.98], 0.65 | 0.86 (0.84-0.89) [0.72-0.96], 0.37 | 0.73 (0.67-0.76) [0.54-0.90], 0.59 | 0.74 (0.69-0.78) [0.61-0.85], 0.59 |
| CPU, not an Akida model | 2 (2 runs, 231 images) | SAD on 64x32 grey | 1 | 0.58 [0.43-0.74], 0.67 | 0.77 [0.64-0.88], 0.36 | 0.80 [0.69-0.91], 0.28 | 0.72 [0.60-0.82], 0.37 | 0.72 [0.65-0.78], 0.45 |
| CPU, not an Akida model | 2 (2 runs, 231 images) | Low-resolution descriptor distance, HOG 64x32 | 1 | 0.90 [0.82-0.96], 0.24 | 0.97 [0.92-1.00], 0.09 | 0.95 [0.88-0.99], 0.09 | 0.92 [0.85-0.98], 0.19 | 0.93 [0.90-0.96], 0.17 |
| software backend | all (6 runs, 657 images) | Akida gate, 96x64, trained from scratch | 3 | 0.60 (0.42-0.71) [0.22-0.85], 0.72 | 0.78 (0.56-0.91) [0.33-0.99], 0.51 | 0.86 (0.76-0.92) [0.65-0.97], 0.34 | 0.84 (0.72-0.93) [0.58-0.98], 0.35 | 0.77 (0.61-0.86) [0.52-0.91], 0.50 |
| CPU, not an Akida model | all (6 runs, 657 images) | SAD on 64x32 grey | 1 | 0.70 [0.56-0.81], 0.53 | 0.84 [0.72-0.93], 0.25 | 0.88 [0.78-0.95], 0.16 | 0.83 [0.75-0.91], 0.24 | 0.81 [0.76-0.86], 0.29 |
| CPU, not an Akida model | all (6 runs, 657 images) | Low-resolution descriptor distance, HOG 64x32 | 1 | 0.84 [0.70-0.93], 0.38 | 0.95 [0.90-0.99], 0.11 | 0.97 [0.94-1.00], 0.09 | 0.91 [0.85-0.97], 0.20 | 0.92 [0.89-0.95], 0.20 |

Second protocol: every light in training, held-out runs cloudy3, night3, sunny4, two splits of the rooms, extended path.

Split A: left out of the map: ST-A, TL-A (119 keyframes); held-out runs of the standard path:

| Measured on | Setting | Gate | Runs | cloudy3 | night3 | sunny4 | held-out runs pooled |
|---|---|---|---|---|---|---|---|
|  | | frames: known / new | | 607 / 135 | 583 / 138 | 642 / 140 | 1832 / 413 |
| software backend | 1 | Akida gate | 3 | 0.54 (0.44-0.67) [0.23-0.82], 0.82 | 0.55 (0.44-0.72) [0.23-0.92], 0.83 | 0.72 (0.58-0.80) [0.39-0.91], 0.56 | 0.60 (0.48-0.73) [0.36-0.83], 0.76 |
| CPU, not an Akida model | 1 | SAD | 1 | 0.69 [0.54-0.81], 0.54 | 0.69 [0.54-0.83], 0.57 | 0.72 [0.59-0.84], 0.40 | 0.70 [0.63-0.77], 0.50 |
| CPU, not an Akida model | 1 | HOG | 1 | 0.97 [0.91-1.00], 0.13 | 0.94 [0.87-0.98], 0.15 | 0.95 [0.89-0.99], 0.14 | 0.95 [0.92-0.98], 0.15 |
| software backend | all | Akida gate | 3 | 1.00 (0.99-1.00) [0.99-1.00], 0.01 | 0.98 (0.98-0.98) [0.95-1.00], 0.05 | 0.94 (0.92-0.96) [0.85-0.99], 0.15 | 0.97 (0.96-0.98) [0.94-0.99], 0.07 |
| CPU, not an Akida model | all | SAD | 1 | 0.88 [0.81-0.94], 0.21 | 0.87 [0.76-0.95], 0.29 | 0.84 [0.74-0.91], 0.21 | 0.86 [0.82-0.91], 0.24 |
| CPU, not an Akida model | all | HOG | 1 | 0.97 [0.94-0.99], 0.07 | 0.97 [0.94-0.99], 0.06 | 0.94 [0.89-0.98], 0.14 | 0.96 [0.93-0.98], 0.09 |
| software backend | all_notmap | Akida gate, margin against 'not in the map' | 3 | 1.00 (1.00-1.00) [0.99-1.00], 0.00 | 1.00 (1.00-1.00) [0.99-1.00], 0.01 | 1.00 (0.99-1.00) [0.98-1.00], 0.01 | 1.00 (0.99-1.00) [0.99-1.00], 0.01 |
| software backend | all_notmap | Akida gate, keyframe outputs only | 3 | 1.00 (1.00-1.00) [0.99-1.00], 0.00 | 0.99 (0.98-1.00) [0.96-1.00], 0.03 | 0.98 (0.97-0.99) [0.94-1.00], 0.05 | 0.99 (0.98-0.99) [0.96-1.00], 0.02 |
| CPU, not an Akida model | all_notmap | SAD, margin against 'not in the map' | 1 | 0.99 [0.96-1.00], 0.02 | 0.99 [0.98-1.00], 0.02 | 0.99 [0.97-1.00], 0.04 | 0.99 [0.98-1.00], 0.03 |
| CPU, not an Akida model | all_notmap | HOG, margin against 'not in the map' | 1 | 0.97 [0.94-0.99], 0.07 | 0.96 [0.91-0.99], 0.10 | 0.97 [0.93-1.00], 0.08 | 0.97 [0.95-0.98], 0.09 |

Split A: left out of the map: ST-A, TL-A (119 keyframes); extended path:

| Measured on | Setting | Gate | extended cloudy1 | extended sunny1 | extended runs pooled | Fires: on route / off route / new left out / new other rooms | AUROC, new against off route only |
|---|---|---|---|---|---|---|---|
|  | | frames: known on route / off route / new | 667 / 57 / 306 | 541 / 98 / 478 | | | |
| software backend | 1 | Akida gate | 0.72 (0.67-0.74) [0.55-0.84], 0.65 | 0.57 (0.48-0.63) [0.36-0.75], 0.85 | 0.63 (0.57-0.68) [0.49-0.76], 0.77 | 0.75 / 0.92 / 0.98 / 0.85 | 0.36 (0.33-0.38) [0.22-0.50] |
| CPU, not an Akida model | 1 | SAD | 0.72 [0.60-0.83], 0.74 | 0.69 [0.58-0.79], 0.79 | 0.70 [0.62-0.78], 0.79 | 0.77 / 0.97 / 1.00 / 0.85 | 0.53 [0.41-0.64] |
| CPU, not an Akida model | 1 | HOG | 0.92 [0.87-0.96], 0.21 | 0.87 [0.80-0.92], 0.35 | 0.89 [0.85-0.93], 0.27 | 0.22 / 0.65 / 0.97 / 0.86 | 0.74 [0.61-0.85] |
| software backend | all | Akida gate | 0.90 (0.88-0.92) [0.78-0.97], 0.28 | 0.83 (0.81-0.88) [0.70-0.94], 0.51 | 0.87 (0.85-0.90) [0.78-0.94], 0.44 | 0.39 / 0.80 / 1.00 / 0.85 | 0.61 (0.52-0.70) [0.38-0.80] |
| CPU, not an Akida model | all | SAD | 0.87 [0.78-0.95], 0.38 | 0.81 [0.70-0.89], 0.55 | 0.84 [0.76-0.89], 0.52 | 0.47 / 0.93 / 1.00 / 0.85 | 0.54 [0.42-0.66] |
| CPU, not an Akida model | all | HOG | 0.95 [0.91-0.98], 0.13 | 0.90 [0.83-0.94], 0.24 | 0.92 [0.88-0.95], 0.18 | 0.10 / 0.74 / 0.96 / 0.87 | 0.68 [0.56-0.81] |
| software backend | all_notmap | Akida gate, margin against 'not in the map' | 0.97 (0.95-0.98) [0.90-0.99], 0.10 | 0.93 (0.91-0.94) [0.84-0.98], 0.21 | 0.95 (0.93-0.96) [0.89-0.98], 0.15 | 0.10 / 0.55 / 1.00 / 0.85 | 0.81 (0.77-0.86) [0.65-0.94] |
| software backend | all_notmap | Akida gate, keyframe outputs only | 0.95 (0.95-0.95) [0.90-0.99], 0.12 | 0.90 (0.89-0.92) [0.80-0.97], 0.24 | 0.92 (0.92-0.94) [0.87-0.96], 0.18 | 0.11 / 0.78 / 1.00 / 0.85 | 0.68 (0.61-0.77) [0.48-0.86] |
| CPU, not an Akida model | all_notmap | SAD, margin against 'not in the map' | 0.93 [0.88-0.97], 0.17 | 0.91 [0.85-0.96], 0.21 | 0.92 [0.88-0.95], 0.19 | 0.11 / 0.80 / 1.00 / 0.85 | 0.64 [0.50-0.76] |
| CPU, not an Akida model | all_notmap | HOG, margin against 'not in the map' | 0.93 [0.89-0.97], 0.17 | 0.88 [0.80-0.94], 0.28 | 0.90 [0.86-0.94], 0.22 | 0.15 / 0.77 / 0.97 / 0.86 | 0.67 [0.56-0.78] |

Split A: left out of the map: ST-A, TL-A (119 keyframes); Recall@1 within 2 keyframes on the known frames:

| Measured on | Setting | Gate | cloudy3 | night3 | sunny4 | extended cloudy1 | extended sunny1 |
|---|---|---|---|---|---|---|---|
| software backend | 1 | Akida gate | 0.44 | 0.36 | 0.47 | 0.82 | 0.83 |
| CPU, not an Akida model | 1 | SAD | 0.54 | 0.49 | 0.61 | 0.56 | 0.60 |
| CPU, not an Akida model | 1 | HOG | 0.62 | 0.55 | 0.60 | 0.68 | 0.69 |
| software backend | all | Akida gate | 0.96 | 0.94 | 0.82 | 0.97 | 0.93 |
| CPU, not an Akida model | all | SAD | 0.82 | 0.84 | 0.84 | 0.90 | 0.85 |
| CPU, not an Akida model | all | HOG | 0.91 | 0.86 | 0.78 | 0.90 | 0.88 |
| software backend | all_notmap | Akida gate | 0.95 | 0.95 | 0.80 | 0.96 | 0.95 |
| CPU, not an Akida model | all_notmap | SAD | 0.82 | 0.84 | 0.84 | 0.90 | 0.85 |
| CPU, not an Akida model | all_notmap | HOG | 0.91 | 0.86 | 0.78 | 0.90 | 0.88 |

Split A: left out of the map: ST-A, TL-A (119 keyframes); setting all_notmap, rule with no threshold: detected / false wakes:

| Measured on | Gate | cloudy3 | night3 | sunny4 | held-out runs pooled | extended cloudy1 | extended sunny1 | extended runs pooled |
|---|---|---|---|---|---|---|---|---|
| software backend | Akida gate, margin against 'not in the map' | 0.99 / 0.02 | 0.90 / 0.01 | 1.00 / 0.07 | 0.96 / 0.03 | 0.68 / 0.02 | 0.75 / 0.09 | 0.72 / 0.05 |
| CPU, not an Akida model | SAD, margin against 'not in the map' | 0.97 / 0.05 | 0.91 / 0.02 | 0.95 / 0.07 | 0.94 / 0.05 | 0.60 / 0.08 | 0.65 / 0.10 | 0.63 / 0.09 |
| CPU, not an Akida model | HOG, margin against 'not in the map' | 0.81 / 0.05 | 0.61 / 0.04 | 0.84 / 0.05 | 0.75 / 0.05 | 0.55 / 0.04 | 0.54 / 0.09 | 0.54 / 0.06 |

Split B: left out of the map: PA-A, 2PO1-A (117 keyframes); held-out runs of the standard path:

| Measured on | Setting | Gate | Runs | cloudy3 | night3 | sunny4 | held-out runs pooled |
|---|---|---|---|---|---|---|---|
|  | | frames: known / new | | 609 / 146 | 599 / 155 | 592 / 183 | 1800 / 484 |
| software backend | 1 | Akida gate | 3 | 0.67 (0.63-0.70) [0.46-0.82], 0.61 | 0.59 (0.54-0.62) [0.33-0.78], 0.74 | 0.64 (0.55-0.72) [0.41-0.83], 0.66 | 0.62 (0.56-0.66) [0.47-0.74], 0.68 |
| CPU, not an Akida model | 1 | SAD | 1 | 0.93 [0.88-0.98], 0.18 | 0.86 [0.78-0.92], 0.31 | 0.91 [0.83-0.96], 0.23 | 0.90 [0.86-0.93], 0.24 |
| CPU, not an Akida model | 1 | HOG | 1 | 0.94 [0.88-0.98], 0.14 | 0.81 [0.68-0.90], 0.32 | 0.90 [0.83-0.95], 0.21 | 0.88 [0.83-0.92], 0.22 |
| software backend | all | Akida gate | 3 | 0.92 (0.90-0.94) [0.80-0.99], 0.24 | 0.85 (0.79-0.92) [0.53-0.97], 0.52 | 0.77 (0.70-0.82) [0.56-0.91], 0.45 | 0.85 (0.84-0.85) [0.77-0.92], 0.35 |
| CPU, not an Akida model | all | SAD | 1 | 0.99 [0.98-1.00], 0.03 | 0.98 [0.95-0.99], 0.07 | 0.96 [0.91-0.99], 0.09 | 0.98 [0.96-0.99], 0.07 |
| CPU, not an Akida model | all | HOG | 1 | 0.99 [0.97-1.00], 0.03 | 0.98 [0.96-1.00], 0.05 | 0.97 [0.94-0.99], 0.07 | 0.98 [0.96-0.99], 0.07 |
| software backend | all_notmap | Akida gate, margin against 'not in the map' | 3 | 0.97 (0.95-0.97) [0.88-1.00], 0.15 | 0.96 (0.92-0.99) [0.82-1.00], 0.17 | 0.87 (0.84-0.89) [0.72-0.96], 0.34 | 0.93 (0.92-0.95) [0.87-0.97], 0.20 |
| software backend | all_notmap | Akida gate, keyframe outputs only | 3 | 0.98 (0.95-1.00) [0.89-1.00], 0.06 | 0.95 (0.88-0.99) [0.78-1.00], 0.18 | 0.90 (0.87-0.93) [0.78-0.98], 0.22 | 0.94 (0.93-0.97) [0.88-0.98], 0.17 |
| CPU, not an Akida model | all_notmap | SAD, margin against 'not in the map' | 1 | 0.96 [0.92-0.99], 0.08 | 0.97 [0.94-1.00], 0.05 | 0.93 [0.87-0.97], 0.15 | 0.95 [0.93-0.97], 0.09 |
| CPU, not an Akida model | all_notmap | HOG, margin against 'not in the map' | 1 | 0.96 [0.92-0.99], 0.09 | 0.99 [0.97-1.00], 0.04 | 0.93 [0.88-0.97], 0.16 | 0.96 [0.94-0.98], 0.10 |

Split B: left out of the map: PA-A, 2PO1-A (117 keyframes); extended path:

| Measured on | Setting | Gate | extended cloudy1 | extended sunny1 | extended runs pooled | Fires: on route / off route / new left out / new other rooms | AUROC, new against off route only |
|---|---|---|---|---|---|---|---|
|  | | frames: known on route / off route / new | 627 / 57 / 299 | 571 / 105 / 429 | | | |
| software backend | 1 | Akida gate | 0.69 (0.61-0.75) [0.49-0.86], 0.73 | 0.63 (0.57-0.66) [0.47-0.75], 0.78 | 0.66 (0.59-0.70) [0.51-0.77], 0.76 | 0.74 / 0.91 / 0.91 / 0.90 | 0.38 (0.31-0.42) [0.22-0.57] |
| CPU, not an Akida model | 1 | SAD | 0.90 [0.83-0.96], 0.27 | 0.84 [0.78-0.91], 0.40 | 0.87 [0.81-0.91], 0.33 | 0.26 / 0.78 / 0.98 / 0.87 | 0.70 [0.60-0.79] |
| CPU, not an Akida model | 1 | HOG | 0.94 [0.90-0.97], 0.18 | 0.84 [0.78-0.90], 0.35 | 0.89 [0.85-0.93], 0.26 | 0.21 / 0.62 / 0.91 / 0.89 | 0.76 [0.65-0.84] |
| software backend | all | Akida gate | 0.92 (0.89-0.93) [0.83-0.97], 0.18 | 0.86 (0.83-0.89) [0.77-0.94], 0.33 | 0.89 (0.86-0.91) [0.82-0.94], 0.25 | 0.19 / 0.71 / 0.92 / 0.89 | 0.65 (0.58-0.74) [0.47-0.83] |
| CPU, not an Akida model | all | SAD | 0.96 [0.91-0.99], 0.11 | 0.90 [0.84-0.95], 0.25 | 0.92 [0.89-0.96], 0.18 | 0.11 / 0.75 / 0.96 / 0.88 | 0.69 [0.58-0.80] |
| CPU, not an Akida model | all | HOG | 0.97 [0.94-0.99], 0.10 | 0.94 [0.90-0.97], 0.14 | 0.95 [0.93-0.97], 0.13 | 0.06 / 0.59 / 0.88 / 0.91 | 0.77 [0.68-0.86] |
| software backend | all_notmap | Akida gate, margin against 'not in the map' | 0.98 (0.97-0.98) [0.95-1.00], 0.07 | 0.94 (0.90-0.97) [0.84-0.99], 0.19 | 0.96 (0.94-0.98) [0.90-0.99], 0.13 | 0.07 / 0.52 / 0.91 / 0.90 | 0.85 (0.77-0.89) [0.67-0.95] |
| software backend | all_notmap | Akida gate, keyframe outputs only | 0.97 (0.97-0.98) [0.93-1.00], 0.07 | 0.93 (0.92-0.97) [0.86-0.99], 0.19 | 0.95 (0.94-0.97) [0.91-0.99], 0.14 | 0.07 / 0.62 / 0.91 / 0.90 | 0.78 (0.68-0.86) [0.58-0.92] |
| CPU, not an Akida model | all_notmap | SAD, margin against 'not in the map' | 0.95 [0.91-0.98], 0.11 | 0.92 [0.88-0.96], 0.21 | 0.94 [0.91-0.96], 0.16 | 0.09 / 0.67 / 0.95 / 0.88 | 0.72 [0.64-0.80] |
| CPU, not an Akida model | all_notmap | HOG, margin against 'not in the map' | 0.94 [0.90-0.98], 0.14 | 0.92 [0.88-0.96], 0.16 | 0.93 [0.90-0.96], 0.13 | 0.07 / 0.59 / 0.91 / 0.89 | 0.74 [0.64-0.82] |

Split B: left out of the map: PA-A, 2PO1-A (117 keyframes); Recall@1 within 2 keyframes on the known frames:

| Measured on | Setting | Gate | cloudy3 | night3 | sunny4 | extended cloudy1 | extended sunny1 |
|---|---|---|---|---|---|---|---|
| software backend | 1 | Akida gate | 0.48 | 0.38 | 0.51 | 0.83 | 0.82 |
| CPU, not an Akida model | 1 | SAD | 0.54 | 0.43 | 0.56 | 0.57 | 0.56 |
| CPU, not an Akida model | 1 | HOG | 0.62 | 0.46 | 0.59 | 0.67 | 0.64 |
| software backend | all | Akida gate | 0.96 | 0.92 | 0.81 | 0.96 | 0.93 |
| CPU, not an Akida model | all | SAD | 0.83 | 0.82 | 0.82 | 0.88 | 0.82 |
| CPU, not an Akida model | all | HOG | 0.87 | 0.86 | 0.79 | 0.93 | 0.86 |
| software backend | all_notmap | Akida gate | 0.94 | 0.92 | 0.81 | 0.95 | 0.91 |
| CPU, not an Akida model | all_notmap | SAD | 0.83 | 0.82 | 0.82 | 0.88 | 0.82 |
| CPU, not an Akida model | all_notmap | HOG | 0.87 | 0.86 | 0.79 | 0.93 | 0.86 |

Split B: left out of the map: PA-A, 2PO1-A (117 keyframes); setting all_notmap, rule with no threshold: detected / false wakes:

| Measured on | Gate | cloudy3 | night3 | sunny4 | held-out runs pooled | extended cloudy1 | extended sunny1 | extended runs pooled |
|---|---|---|---|---|---|---|---|---|
| software backend | Akida gate, margin against 'not in the map' | 0.75 / 0.03 | 0.66 / 0.01 | 0.61 / 0.12 | 0.67 / 0.05 | 0.83 / 0.03 | 0.84 / 0.12 | 0.83 / 0.08 |
| CPU, not an Akida model | SAD, margin against 'not in the map' | 0.60 / 0.04 | 0.52 / 0.02 | 0.53 / 0.06 | 0.55 / 0.04 | 0.51 / 0.04 | 0.66 / 0.08 | 0.60 / 0.06 |
| CPU, not an Akida model | HOG, margin against 'not in the map' | 0.83 / 0.07 | 0.67 / 0.02 | 0.57 / 0.06 | 0.68 / 0.05 | 0.53 / 0.04 | 0.59 / 0.08 | 0.57 / 0.06 |

Software dry run of the gates that go on the board (`hil_run.py`, oracle threshold):

| Measured on | Quantity | `cold2_A` | `cold2_B` |
|---|---|---|---|
| software backend | Model | `runs/v2/cold2_A_all/seed0/gate.fbz` | `runs/v2/cold2_B_all/seed0/gate.fbz` |
| software backend | Sequence, frames | cold2_A_all_seq1_cloudy3, 836 | cold2_B_all_seq1_cloudy3, 836 |
| software backend | AUROC, new against known | 0.99 | 0.90 |
| software backend | Oracle threshold | 2.5485 | 5.9963 |
| software backend | Wakes at that threshold | 165 | 410 |
| software backend | `predict()` per frame on the host CPU, median ms | 2.09 | 2.16 |

On the AKD1000 (`run_board_all.sh`, results in `runs/v2/board_<name>/`):

| Measured on | Quantity | `cold2_A` | `cold2_B` |
|---|---|---|---|
| board | Device version | not measured | not measured |
| board | `predict()` per frame seen from the host, median ms | not measured | not measured |
| board | Frames per second of the chip for a batch (`model.statistics`) | not measured | not measured |
| board | Idle floor before inference, mW | not measured | not measured |
| board | Energy per frame with the floor, mJ (board statistics) | not measured | not measured |
| board | Energy per frame without the floor, mJ (board statistics) | not measured | not measured |
| board | Energy per frame at the replay rate with the floor, mJ | not measured | not measured |
| board | Energy per frame at the replay rate without the floor, mJ | not measured | not measured |
| board | Board against software: correlation of the raw scores | not measured | not measured |
| board | Board against software: largest absolute score difference | not measured | not measured |
| board | Board against software: frames with another wake decision | not measured | not measured |
| GPU | Descriptor (SALAD on a GPU), mJ per frame | not measured | not measured |
| board and GPU | Energy per detected event, mJ | not measured | not measured |
| board and GPU | Utility criterion Eg < (1 - w) Ed holds | not measured | not measured |

## KITTI odometry

Keyframes from the first half of each drive, query the second half. No new work since the stored results.

Sequence 00 (known 614, new 1561)

| Measured on | Gate | Seeds | AUROC | 95% interval | False wakes at 90% detected (oracle) | Calibrated: detected / false wakes | CPU ms |
|---|---|---|---|---|---|---|---|
| CPU, not an Akida model | HOG 64x32 | 1 | 0.91 | 0.84-0.96 | 0.14 | 0.93 / 0.12 | 0.83 |
| CPU, not an Akida model | VPRTempo-style | 3 | 0.91 (0.89-0.92) | 0.84-0.96 | 0.20 (0.20-0.22) | 0.90 / 0.18 | 0.97 |
| CPU, not an Akida model | SAD 64x32 | 1 | 0.89 | 0.83-0.95 | 0.18 | 0.90 / 0.16 | 2.38 |
| software backend | Akida | 3 | 0.88 (0.86-0.90) | 0.80-0.94 | 0.37 (0.30-0.49) | 0.95 / 0.56 | 2.65 |
| software backend | Pretrained 224x224 | 1 | 0.78 | 0.70-0.85 | 0.54 | 0.98 / 0.59 | 22.97 |

Sequence 05 (known 259, new 1024)

| Measured on | Gate | Seeds | AUROC | 95% interval | False wakes at 90% detected (oracle) | Calibrated: detected / false wakes | CPU ms |
|---|---|---|---|---|---|---|---|
| software backend | Akida | 3 | 0.90 (0.89-0.92) | 0.79-0.98 | 0.17 (0.14-0.20) | 0.83 / 0.18 | 2.39 |
| CPU, not an Akida model | HOG 64x32 | 1 | 0.86 | 0.73-0.96 | 0.25 | 0.93 / 0.23 | 0.83 |
| CPU, not an Akida model | SAD 64x32 | 1 | 0.83 | 0.71-0.93 | 0.37 | 0.82 / 0.26 | 1.80 |
| software backend | Pretrained 224x224 | 1 | 0.71 | 0.57-0.84 | 0.65 | 0.87 / 0.40 | 22.80 |
| CPU, not an Akida model | VPRTempo-style | 3 | 0.68 (0.66-0.70) | 0.52-0.84 | 0.54 (0.53-0.56) | 0.84 / 0.45 | 0.81 |

Sequence 06 (known 270, new 184)

| Measured on | Gate | Seeds | AUROC | 95% interval | False wakes at 90% detected (oracle) | Calibrated: detected / false wakes | CPU ms |
|---|---|---|---|---|---|---|---|
| CPU, not an Akida model | SALAD at 126x126 | 1 | 1.00 | 1.00-1.00 | 0.00 | 0.76 / 0.00 | not timed |
| CPU, not an Akida model | HOG 64x32 | 1 | 0.98 | 0.96-1.00 | 0.05 | 0.16 / 0.00 | 0.86 |
| CPU, not an Akida model | SAD 64x32 | 1 | 0.98 | 0.92-1.00 | 0.04 | 0.43 / 0.03 | 1.72 |
| software backend | Akida | 3 | 0.93 (0.91-0.94) | 0.84-0.98 | 0.20 (0.14-0.27) | 0.79 / 0.17 | 2.37 |
| CPU, not an Akida model | VPRTempo-style | 3 | 0.92 (0.91-0.93) | 0.79-0.99 | 0.17 (0.15-0.20) | 0.95 / 0.19 | 0.77 |
| software backend | Pretrained 160x160 | 1 | 0.78 | 0.61-0.90 | 0.46 | 0.79 / 0.31 | 16.29 |
| software backend | Pretrained 224x224 | 1 | 0.78 | 0.63-0.91 | 0.48 | 0.49 / 0.25 | 20.11 |

| Measured on | Quantity | KITTI 00, 05, 06 |
|---|---|---|
| board | Any quantity (hardware-in-the-loop dry runs were made on the software backend only) | not measured |

## Time per frame against the number of stored keyframes (not a dataset)

Time per frame against the number of stored keyframes. CPU: Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores. Random images, 100 frames timed one at a time.
SAD and HOG: resize, descriptor and match against all keyframes. Akida gate: one forward pass on the SOFTWARE backend
(a CPU simulation, not the chip), output layer of N neurons, untrained weights. Not a measurement of the board.
The software backend's time can depend on how many neurons are active; trained gates took 2.1 to 2.8 ms per frame in the dry runs.

| Measured on | Stored keyframes | SAD, ms per frame (median / p95) | HOG, ms per frame (median / p95) | Akida gate on the software backend, ms per frame (median / p95) | Gate parameters | Gate on the AKD1000 device model (MapMode.Minimal) |
|---|---|---|---|---|---|---|
| CPU (SAD, HOG); software backend (Akida gate) | 100 | 0.56 / 0.64 | 0.43 / 0.49 | 1.77 / 1.81 | 26052 | 4 of 78 processors |
| CPU (SAD, HOG); software backend (Akida gate) | 1000 | 3.84 / 4.40 | 0.79 / 0.86 | 1.81 / 2.04 | 142152 | 4 of 78 processors |
| CPU (SAD, HOG); software backend (Akida gate) | 10000 | 53.85 / 71.24 | 4.15 / 4.41 | 1.85 / 2.88 | 1303152 | 4 of 78 processors |

| Measured on | Quantity | Any number of keyframes |
|---|---|---|
| board | Time per frame of the gate on the chip | not measured |
