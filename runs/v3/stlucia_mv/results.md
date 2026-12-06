St Lucia, 10 September 2009, traverses 08:45, 10:00, 12:10, 14:10. Software backend, mapped framing: the gate fires on a LOW score.
Every traverse is in training. Query of a traverse: its held-out frames (known place, this drive never seen) and its frames in the
segments that are in no training image (new). SAD and HOG use the same training images as the network (best match over all views).
Cell: AUROC of new against known on the 5-frame mean, mean over seeds (min-max) [95% block-bootstrap interval, envelope over seeds],
then the false-wake rate at 90% of the new frames detected with the ORACLE threshold (set on the scored frames).

## Split A: segments not in the map [2, 7, 12]

| Gate | Runs | 08:45 | 10:00 | 12:10 | 14:10 | all traverses pooled |
|---|---|---|---|---|---|---|
| frames: known / new | | 601 / 312 | 267 / 367 | 318 / 236 | 255 / 294 | 1441 / 1209 |
| Akida gate | 3 | 0.88 (0.80-0.92) [0.68-0.97], 0.34 | 0.98 (0.98-1.00) [0.95-1.00], 0.06 | 0.95 (0.93-0.97) [0.86-0.99], 0.13 | 0.86 (0.81-0.92) [0.67-0.99], 0.33 | 0.92 (0.89-0.94) [0.84-0.97], 0.23 |
| SAD | 1 | 0.74 [0.57-0.88], 0.74 | 0.87 [0.76-0.95], 0.39 | 0.94 [0.87-0.98], 0.18 | 0.89 [0.76-0.97], 0.43 | 0.84 [0.78-0.89], 0.49 |
| HOG | 1 | 0.72 [0.59-0.84], 0.42 | 0.97 [0.93-1.00], 0.09 | 0.99 [0.98-1.00], 0.03 | 0.95 [0.90-0.99], 0.15 | 0.85 [0.78-0.91], 0.23 |

Recall@1 within 2 keyframes on the known frames (mean over seeds):

| Gate | 08:45 | 10:00 | 12:10 | 14:10 |
|---|---|---|---|---|
| Akida gate | 0.80 | 0.96 | 0.94 | 0.78 |
| SAD | 0.90 | 0.93 | 0.98 | 0.90 |
| HOG | 0.81 | 0.96 | 0.88 | 0.73 |

Akida gate against SAD and HOG with the same images, separate intervals (above / BELOW / no): 08:45: SAD no, HOG no; 10:00: SAD above, HOG no; 12:10: SAD no, HOG no; 14:10: SAD no, HOG no; all traverses pooled: SAD no, HOG no

## Split B: segments not in the map [4, 9, 14]

| Gate | Runs | 08:45 | 10:00 | 12:10 | 14:10 | all traverses pooled |
|---|---|---|---|---|---|---|
| frames: known / new | | 379 / 240 | 340 / 226 | 489 / 209 | 263 / 217 | 1471 / 892 |
| Akida gate | 3 | 0.95 (0.92-0.97) [0.84-0.99], 0.18 | 0.97 (0.93-0.99) [0.86-1.00], 0.11 | 0.94 (0.92-0.96) [0.85-0.99], 0.18 | 0.74 (0.72-0.77) [0.56-0.90], 0.60 | 0.92 (0.89-0.94) [0.85-0.97], 0.24 |
| SAD | 1 | 0.82 [0.66-0.95], 0.73 | 0.90 [0.82-0.97], 0.19 | 0.80 [0.67-0.91], 0.48 | 0.84 [0.69-0.94], 0.39 | 0.84 [0.78-0.89], 0.40 |
| HOG | 1 | 0.89 [0.79-0.97], 0.34 | 0.95 [0.89-0.99], 0.15 | 0.91 [0.84-0.96], 0.20 | 0.78 [0.61-0.91], 0.54 | 0.89 [0.84-0.93], 0.30 |

Recall@1 within 2 keyframes on the known frames (mean over seeds):

| Gate | 08:45 | 10:00 | 12:10 | 14:10 |
|---|---|---|---|---|
| Akida gate | 0.85 | 0.98 | 0.94 | 0.81 |
| SAD | 0.90 | 0.97 | 0.93 | 0.97 |
| HOG | 0.91 | 0.94 | 0.89 | 0.83 |

Akida gate against SAD and HOG with the same images, separate intervals (above / BELOW / no): 08:45: SAD no, HOG no; 10:00: SAD no, HOG no; 12:10: SAD no, HOG no; 14:10: SAD no, HOG no; all traverses pooled: SAD no, HOG no

## The trained models

Fit on the AKD1000 device model (MapMode.Minimal); agreement of the Akida model with the 4-bit Keras model on the query frames of the 08:45 traverse;
accuracy of the Akida model on its own training images as seen at inference (keyframe within 2).

| Split | Seed | Keyframes | Images | Steps float + QAT | Processors of 78 | Akida vs Keras: correlation / top-1 | All training images within 2 | Loss float first -> last | Loss QAT first -> last | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 0 | 437 | 1311 | 9000 + 4500 | 4 | 0.9980 / 0.838 | 1.00 | 3.38 -> 1.67 | 1.87 -> 1.73 | 18 |
| A | 1 | 437 | 1311 | 9000 + 4500 | 4 | 0.9981 / 0.855 | 1.00 | 3.31 -> 1.67 | 1.86 -> 1.73 | 18 |
| A | 2 | 437 | 1311 | 9000 + 4500 | 4 | 0.9982 / 0.866 | 1.00 | 3.23 -> 1.64 | 1.79 -> 1.70 | 19 |
| B | 0 | 436 | 1308 | 9000 + 4500 | 4 | 0.9979 / 0.860 | 1.00 | 3.28 -> 1.66 | 1.83 -> 1.71 | 16 |
| B | 1 | 436 | 1308 | 9000 + 4500 | 4 | 0.9981 / 0.865 | 1.00 | 3.29 -> 1.66 | 1.85 -> 1.73 | 16 |
| B | 2 | 436 | 1308 | 9000 + 4500 | 4 | 0.9976 / 0.864 | 1.00 | 3.30 -> 1.65 | 1.84 -> 1.74 | 16 |

Not run here: the pretrained gate, the VPRTempo-style gate, SALAD, a class 'not in the map', the calibrated threshold, energy, the board.
