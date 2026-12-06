COLD-Freiburg, part A, standard path. Keyframes: 119 poses of seq1_cloudy1 in the mapped rooms (not mapped: ST-A, TL-A). Software backend, mapped framing.
Held-out runs (sunny, never used for training or tuning): seq1_sunny1, seq1_sunny2, seq1_sunny3, seq1_sunny4. The gate fires on a LOW score.
Cell: AUROC of new against known on the 5-frame mean, mean over seeds (min-max) [95% block-bootstrap interval, envelope over
seeds], then the false-wake rate at 90% detected with the ORACLE threshold. The last column pools the held-out runs.

| Views per keyframe | Gate | Runs | sunny1 | sunny2 | sunny3 | sunny4 | all held-out runs |
|---|---|---|---|---|---|---|---|
| | frames: known / new / excluded | | 562 / 157 / 80 | 577 / 122 / 58 | 549 / 136 / 91 | 642 / 140 / 107 | 2330 / 555 / 336 |
| 1 (1 runs, 119 images) | Akida gate, 96x64, trained from scratch | 3 | 0.60 (0.53-0.70) [0.37-0.88], 0.81 | 0.78 (0.64-0.92) [0.42-0.99], 0.58 | 0.85 (0.72-0.93) [0.55-0.99], 0.35 | 0.72 (0.58-0.80) [0.39-0.91], 0.56 | 0.73 (0.67-0.82) [0.59-0.88], 0.60 |
| 1 (1 runs, 119 images) | SAD on 64x32 grey | 1 | 0.61 [0.46-0.76], 0.64 | 0.77 [0.65-0.89], 0.40 | 0.77 [0.65-0.88], 0.33 | 0.72 [0.59-0.84], 0.40 | 0.72 [0.66-0.78], 0.45 |
| 1 (1 runs, 119 images) | Low-resolution descriptor distance, HOG 64x32 | 1 | 0.93 [0.86-0.98], 0.16 | 0.97 [0.92-1.00], 0.11 | 0.95 [0.90-0.99], 0.11 | 0.95 [0.89-0.99], 0.14 | 0.95 [0.92-0.97], 0.15 |
| 2 (2 runs, 231 images) | Akida gate, 96x64, trained from scratch | 3 | 0.58 (0.54-0.64) [0.37-0.81], 0.74 | 0.78 (0.71-0.85) [0.54-0.98], 0.65 | 0.86 (0.84-0.89) [0.72-0.96], 0.37 | 0.73 (0.67-0.76) [0.54-0.90], 0.59 | 0.74 (0.69-0.78) [0.61-0.85], 0.59 |
| 2 (2 runs, 231 images) | SAD on 64x32 grey | 1 | 0.58 [0.43-0.74], 0.67 | 0.77 [0.64-0.88], 0.36 | 0.80 [0.69-0.91], 0.28 | 0.72 [0.60-0.82], 0.37 | 0.72 [0.65-0.78], 0.45 |
| 2 (2 runs, 231 images) | Low-resolution descriptor distance, HOG 64x32 | 1 | 0.90 [0.82-0.96], 0.24 | 0.97 [0.92-1.00], 0.09 | 0.95 [0.88-0.99], 0.09 | 0.92 [0.85-0.98], 0.19 | 0.93 [0.90-0.96], 0.17 |
| all (6 runs, 657 images) | Akida gate, 96x64, trained from scratch | 3 | 0.60 (0.42-0.71) [0.22-0.85], 0.72 | 0.78 (0.56-0.91) [0.33-0.99], 0.51 | 0.86 (0.76-0.92) [0.65-0.97], 0.34 | 0.84 (0.72-0.93) [0.58-0.98], 0.35 | 0.77 (0.61-0.86) [0.52-0.91], 0.50 |
| all (6 runs, 657 images) | SAD on 64x32 grey | 1 | 0.70 [0.56-0.81], 0.53 | 0.84 [0.72-0.93], 0.25 | 0.88 [0.78-0.95], 0.16 | 0.83 [0.75-0.91], 0.24 | 0.81 [0.76-0.86], 0.29 |
| all (6 runs, 657 images) | Low-resolution descriptor distance, HOG 64x32 | 1 | 0.84 [0.70-0.93], 0.38 | 0.95 [0.90-0.99], 0.11 | 0.97 [0.94-1.00], 0.09 | 0.91 [0.85-0.97], 0.20 | 0.92 [0.89-0.95], 0.20 |

Akida gate above the other gate with separate intervals (same views for both):

- views 1: sunny1: SAD no, HOG no; sunny2: SAD no, HOG no; sunny3: SAD no, HOG no; sunny4: SAD no, HOG no; all held-out runs: SAD no, HOG BELOW
- views 2: sunny1: SAD no, HOG BELOW; sunny2: SAD no, HOG no; sunny3: SAD no, HOG no; sunny4: SAD no, HOG no; all held-out runs: SAD no, HOG BELOW
- views all: sunny1: SAD no, HOG no; sunny2: SAD no, HOG no; sunny3: SAD no, HOG no; sunny4: SAD no, HOG no; all held-out runs: SAD no, HOG no

What more views change (pooled held-out runs, views all minus views 1):

- Akida gate, 96x64, trained from scratch: 0.73 -> 0.77 (+0.05), intervals overlap
- SAD on 64x32 grey: 0.72 -> 0.81 (+0.10), intervals overlap
- Low-resolution descriptor distance, HOG 64x32: 0.95 -> 0.92 (-0.03), intervals overlap

Recall@1 within 2 keyframes on the known frames (the keyframe the gate names; mean over seeds, per held-out run):

| Views per keyframe | Gate | sunny1 | sunny2 | sunny3 | sunny4 |
|---|---|---|---|---|---|
| 1 | Akida gate, 96x64, trained from scratch | 0.73 | 0.90 | 0.86 | 0.47 |
| 1 | SAD on 64x32 grey | 0.46 | 0.67 | 0.65 | 0.61 |
| 1 | Low-resolution descriptor distance, HOG 64x32 | 0.53 | 0.73 | 0.67 | 0.60 |
| 2 | Akida gate, 96x64, trained from scratch | 0.73 | 0.91 | 0.89 | 0.70 |
| 2 | SAD on 64x32 grey | 0.54 | 0.72 | 0.67 | 0.70 |
| 2 | Low-resolution descriptor distance, HOG 64x32 | 0.56 | 0.78 | 0.67 | 0.67 |
| all | Akida gate, 96x64, trained from scratch | 0.75 | 0.92 | 0.91 | 0.75 |
| all | SAD on 64x32 grey | 0.73 | 0.84 | 0.82 | 0.82 |
| all | Low-resolution descriptor distance, HOG 64x32 | 0.71 | 0.86 | 0.78 | 0.79 |

The trained models on the chip side (software backend; AKD1000 device model for the fit):

| Views | Seed | Training images | Processors (Minimal) of 78 | Akida vs Keras 4-bit: correlation / top-1 | Own keyframes within 2 | Loss float, QAT (first -> last epoch) | Training time |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 119 | 4 | 0.9989 / 0.900 | 1.00 | 2.80 -> 1.61, 1.68 -> 1.63 | 4.8 min |
| 1 | 1 | 119 | 4 | 0.9986 / 0.854 | 1.00 | 2.81 -> 1.63, 1.73 -> 1.65 | 5.0 min |
| 1 | 2 | 119 | 4 | 0.9990 / 0.876 | 1.00 | 2.75 -> 1.60, 1.68 -> 1.62 | 6.0 min |
| 2 | 0 | 231 | 4 | 0.9988 / 0.852 | 0.99 | 3.25 -> 1.69, 1.79 -> 1.72 | 4.9 min |
| 2 | 1 | 231 | 4 | 0.9988 / 0.860 | 0.99 | 3.16 -> 1.71, 1.82 -> 1.74 | 5.2 min |
| 2 | 2 | 231 | 4 | 0.9990 / 0.900 | 1.00 | 3.12 -> 1.68, 1.78 -> 1.70 | 4.8 min |
| all | 0 | 657 | 4 | 0.9987 / 0.900 | 0.99 | 3.33 -> 1.77, 1.90 -> 1.80 | 5.7 min |
| all | 1 | 657 | 4 | 0.9989 / 0.891 | 0.99 | 3.30 -> 1.79, 1.96 -> 1.84 | 5.0 min |
| all | 2 | 657 | 4 | 0.9989 / 0.876 | 0.97 | 3.29 -> 1.77, 1.89 -> 1.79 | 4.8 min |

Not run on COLD: the pretrained gate (left out on purpose), the VPRTempo-style gate, SALAD, the calibrated threshold, energy.
