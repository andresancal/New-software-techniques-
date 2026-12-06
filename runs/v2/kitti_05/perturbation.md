GRADED PERTURBATION, KITTI 05, software backend, mapped framing. Query frames: known 259, new 1024, excluded 98.
Every query frame gets the perturbation. Keyframes and gates are unchanged. Cell: AUROC of new against known on the
5-frame mean [95% block-bootstrap interval; for gates with seeds the mean over seeds and the envelope of the intervals].
This test favours the Akida gate by construction: it was trained with brightness, gamma and crop augmentation.

brightness (unperturbed = 1.0)

| Gate | 0.25 | 0.4 | 0.6 | 0.8 | 1.0 | 1.25 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 0.82 [0.69-0.92] | 0.89 [0.78-0.96] | 0.90 [0.78-0.98] | 0.90 [0.79-0.98] | 0.90 [0.79-0.98] | 0.89 [0.75-0.97] | 0.86 [0.71-0.95] | 0.78 [0.59-0.93] |
| SAD on 64x32 grey | 0.83 [0.71-0.93] | 0.83 [0.71-0.93] | 0.83 [0.71-0.93] | 0.83 [0.71-0.93] | 0.83 [0.71-0.93] | 0.83 [0.72-0.93] | 0.83 [0.71-0.92] | 0.84 [0.73-0.92] |
| Low-resolution descriptor distance, HOG 64x32 | 0.87 [0.74-0.96] | 0.86 [0.74-0.96] | 0.86 [0.74-0.96] | 0.86 [0.74-0.96] | 0.86 [0.73-0.96] | 0.85 [0.72-0.96] | 0.84 [0.69-0.96] | 0.81 [0.66-0.94] |
| VPRTempo-style network | 0.69 [0.53-0.84] | 0.69 [0.52-0.84] | 0.68 [0.52-0.84] | 0.68 [0.52-0.84] | 0.68 [0.52-0.84] | 0.69 [0.52-0.84] | 0.69 [0.52-0.84] | 0.68 [0.50-0.83] |
| Akida gate, pretrained backbone + on-chip learning, 224x224 (one run, no seed) | 0.65 [0.50-0.79] | 0.68 [0.54-0.82] | 0.70 [0.55-0.84] | 0.70 [0.56-0.83] | 0.71 [0.57-0.84] | 0.70 [0.57-0.83] | 0.68 [0.54-0.81] | 0.65 [0.52-0.79] |

contrast (unperturbed = 1.0)

| Gate | 0.25 | 0.4 | 0.6 | 0.8 | 1.0 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 0.57 [0.32-0.81] | 0.66 [0.44-0.82] | 0.83 [0.69-0.93] | 0.88 [0.77-0.96] | 0.90 [0.79-0.98] | 0.89 [0.79-0.96] | 0.83 [0.69-0.92] | 0.75 [0.59-0.87] |
| SAD on 64x32 grey | 0.83 [0.71-0.93] | 0.83 [0.71-0.93] | 0.83 [0.71-0.93] | 0.83 [0.71-0.93] | 0.83 [0.71-0.93] | 0.83 [0.73-0.92] | 0.83 [0.73-0.92] | 0.84 [0.74-0.92] |
| Low-resolution descriptor distance, HOG 64x32 | 0.86 [0.74-0.96] | 0.86 [0.73-0.96] | 0.86 [0.74-0.96] | 0.86 [0.74-0.96] | 0.86 [0.73-0.96] | 0.85 [0.71-0.96] | 0.85 [0.71-0.96] | 0.86 [0.71-0.97] |
| VPRTempo-style network | 0.69 [0.52-0.84] | 0.69 [0.52-0.84] | 0.68 [0.52-0.84] | 0.68 [0.52-0.84] | 0.68 [0.52-0.84] | 0.68 [0.51-0.83] | 0.68 [0.52-0.83] | 0.69 [0.53-0.84] |
| Akida gate, pretrained backbone + on-chip learning, 224x224 (one run, no seed) | 0.65 [0.52-0.78] | 0.69 [0.56-0.81] | 0.69 [0.56-0.81] | 0.69 [0.55-0.81] | 0.71 [0.57-0.84] | 0.67 [0.51-0.82] | 0.65 [0.51-0.80] | 0.62 [0.48-0.77] |

shift_x (unperturbed = 0.0)

| Gate | 0.0 | 0.02 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 0.90 [0.79-0.98] | 0.90 [0.79-0.98] | 0.90 [0.78-0.98] | 0.89 [0.75-0.97] | 0.88 [0.76-0.97] | 0.86 [0.73-0.96] | 0.77 [0.61-0.90] |
| SAD on 64x32 grey | 0.83 [0.71-0.93] | 0.85 [0.74-0.94] | 0.82 [0.71-0.91] | 0.65 [0.51-0.77] | 0.63 [0.48-0.77] | 0.59 [0.46-0.72] | 0.50 [0.38-0.63] |
| Low-resolution descriptor distance, HOG 64x32 | 0.86 [0.73-0.96] | 0.86 [0.73-0.96] | 0.85 [0.72-0.95] | 0.77 [0.63-0.89] | 0.67 [0.52-0.80] | 0.61 [0.48-0.72] | 0.43 [0.33-0.53] |
| VPRTempo-style network | 0.68 [0.52-0.84] | 0.78 [0.59-0.92] | 0.61 [0.49-0.71] | 0.51 [0.22-0.76] | 0.60 [0.38-0.78] | 0.45 [0.34-0.58] | 0.52 [0.34-0.72] |
| Akida gate, pretrained backbone + on-chip learning, 224x224 (one run, no seed) | 0.71 [0.57-0.84] | 0.69 [0.56-0.82] | 0.68 [0.54-0.81] | 0.64 [0.48-0.78] | 0.63 [0.46-0.78] | 0.61 [0.43-0.77] | 0.57 [0.38-0.74] |

shift_y (unperturbed = 0.0)

| Gate | 0.0 | 0.02 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 0.90 [0.79-0.98] | 0.90 [0.79-0.98] | 0.89 [0.77-0.97] | 0.87 [0.76-0.96] | 0.84 [0.69-0.94] | 0.80 [0.61-0.93] | 0.65 [0.37-0.83] |
| SAD on 64x32 grey | 0.83 [0.71-0.93] | 0.81 [0.69-0.91] | 0.77 [0.64-0.88] | 0.60 [0.48-0.71] | 0.42 [0.32-0.52] | 0.48 [0.39-0.58] | 0.49 [0.37-0.61] |
| Low-resolution descriptor distance, HOG 64x32 | 0.86 [0.73-0.96] | 0.85 [0.73-0.96] | 0.84 [0.71-0.96] | 0.84 [0.70-0.95] | 0.81 [0.67-0.92] | 0.70 [0.55-0.84] | 0.58 [0.43-0.72] |
| VPRTempo-style network | 0.68 [0.52-0.84] | 0.67 [0.51-0.83] | 0.51 [0.34-0.67] | 0.41 [0.25-0.59] | 0.40 [0.29-0.52] | 0.43 [0.30-0.58] | 0.41 [0.27-0.55] |
| Akida gate, pretrained backbone + on-chip learning, 224x224 (one run, no seed) | 0.71 [0.57-0.84] | 0.68 [0.54-0.82] | 0.63 [0.46-0.79] | 0.64 [0.48-0.79] | 0.61 [0.45-0.77] | 0.61 [0.45-0.77] | 0.59 [0.44-0.73] |

First tested strength at which the AUROC is below 0.8:

| Gate | Unperturbed AUROC | Darker (gain) | Brighter (gain) | Lower contrast | Higher contrast | Shift right | Shift down |
|---|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 0.90 | not reached (tested to 0.25) | 2.0 | 0.4 | 3.0 | 0.3 | 0.3 |
| SAD on 64x32 grey | 0.83 | not reached (tested to 0.25) | not reached (tested to 2.0) | not reached (tested to 0.25) | not reached (tested to 3.0) | 0.1 | 0.05 |
| Low-resolution descriptor distance, HOG 64x32 | 0.86 | not reached (tested to 0.25) | not reached (tested to 2.0) | not reached (tested to 0.25) | not reached (tested to 3.0) | 0.1 | 0.2 |
| VPRTempo-style network | 0.68 | below without perturbation | below without perturbation | below without perturbation | below without perturbation | below without perturbation | below without perturbation |
| Akida gate, pretrained backbone + on-chip learning, 224x224 (one run, no seed) | 0.71 | below without perturbation | below without perturbation | below without perturbation | below without perturbation | below without perturbation | below without perturbation |

Conditions where the Akida gate is above both SAD and HOG with separate intervals: shift_x 0.2.
