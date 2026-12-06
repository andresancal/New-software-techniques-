GRADED PERTURBATION, KITTI 06, software backend, mapped framing. Query frames: known 270, new 184, excluded 97.
Every query frame gets the perturbation. Keyframes and gates are unchanged. Cell: AUROC of new against known on the
5-frame mean [95% block-bootstrap interval; for gates with seeds the mean over seeds and the envelope of the intervals].
This test favours the Akida gate by construction: it was trained with brightness, gamma and crop augmentation.

brightness (unperturbed = 1.0)

| Gate | 0.25 | 0.4 | 0.6 | 0.8 | 1.0 | 1.25 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 0.80 [0.67-0.92] | 0.91 [0.79-0.98] | 0.92 [0.84-0.98] | 0.93 [0.81-0.98] | 0.93 [0.84-0.98] | 0.90 [0.78-0.97] | 0.86 [0.74-0.95] | 0.71 [0.49-0.88] |
| SAD on 64x32 grey | 0.98 [0.92-1.00] | 0.98 [0.92-1.00] | 0.98 [0.92-1.00] | 0.98 [0.92-1.00] | 0.98 [0.92-1.00] | 0.98 [0.92-1.00] | 0.97 [0.92-1.00] | 0.96 [0.89-1.00] |
| Low-resolution descriptor distance, HOG 64x32 | 0.98 [0.96-1.00] | 0.99 [0.96-1.00] | 0.98 [0.96-1.00] | 0.98 [0.96-1.00] | 0.98 [0.96-1.00] | 0.98 [0.95-1.00] | 0.98 [0.94-1.00] | 0.95 [0.88-0.99] |
| VPRTempo-style network | 0.92 [0.79-0.99] | 0.92 [0.79-0.99] | 0.92 [0.79-0.99] | 0.92 [0.79-0.99] | 0.92 [0.79-0.99] | 0.92 [0.80-0.99] | 0.92 [0.79-0.99] | 0.90 [0.73-0.98] |
| Akida gate, pretrained backbone + on-chip learning, 160x160 (one run, no seed) | 0.41 [0.26-0.57] | 0.55 [0.40-0.70] | 0.67 [0.52-0.81] | 0.72 [0.55-0.86] | 0.78 [0.61-0.90] | 0.78 [0.63-0.89] | 0.77 [0.62-0.90] | 0.71 [0.56-0.84] |
| Akida gate, pretrained backbone + on-chip learning, 224x224 (one run, no seed) | 0.51 [0.34-0.67] | 0.56 [0.41-0.72] | 0.72 [0.58-0.85] | 0.74 [0.60-0.87] | 0.78 [0.63-0.91] | 0.75 [0.59-0.88] | 0.71 [0.54-0.86] | 0.68 [0.53-0.83] |

contrast (unperturbed = 1.0)

| Gate | 0.25 | 0.4 | 0.6 | 0.8 | 1.0 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 0.66 [0.46-0.86] | 0.66 [0.42-0.83] | 0.77 [0.53-0.95] | 0.89 [0.76-0.98] | 0.93 [0.84-0.98] | 0.88 [0.75-0.97] | 0.87 [0.70-0.97] | 0.86 [0.66-0.96] |
| SAD on 64x32 grey | 0.98 [0.92-1.00] | 0.98 [0.92-1.00] | 0.98 [0.92-1.00] | 0.98 [0.92-1.00] | 0.98 [0.92-1.00] | 0.98 [0.92-1.00] | 0.98 [0.92-1.00] | 0.98 [0.92-1.00] |
| Low-resolution descriptor distance, HOG 64x32 | 0.98 [0.96-1.00] | 0.98 [0.96-1.00] | 0.98 [0.96-1.00] | 0.98 [0.96-1.00] | 0.98 [0.96-1.00] | 0.98 [0.95-1.00] | 0.97 [0.92-1.00] | 0.96 [0.91-0.99] |
| VPRTempo-style network | 0.92 [0.78-0.99] | 0.92 [0.79-0.99] | 0.92 [0.79-0.99] | 0.92 [0.79-0.99] | 0.92 [0.79-0.99] | 0.92 [0.81-0.98] | 0.91 [0.80-0.98] | 0.89 [0.74-0.97] |
| Akida gate, pretrained backbone + on-chip learning, 160x160 (one run, no seed) | 0.45 [0.29-0.61] | 0.51 [0.34-0.67] | 0.59 [0.43-0.73] | 0.68 [0.52-0.81] | 0.78 [0.61-0.90] | 0.79 [0.65-0.90] | 0.77 [0.63-0.88] | 0.68 [0.54-0.81] |
| Akida gate, pretrained backbone + on-chip learning, 224x224 (one run, no seed) | 0.50 [0.36-0.65] | 0.54 [0.38-0.70] | 0.64 [0.46-0.80] | 0.77 [0.62-0.88] | 0.78 [0.63-0.91] | 0.75 [0.61-0.87] | 0.71 [0.57-0.84] | 0.68 [0.53-0.82] |

shift_x (unperturbed = 0.0)

| Gate | 0.0 | 0.02 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 0.93 [0.84-0.98] | 0.92 [0.83-0.99] | 0.92 [0.81-0.99] | 0.92 [0.79-0.99] | 0.87 [0.63-0.99] | 0.79 [0.58-0.95] | 0.64 [0.41-0.84] |
| SAD on 64x32 grey | 0.98 [0.92-1.00] | 0.96 [0.90-0.99] | 0.90 [0.79-0.97] | 0.90 [0.81-0.96] | 0.87 [0.74-0.96] | 0.85 [0.70-0.96] | 0.73 [0.55-0.88] |
| Low-resolution descriptor distance, HOG 64x32 | 0.98 [0.96-1.00] | 0.96 [0.89-1.00] | 0.91 [0.79-0.98] | 0.71 [0.52-0.87] | 0.63 [0.44-0.80] | 0.67 [0.46-0.84] | 0.50 [0.31-0.67] |
| VPRTempo-style network | 0.92 [0.79-0.99] | 0.82 [0.70-0.92] | 0.66 [0.42-0.84] | 0.55 [0.35-0.72] | 0.50 [0.29-0.67] | 0.56 [0.35-0.75] | 0.61 [0.38-0.76] |
| Akida gate, pretrained backbone + on-chip learning, 160x160 (one run, no seed) | 0.78 [0.61-0.90] | 0.78 [0.63-0.90] | 0.73 [0.59-0.84] | 0.70 [0.55-0.83] | 0.68 [0.54-0.80] | 0.62 [0.47-0.77] | 0.65 [0.48-0.80] |
| Akida gate, pretrained backbone + on-chip learning, 224x224 (one run, no seed) | 0.78 [0.63-0.91] | 0.78 [0.65-0.90] | 0.72 [0.57-0.86] | 0.68 [0.52-0.83] | 0.65 [0.49-0.81] | 0.60 [0.42-0.78] | 0.62 [0.43-0.83] |

shift_y (unperturbed = 0.0)

| Gate | 0.0 | 0.02 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 0.93 [0.84-0.98] | 0.93 [0.85-0.98] | 0.90 [0.78-0.98] | 0.90 [0.77-0.97] | 0.90 [0.80-0.97] | 0.86 [0.70-0.97] | 0.85 [0.64-0.98] |
| SAD on 64x32 grey | 0.98 [0.92-1.00] | 0.97 [0.91-1.00] | 0.95 [0.87-0.99] | 0.72 [0.49-0.91] | 0.66 [0.40-0.89] | 0.59 [0.34-0.81] | 0.47 [0.28-0.65] |
| Low-resolution descriptor distance, HOG 64x32 | 0.98 [0.96-1.00] | 0.99 [0.96-1.00] | 0.99 [0.96-1.00] | 0.99 [0.96-1.00] | 0.92 [0.84-0.98] | 0.76 [0.59-0.90] | 0.70 [0.53-0.84] |
| VPRTempo-style network | 0.92 [0.79-0.99] | 0.87 [0.68-0.97] | 0.63 [0.44-0.82] | 0.41 [0.18-0.62] | 0.43 [0.19-0.64] | 0.56 [0.30-0.79] | 0.52 [0.31-0.77] |
| Akida gate, pretrained backbone + on-chip learning, 160x160 (one run, no seed) | 0.78 [0.61-0.90] | 0.74 [0.58-0.87] | 0.75 [0.59-0.87] | 0.75 [0.59-0.88] | 0.70 [0.53-0.85] | 0.64 [0.47-0.80] | 0.47 [0.29-0.66] |
| Akida gate, pretrained backbone + on-chip learning, 224x224 (one run, no seed) | 0.78 [0.63-0.91] | 0.77 [0.63-0.89] | 0.77 [0.62-0.90] | 0.73 [0.58-0.86] | 0.66 [0.49-0.83] | 0.58 [0.40-0.74] | 0.51 [0.34-0.71] |

First tested strength at which the AUROC is below 0.8:

| Gate | Unperturbed AUROC | Darker (gain) | Brighter (gain) | Lower contrast | Higher contrast | Shift right | Shift down |
|---|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 0.93 | not reached (tested to 0.25) | 2.0 | 0.6 | not reached (tested to 3.0) | 0.2 | not reached (tested to 0.3) |
| SAD on 64x32 grey | 0.98 | not reached (tested to 0.25) | not reached (tested to 2.0) | not reached (tested to 0.25) | not reached (tested to 3.0) | 0.3 | 0.1 |
| Low-resolution descriptor distance, HOG 64x32 | 0.98 | not reached (tested to 0.25) | not reached (tested to 2.0) | not reached (tested to 0.25) | not reached (tested to 3.0) | 0.1 | 0.2 |
| VPRTempo-style network | 0.92 | not reached (tested to 0.25) | not reached (tested to 2.0) | not reached (tested to 0.25) | not reached (tested to 3.0) | 0.05 | 0.05 |
| Akida gate, pretrained backbone + on-chip learning, 160x160 (one run, no seed) | 0.78 | below without perturbation | below without perturbation | below without perturbation | below without perturbation | below without perturbation | below without perturbation |
| Akida gate, pretrained backbone + on-chip learning, 224x224 (one run, no seed) | 0.78 | below without perturbation | below without perturbation | below without perturbation | below without perturbation | below without perturbation | below without perturbation |

Conditions where the Akida gate is above both SAD and HOG with separate intervals: none.
