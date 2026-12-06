KITTI 06, software backend, DRAFT FRAMING (the gate fires on a HIGH score: revisit against new frame).
Corrected labels: known 270, new 184, excluded 97 (boundary 0, guard 97, band 0).
First labels: known 270, new 281, excluded 0.
Each cell: corrected labels [first labels]. AUROC is on the 5-frame mean.

| Gate | Seeds | AUROC | False wakes at 90% of revisits (oracle threshold) | Recall@1 within 2 |
|---|---|---|---|---|
| Low-resolution descriptor distance, SALAD at 126x126 | 1 | 1.00 [0.99] | 0.00 [0.00] | 1.00 [1.00] |
| Low-resolution descriptor distance, HOG 64x32 | 1 | 0.98 [0.99] | 0.04 [0.02] | 0.97 [0.97] |
| SAD on 64x32 grey | 1 | 0.98 [0.96] | 0.03 [0.14] | 0.96 [0.96] |
| Akida gate, 96x64, trained from scratch | 3 | 0.93 (0.91-0.94) [0.84 (0.78-0.89)] | 0.21 (0.20-0.22) [0.38 (0.29-0.44)] | 0.98 (0.98-0.99) [0.98 (0.98-0.99)] |
| VPRTempo-style network | 3 | 0.92 (0.91-0.93) [0.90 (0.87-0.92)] | 0.32 (0.30-0.35) [0.47 (0.40-0.54)] | 0.78 (0.75-0.80) [0.78 (0.75-0.80)] |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 1 | 0.78 [0.78] | 0.66 [0.71] | 0.78 [0.78] |
| Akida gate, pretrained backbone + on-chip learning, 160x160 | 1 | 0.78 [0.79] | 0.74 [0.72] | 0.79 [0.79] |
