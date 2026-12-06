KITTI 00, software backend, DRAFT FRAMING (the gate fires on a HIGH score: revisit against new frame).
Corrected labels: known 614, new 1561, excluded 96 (boundary 4, guard 92, band 0).
First labels: known 614, new 1653, excluded 4.
Each cell: corrected labels [first labels]. AUROC is on the 5-frame mean.

| Gate | Seeds | AUROC | False wakes at 90% of revisits (oracle threshold) | Recall@1 within 2 |
|---|---|---|---|---|
| Low-resolution descriptor distance, HOG 64x32 | 1 | 0.91 [0.91] | 0.32 [0.31] | 0.83 [0.83] |
| VPRTempo-style network | 3 | 0.91 (0.89-0.92) [0.91 (0.89-0.92)] | 0.39 (0.34-0.42) [0.40 (0.36-0.43)] | 0.62 (0.62-0.63) [0.62 (0.62-0.63)] |
| SAD on 64x32 grey | 1 | 0.89 [0.90] | 0.54 [0.52] | 0.82 [0.82] |
| Akida gate, 96x64, trained from scratch | 3 | 0.88 (0.86-0.90) [0.88 (0.85-0.90)] | 0.27 (0.23-0.31) [0.27 (0.22-0.31)] | 0.90 (0.89-0.91) [0.90 (0.89-0.91)] |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 1 | 0.78 [0.78] | 0.61 [0.62] | 0.63 [0.63] |
