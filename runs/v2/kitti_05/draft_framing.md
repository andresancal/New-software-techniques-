KITTI 05, software backend, DRAFT FRAMING (the gate fires on a HIGH score: revisit against new frame).
Corrected labels: known 259, new 1024, excluded 98 (boundary 0, guard 98, band 0).
First labels: known 357, new 1024, excluded 0.
Each cell: corrected labels [first labels]. AUROC is on the 5-frame mean.

| Gate | Seeds | AUROC | False wakes at 90% of revisits (oracle threshold) | Recall@1 within 2 |
|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 3 | 0.90 (0.89-0.92) [0.93 (0.92-0.94)] | 0.31 (0.20-0.46) [0.19 (0.11-0.32)] | 0.89 (0.86-0.92) [0.91 (0.90-0.93)] |
| Low-resolution descriptor distance, HOG 64x32 | 1 | 0.86 [0.90] | 0.60 [0.42] | 0.80 [0.85] |
| SAD on 64x32 grey | 1 | 0.83 [0.88] | 0.56 [0.52] | 0.71 [0.79] |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 1 | 0.71 [0.77] | 0.72 [0.65] | 0.63 [0.69] |
| VPRTempo-style network | 3 | 0.68 (0.66-0.70) [0.77 (0.75-0.78)] | 0.90 (0.85-0.96) [0.83 (0.80-0.88)] | 0.47 (0.41-0.50) [0.59 (0.54-0.61)] |
