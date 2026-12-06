Protocol: kitti_06. Descriptor energy per frame: not measured.

| gate | AUROC (5-frame mean) | false wakes at 90% of revisits | energy per detected revisit (mJ) | recall1 within 2 | AUROC (single frame) |
|---|---|---|---|---|---|
| low-resolution descriptor distance (SALAD at 126x126) | 0.99 | 0.00 | not measured | 1.00 | 0.98 |
| low-resolution descriptor distance (HOG, 64x32) | 0.99 | 0.02 | not measured | 0.97 | 0.95 |
| SAD on 64x32 patch-normalised grey | 0.96 | 0.14 | not measured | 0.96 | 0.91 |
| VPRTempo-style network | 0.87 | 0.54 | not measured | 0.78 | 0.76 |
| akida gate (software backend) | 0.85 | 0.40 | not measured | 0.98 | 0.80 |
| akida gate, pretrained backbone + on-chip learning (software backend) | 0.78 | 0.71 | not measured | 0.78 | 0.72 |
