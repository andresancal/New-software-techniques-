Protocol: kitti_05. Descriptor energy per frame: not measured.

| gate | AUROC (5-frame mean) | false wakes at 90% of revisits | energy per detected revisit (mJ) | recall1 within 2 | AUROC (single frame) |
|---|---|---|---|---|---|
| akida gate (software backend) | 0.92 | 0.32 | not measured | 0.93 | 0.90 |
| low-resolution descriptor distance (HOG, 64x32) | 0.90 | 0.42 | not measured | 0.85 | 0.90 |
| SAD on 64x32 patch-normalised grey | 0.88 | 0.52 | not measured | 0.79 | 0.87 |
| VPRTempo-style network | 0.75 | 0.80 | not measured | 0.60 | 0.70 |
