SYNTHETIC CHANGE, KITTI 06, software backend. 270 known frames: 140 calibration, 130 test. A patch from another frame is pasted on each test frame.
Unchanged frames are the negatives, the same frames with the patch are the positives. Scores are 5-frame means
(the change is present in every frame of the stream).

| Gate | Patch area | Score drop (in standard deviations of the unchanged score) | AUROC plain | False wakes at 90% detected, plain | AUROC relative | False wakes at 90% detected, relative |
|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 5% | 0.44 | 0.67 | 0.65 | 0.72 | 0.74 |
| Akida gate, 96x64, trained from scratch | 15% | 1.09 | 0.86 | 0.35 | 0.88 | 0.34 |
| Akida gate, 96x64, trained from scratch | 30% | 1.60 | 0.94 | 0.11 | 0.95 | 0.07 |
| Akida gate, 96x64, trained from scratch | 50% | 1.72 | 0.96 | 0.10 | 0.97 | 0.05 |
| SAD on 64x32 grey | 5% | 0.23 | 0.62 | 0.74 | 0.64 | 0.73 |
| SAD on 64x32 grey | 15% | 0.69 | 0.82 | 0.45 | 0.84 | 0.55 |
| SAD on 64x32 grey | 30% | 1.39 | 0.98 | 0.07 | 0.97 | 0.05 |
| SAD on 64x32 grey | 50% | 1.99 | 1.00 | 0.00 | 1.00 | 0.00 |
| Low-resolution descriptor distance, HOG 64x32 | 5% | 0.42 | 0.68 | 0.57 | 0.71 | 0.75 |
| Low-resolution descriptor distance, HOG 64x32 | 15% | 1.11 | 0.87 | 0.33 | 0.90 | 0.27 |
| Low-resolution descriptor distance, HOG 64x32 | 30% | 2.03 | 0.98 | 0.07 | 0.98 | 0.03 |
| Low-resolution descriptor distance, HOG 64x32 | 50% | 2.77 | 1.00 | 0.00 | 1.00 | 0.00 |
| VPRTempo-style network | 5% | 0.15 | 0.57 | 0.79 | 0.59 | 0.81 |
| VPRTempo-style network | 15% | 0.34 | 0.69 | 0.58 | 0.70 | 0.64 |
| VPRTempo-style network | 30% | 0.67 | 0.84 | 0.32 | 0.87 | 0.34 |
| VPRTempo-style network | 50% | 0.81 | 0.93 | 0.16 | 0.93 | 0.18 |
| Akida gate, pretrained backbone + on-chip learning, 160x160 | 5% | 0.44 | 0.65 | 0.75 | 0.68 | 0.74 |
| Akida gate, pretrained backbone + on-chip learning, 160x160 | 15% | 0.82 | 0.79 | 0.53 | 0.80 | 0.68 |
| Akida gate, pretrained backbone + on-chip learning, 160x160 | 30% | 1.14 | 0.92 | 0.25 | 0.92 | 0.24 |
| Akida gate, pretrained backbone + on-chip learning, 160x160 | 50% | 1.37 | 0.97 | 0.08 | 0.96 | 0.10 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 5% | 0.56 | 0.68 | 0.74 | 0.69 | 0.67 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 15% | 0.91 | 0.82 | 0.42 | 0.83 | 0.36 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 30% | 1.26 | 0.90 | 0.24 | 0.91 | 0.27 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 50% | 1.49 | 0.94 | 0.15 | 0.95 | 0.11 |
