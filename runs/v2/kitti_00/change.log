SYNTHETIC CHANGE, KITTI 00, software backend. 614 known frames: 310 calibration, 304 test. A patch from another frame is pasted on each test frame.
Unchanged frames are the negatives, the same frames with the patch are the positives. Scores are 5-frame means
(the change is present in every frame of the stream).

| Gate | Patch area | Score drop (in standard deviations of the unchanged score) | AUROC plain | False wakes at 90% detected, plain | AUROC relative | False wakes at 90% detected, relative |
|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 5% | 0.35 | 0.62 | 0.79 | 0.63 | 0.83 |
| Akida gate, 96x64, trained from scratch | 15% | 0.82 | 0.78 | 0.48 | 0.78 | 0.45 |
| Akida gate, 96x64, trained from scratch | 30% | 1.17 | 0.89 | 0.23 | 0.87 | 0.27 |
| Akida gate, 96x64, trained from scratch | 50% | 1.29 | 0.92 | 0.15 | 0.88 | 0.25 |
| SAD on 64x32 grey | 5% | 0.16 | 0.58 | 0.77 | 0.57 | 0.84 |
| SAD on 64x32 grey | 15% | 0.45 | 0.71 | 0.48 | 0.70 | 0.64 |
| SAD on 64x32 grey | 30% | 0.79 | 0.80 | 0.32 | 0.84 | 0.34 |
| SAD on 64x32 grey | 50% | 1.18 | 0.91 | 0.16 | 0.94 | 0.15 |
| Low-resolution descriptor distance, HOG 64x32 | 5% | 0.26 | 0.63 | 0.67 | 0.62 | 0.81 |
| Low-resolution descriptor distance, HOG 64x32 | 15% | 0.68 | 0.78 | 0.37 | 0.78 | 0.51 |
| Low-resolution descriptor distance, HOG 64x32 | 30% | 1.22 | 0.88 | 0.18 | 0.92 | 0.17 |
| Low-resolution descriptor distance, HOG 64x32 | 50% | 1.73 | 0.93 | 0.10 | 0.98 | 0.05 |
| VPRTempo-style network | 5% | 0.15 | 0.57 | 0.83 | 0.56 | 0.82 |
| VPRTempo-style network | 15% | 0.38 | 0.69 | 0.59 | 0.69 | 0.61 |
| VPRTempo-style network | 30% | 0.60 | 0.80 | 0.33 | 0.77 | 0.38 |
| VPRTempo-style network | 50% | 0.75 | 0.89 | 0.24 | 0.83 | 0.28 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 5% | 0.28 | 0.59 | 0.78 | 0.64 | 0.78 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 15% | 0.49 | 0.66 | 0.64 | 0.73 | 0.62 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 30% | 0.74 | 0.74 | 0.54 | 0.83 | 0.46 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 50% | 0.91 | 0.81 | 0.34 | 0.90 | 0.26 |
