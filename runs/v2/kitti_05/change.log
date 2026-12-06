SYNTHETIC CHANGE, KITTI 05, software backend. 259 known frames: 130 calibration, 129 test. A patch from another frame is pasted on each test frame.
Unchanged frames are the negatives, the same frames with the patch are the positives. Scores are 5-frame means
(the change is present in every frame of the stream).

| Gate | Patch area | Score drop (in standard deviations of the unchanged score) | AUROC plain | False wakes at 90% detected, plain | AUROC relative | False wakes at 90% detected, relative |
|---|---|---|---|---|---|---|
| Akida gate, 96x64, trained from scratch | 5% | 0.35 | 0.62 | 0.81 | 0.69 | 0.71 |
| Akida gate, 96x64, trained from scratch | 15% | 0.82 | 0.75 | 0.61 | 0.85 | 0.28 |
| Akida gate, 96x64, trained from scratch | 30% | 1.26 | 0.87 | 0.26 | 0.94 | 0.14 |
| Akida gate, 96x64, trained from scratch | 50% | 1.45 | 0.90 | 0.17 | 0.96 | 0.09 |
| SAD on 64x32 grey | 5% | 0.13 | 0.56 | 0.81 | 0.57 | 0.81 |
| SAD on 64x32 grey | 15% | 0.39 | 0.65 | 0.62 | 0.64 | 0.68 |
| SAD on 64x32 grey | 30% | 0.75 | 0.75 | 0.49 | 0.81 | 0.39 |
| SAD on 64x32 grey | 50% | 1.01 | 0.86 | 0.35 | 0.90 | 0.22 |
| Low-resolution descriptor distance, HOG 64x32 | 5% | 0.16 | 0.58 | 0.73 | 0.59 | 0.75 |
| Low-resolution descriptor distance, HOG 64x32 | 15% | 0.48 | 0.68 | 0.49 | 0.72 | 0.59 |
| Low-resolution descriptor distance, HOG 64x32 | 30% | 0.83 | 0.77 | 0.40 | 0.84 | 0.32 |
| Low-resolution descriptor distance, HOG 64x32 | 50% | 1.21 | 0.85 | 0.22 | 0.92 | 0.16 |
| VPRTempo-style network | 5% | 0.12 | 0.54 | 0.77 | 0.55 | 0.77 |
| VPRTempo-style network | 15% | 0.28 | 0.57 | 0.69 | 0.60 | 0.71 |
| VPRTempo-style network | 30% | 0.38 | 0.59 | 0.60 | 0.64 | 0.66 |
| VPRTempo-style network | 50% | 0.50 | 0.68 | 0.51 | 0.69 | 0.58 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 5% | 0.24 | 0.58 | 0.78 | 0.61 | 0.78 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 15% | 0.55 | 0.70 | 0.59 | 0.74 | 0.40 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 30% | 0.70 | 0.74 | 0.47 | 0.73 | 0.47 |
| Akida gate, pretrained backbone + on-chip learning, 224x224 | 50% | 0.80 | 0.78 | 0.31 | 0.78 | 0.39 |
