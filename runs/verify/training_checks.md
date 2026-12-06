Loss is the mean over one tenth of the training steps (300 steps float, 150 steps quantization-aware). The training batches are
augmented, so the loss never reaches 0. "Own keyframes" are the un-augmented keyframe images as the gate sees them at inference:
exact class / within 2 classes (the labels are soft over +-2 neighbours).

| Seq | Seed | Same file as the reported model | Float loss, epoch 1 -> 10 | QAT loss, epoch 1 -> 10 | QAT epoch 1 / float epoch 10 | Own keyframes: float | Keras 4-bit | Akida | Akida vs Keras: correlation / top-1 | per_tensor |
|---|---|---|---|---|---|---|---|---|---|---|
| 00 | 0 | yes | 4.262 -> 1.793 | 2.080 -> 1.910 | 1.16 | 0.90 / 0.99 | 0.78 / 0.98 | 0.76 / 0.98 | 0.9982 / 0.854 | yes |
| 00 | 1 | yes | 4.265 -> 1.786 | 2.144 -> 1.885 | 1.20 | 0.88 / 0.99 | 0.75 / 0.97 | 0.76 / 0.98 | 0.9984 / 0.853 | yes |
| 00 | 2 | yes | 4.201 -> 1.794 | 2.058 -> 1.892 | 1.15 | 0.84 / 0.99 | 0.74 / 0.98 | 0.73 / 0.97 | 0.9982 / 0.841 | yes |
| 05 | 0 | yes | 3.591 -> 1.701 | 1.908 -> 1.767 | 1.12 | 0.89 / 0.98 | 0.81 / 0.97 | 0.75 / 0.97 | 0.9975 / 0.834 | yes |
| 05 | 1 | yes | 3.565 -> 1.713 | 2.012 -> 1.826 | 1.17 | 0.89 / 0.97 | 0.79 / 0.97 | 0.78 / 0.96 | 0.9973 / 0.823 | yes |
| 05 | 2 | yes | 3.553 -> 1.701 | 1.897 -> 1.751 | 1.12 | 0.90 / 0.97 | 0.73 / 0.97 | 0.76 / 0.96 | 0.9981 / 0.855 | yes |
| 06 | 0 | yes | 2.957 -> 1.616 | 1.787 -> 1.679 | 1.11 | 0.92 / 1.00 | 0.82 / 1.00 | 0.82 / 1.00 | 0.9985 / 0.878 | yes |
| 06 | 1 | yes | 2.937 -> 1.609 | 1.758 -> 1.673 | 1.09 | 0.92 / 1.00 | 0.81 / 1.00 | 0.86 / 1.00 | 0.9984 / 0.887 | yes |
| 06 | 2 | yes | 2.938 -> 1.613 | 1.772 -> 1.663 | 1.10 | 0.90 / 1.00 | 0.89 / 1.00 | 0.89 / 1.00 | 0.9983 / 0.891 | yes |

Layer activity of the Akida model on the query frames: share of activations that are zero / share at the largest value (15) /
channels that are never active.

| Seq | Seed | conv_0 | sep_1 | sep_2 | sep_3 |
|---|---|---|---|---|---|
| 00 | 0 | 0.56 / 0.001 / 0 of 16 | 0.54 / 0.001 / 0 of 32 | 0.63 / 0.002 / 0 of 64 | 0.51 / 0.006 / 0 of 128 |
| 00 | 1 | 0.52 / 0.000 / 0 of 16 | 0.54 / 0.001 / 0 of 32 | 0.65 / 0.001 / 0 of 64 | 0.53 / 0.006 / 0 of 128 |
| 00 | 2 | 0.46 / 0.001 / 0 of 16 | 0.59 / 0.003 / 0 of 32 | 0.64 / 0.002 / 0 of 64 | 0.53 / 0.004 / 0 of 128 |
| 05 | 0 | 0.50 / 0.001 / 0 of 16 | 0.52 / 0.002 / 0 of 32 | 0.66 / 0.002 / 0 of 64 | 0.55 / 0.001 / 0 of 128 |
| 05 | 1 | 0.57 / 0.000 / 0 of 16 | 0.54 / 0.002 / 0 of 32 | 0.65 / 0.002 / 0 of 64 | 0.57 / 0.002 / 0 of 128 |
| 05 | 2 | 0.51 / 0.001 / 0 of 16 | 0.59 / 0.003 / 0 of 32 | 0.67 / 0.001 / 0 of 64 | 0.56 / 0.003 / 0 of 128 |
| 06 | 0 | 0.62 / 0.001 / 0 of 16 | 0.53 / 0.003 / 0 of 32 | 0.63 / 0.002 / 0 of 64 | 0.58 / 0.001 / 0 of 128 |
| 06 | 1 | 0.58 / 0.001 / 0 of 16 | 0.57 / 0.003 / 0 of 32 | 0.64 / 0.001 / 0 of 64 | 0.59 / 0.001 / 0 of 128 |
| 06 | 2 | 0.56 / 0.001 / 0 of 16 | 0.58 / 0.003 / 0 of 32 | 0.64 / 0.002 / 0 of 64 | 0.56 / 0.001 / 0 of 128 |

Seeds: KITTI 00: 3 different models from 3 seeds, draft AUROC 0.88, 0.86, 0.90; KITTI 05: 3 different models from 3 seeds, draft AUROC 0.89, 0.90, 0.92; KITTI 06: 3 different models from 3 seeds, draft AUROC 0.93, 0.94, 0.91

Keras 4-bit against Akida at the level of the gate (draft framing, 5-frame mean): largest AUROC difference 0.004, largest false-wake difference 0.033 over 9 runs.

Flags: none

Pretrained gate (AkidaNet edge + on-chip learning layer). Its learning step has no seed in akida 2.19.3, so two runs of
the same command give different models. Each cell: reported run, then the repeats. Mapped framing.

| Seq | Input | Runs | AUROC | False wakes at 90% detected (oracle) | Calibrated: detected / false wakes | Same model file every run |
|---|---|---|---|---|---|---|
| 00 | 224x224 | 3 | 0.78, 0.79, 0.79 | 0.54, 0.51, 0.52 | 0.98 / 0.59, 0.98 / 0.57, 0.98 / 0.58 | NO |
| 05 | 224x224 | 3 | 0.71, 0.68, 0.72 | 0.65, 0.63, 0.64 | 0.87 / 0.40, 0.89 / 0.40, 0.88 / 0.41 | NO |
| 06 | 160x160 | 3 | 0.78, 0.78, 0.79 | 0.46, 0.41, 0.42 | 0.79 / 0.31, 0.81 / 0.31, 0.79 / 0.30 | NO |
| 06 | 224x224 | 3 | 0.78, 0.80, 0.79 | 0.48, 0.41, 0.41 | 0.49 / 0.25, 0.41 / 0.22, 0.45 / 0.23 | NO |
