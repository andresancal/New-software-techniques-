# Verification pass (KITTI only)

Everything here ran on the Akida software backend on a CPU. No board, no GPU.
GardensPoint was left aside. "Simulated device" means a Python stand-in object:
it shows which code runs and what the host passes on, never what a chip does.

How to repeat it:

```bash
python verify_pipeline.py                 # input path, labels, host logic, board messages. About 2 minutes
for s in 00 05 06; do for k in 0 1 2; do  # re-runs of the reported models, about 5 minutes each
  python train_gate.py --dataset kitti --seq $s --seed $k --out runs/verify/kitti_$s/seed$k; done; done
python verify_training.py                 # loss, accuracy on the keyframes, layer activity, agreement
```

Outputs: `runs/verify/pipeline_checks.md`, `runs/verify/training_checks.md`,
`runs/verify/training_loss.png`, `runs/verify/augmented_samples_kitti_<seq>.png`.

## Findings that needed a fix

| # | Finding | Fix | Reported numbers changed? |
|---|---|---|---|
| 1 | **The pretrained gate is not reproducible.** Akida's on-chip learning step has no seed in akida 2.19.3 (nothing in the Python API, and seeding Python, numpy and TensorFlow changes nothing). Two runs of the same command give different models. Found when the clean clone gave AUROC 0.80 on sequence 06 where 0.78 was reported. | Each configuration was run three times. The table below gives all runs next to the reported one. The README now says the reported value is one draw. | Yes, see "Numbers that moved". |
| 2 | **`hil_run.py` counted the calibration frames in its own results.** The threshold is chosen on the first 30% of the frames, and "events detected" and "false-wake rate" were then computed on all frames, those 30% included. (`mapped_eval.py`, which made the README tables, already scored only the other 70%.) | `results.json` now has `at_this_threshold.after_calibration_part` next to the whole-query values, and the run prints both. | Yes for the dry-run table: sequence 06 detected 0.77 -> 0.70 after calibration. |
| 3 | **A short run crashed after the replay.** `hil_run.py --limit 50` on KITTI ended in a stack trace (`roc_auc_score` with one class), after the frames had been played. On the board that would have lost the run. | With only one class among the played frames the run finishes, prints a `note:` and writes no metrics. | No |
| 4 | **Disk time was mixed into the latency.** `prep_ms` was file decode plus resize, and the host logic was not timed. | `frames.csv` now has `read_ms`, `resize_ms`, `infer_ms`, `logic_ms`, `hook_ms`; `results.json` has `latency_parts_ms`. | No (new columns) |
| 5 | **Board problems ended in stack traces.** `--backend board` without a board raised `RuntimeError`; a missing model file, a device without power meter, or a failed mapping were not handled. | One line starting with `error:` (stops) or `note:` (continues without energy). `check_board.py` and `add_keyframe.py` too. | No |
| 6 | **README steps that did not work as written** from a clean clone: `python check_labels.py` needs all three sequences but step 2 downloads only 06 by default (stack trace); `mapped_eval.py` silently gives fewer rows without the pretrained models and the SALAD descriptors, which are not in the repo. | README step 5 uses `--seq 06`; a missing sequence gives `error: KITTI sequence 00 is not in ... Download it with: python prep_kitti.py --seq 00`; step 8 says what each row needs. | No |
| 7 | `add_keyframe.py` mapped to the board with Akida's default mode, not with `board: map_mode`. | It now uses the same setting as `hil_run.py`. | No |

## Numbers that moved

Old values are kept. New ones are next to them.

**Pretrained gate, mapped framing** (reported run first, then the repeats; `runs/verify/pretrained_repeats/`):

| Seq | Input | Runs | AUROC | False wakes at 90% detected (oracle) | Calibrated: detected / false wakes | Same model file every run |
|---|---|---|---|---|---|---|
| 00 | 224x224 | 3 | 0.78, 0.79, 0.79 | 0.54, 0.51, 0.52 | 0.98 / 0.59, 0.98 / 0.57, 0.98 / 0.58 | NO |
| 05 | 224x224 | 3 | 0.71, 0.68, 0.72 | 0.65, 0.63, 0.64 | 0.87 / 0.40, 0.89 / 0.40, 0.88 / 0.41 | NO |
| 06 | 160x160 | 3 | 0.78, 0.78, 0.79 | 0.46, 0.41, 0.42 | 0.79 / 0.31, 0.81 / 0.31, 0.79 / 0.30 | NO |
| 06 | 224x224 | 3 | 0.78, 0.80, 0.79 | 0.48, 0.41, 0.41 | 0.49 / 0.25, 0.41 / 0.22, 0.45 / 0.23 | NO |

The README's ranking statements do not depend on these differences: the
pretrained gate stays the weakest Akida option in every run.

**Dry run, calibrated threshold** (seed 0; README step 9):

| Sequence | Detected, whole query (reported before) | Detected, after the calibration part | False wakes, whole / after |
|---|---|---|---|
| 00 | 1467 of 1561 = 0.94 | 975 of 1014 = 0.96 | 0.52 / 0.52 |
| 05 | 952 of 1024 = 0.93 | 746 of 795 = 0.94 | 0.24 / 0.22 |
| 06 | 142 of 184 = 0.77 | 81 of 116 = 0.70 | 0.09 / 0.09 |

Nothing else moved. All nine trained gates, the thresholds, the wake counts and
the metrics of the three dry runs are identical to what was reported.

## 1. Training sanity

### Input and preprocessing

What the network receives, at training and at inference: **uint8, values 0 to
255, shape (64, 96, 3) = (height, width, channels), RGB order.** KITTI's left
camera is one grey channel (1226x370 or 1241x376); PIL `convert("RGB")` copies
it into three equal channels. The whole frame is resized to 96x64 with PIL
bilinear, with no crop, so the wide KITTI frame is squeezed horizontally (the
same at training and at inference).

| Check | Result | Evidence |
|---|---|---|
| Same array in every inference path | PASS | 551 frames of sequence 06: the array reaching `predict()` in `train_gate.py`'s evaluation, in `mapped_eval.py` (`AkidaGate`) and in `hil_run.py` on the software backend is byte-identical. With a simulated device on the board path, also identical. |
| Board path on a real device | NOT TESTABLE HERE | The board path is the same Python code up to `model.predict()`. What the driver does with the array is untested. Check on the board: `board against software` in `hil_run.py`. |
| Training array against inference array | DIFFERENT BY DESIGN | `gate.py`'s recipe resizes the keyframe to 144x96 with PIL, then `augment()` takes a random crop (60 to 100% of the frame) and resizes it to 96x64 with TensorFlow (bilinear). So training resizes twice and inference once. For a full-frame crop the two arrays differ by 1.74 grey levels on average (95th percentile 7, of 255). The network never sees the exact inference array in training, and still recognises it (own-keyframe accuracy below). Not changed: it is the recipe behind the draft's numbers. |
| Normalization exactly once | PASS | One `Rescaling(1/255)` layer after the uint8 input of the Keras model. `augment()` returns uint8. No host code scales by 255. After conversion the scale is inside the Akida input layer: the Akida model accepts the uint8 array and **refuses** a float array in 0..1 (`Unsupported input type float32`). Keras 4-bit and Akida agree on the same uint8 arrays (correlation 0.997 to 0.999), which they could not with a missing or doubled scale. |
| One interpolation method | PASS | Every PIL resize in the repo is `Image.BILINEAR` (`gatelib.py`, `gate.py`, `on_chip.py`, `other_gates.py`, `salad_measure.py`); `augment()` uses `crop_and_resize`, bilinear. PIL's bilinear averages when shrinking, TensorFlow's does not; that is the 1.74 grey levels above. |
| Width and height not swapped | PASS | `to_input` returns (64, 96, 3); left/right and top/bottom of a test image stay where they are; the model's `input_shape` is (64, 96, 3); a 96-high, 64-wide array is refused (`Input shape must be (N,64,96,3)`). |

One more thing by design of `gate.py`: the quantizer is calibrated on the
centre 96x64 crop of the 144x96 keyframes (two thirds of the view), not on the
full-frame view used at inference.

### Labels and data

| Check | Result | Evidence |
|---|---|---|
| Keyframe to class index | PASS | Class i is trained on keyframe file i (frame numbers increasing) on 00, 05, 06. For every known query frame the true class is a keyframe at most 4.84 / 5.00 / 4.47 m away and at least 2044 / 736 / 809 frames apart. |
| Soft labels do not wrap | PASS | 314, 185, 106 classes: row i peaks at i; the first and last rows have 3 non-zero entries (0.571, 0.286, 0.143), middle rows 5; no weight at the other end of the list. |
| Augmentation only in training | PASS | `augment()` is only called from `gate.py`'s `dataset()`, which only `fit()` uses. Every evaluation path loads frames with `gatelib.load_inputs`. Scoring the same frames twice gives identical scores. |
| Augmented samples | LOOK | `runs/verify/augmented_samples_kitti_<seq>.png`: first column is the inference view, the next six are training samples. They are the same scenes, cropped and re-lit. Many are much darker than any KITTI query frame (gain 0.25 to 1.3, gamma 0.6 to 1.6: the recipe was made for GardensPoint's night traverse). |

### Learning behaviour

All nine reported gates were trained again with `train_gate.py`, which now also
writes the loss per epoch, the accuracy on the keyframes and the layer activity.
**Every re-run produced a `gate.fbz` that is byte-identical to the reported
one**, so the curves below belong to the reported models. The seed-0 model of
sequence 06 was also retrained in the clean clone with a fresh environment:
identical again.

| Check | Result | Evidence |
|---|---|---|
| Loss goes down, no NaN | PASS | Float stage: 4.2-4.3 -> 1.79 (00), 3.6 -> 1.70-1.71 (05), 2.9-3.0 -> 1.61-1.62 (06). All finite. Plot: `runs/verify/training_loss.png`. The batches are augmented and the labels are soft, so the loss cannot reach 0. |
| Jump when quantization starts | SMALL | First quantization-aware epoch is 1.09 to 1.20 times the last float epoch. It then goes down in every run but stays 3 to 7% above the float loss. No run was flagged. |
| Network recognises its own keyframes | PASS | Un-augmented keyframes as seen at inference, exact class / within 2 classes. Float: 0.84-0.92 / 0.97-1.00. Keras 4-bit: 0.73-0.89 / 0.97-1.00. Akida: 0.73-0.89 / 0.96-1.00. "Exact" is below 1 because each label is shared with the +-2 neighbours. |
| Keras 4-bit against Akida | PASS, with a note | Output correlation 0.9973 to 0.9985 in all nine runs. **Top-1 agreement is only 0.82 to 0.89**: on 11 to 18% of the query frames the two pick a different keyframe. At the level of the gate it does not matter (largest AUROC difference 0.004, largest false-wake difference 0.033), but Recall@1 of the Akida model is not exactly that of the Keras model. |
| `per_tensor_activations=True` in every run | PASS | Hard-coded in `train_gate.py`; read back from the quantized model: every activation quantizer is `per-tensor`. |
| Dead or saturated layers | PASS | Share of zero activations per layer 0.46 to 0.67; share at the largest value (15) at most 0.006; no channel is always zero in any layer of any run. |
| Seeds change the result, re-runs do not | PASS | Three seeds give three different model files per sequence (draft AUROC 0.88/0.86/0.90, 0.89/0.90/0.92, 0.93/0.94/0.91). The same seed gives the same file, here and in the clean clone. |
| Pretrained gate reproducible | **FAIL** | See finding 1. |

Full tables per run: `runs/verify/training_checks.md`.

## 2. The gate logic on the host

| Check | Result | Evidence |
|---|---|---|
| 5-frame mean is causal | PASS | The streaming `CausalMean` equals `evalproto.smooth` and `gate.py`'s `smooth` on 300 values. Changing frames 150 onwards leaves the first 150 means unchanged. |
| First four frames | - | The mean of the frames so far (1, 2, 3, 4 values). No padding, no delay. |
| Buffer resets per run | PASS | `hil_run.py` creates one `CausalMean` per process and a new one starts empty. `mapped_eval.py` smooths each gate's score array separately. There is no module-level score state. |
| Score is the largest raw output, no softmax | PASS | No softmax call in any script. The Keras output layer is linear and the loss uses `from_logits`. The last Akida layer has its activation off in all nine saved gates, and `predict()` returns its potentials. `train_gate.py`, `gatelib.AkidaGate` and `hil_run.py` all take `.max()` of `predict()`; the board path uses the same line. |
| Firing direction (LOW fires) | PASS | `triggers.decide`, `evalproto.fire_rates` and `hil_run.py` agree frame by frame on sequence 06: 192 frames at or below the threshold, 192 `new_or_changed` wakes. `energy_report.py` does no thresholding; it reads the counts from `results.json`. |
| Calibrated threshold only from the calibration part | PASS | Replacing every score and label after frame 165 leaves the threshold at 6.1737. Shifting the first 165 scores by 1 shifts it by 1. The rates were then mixed with the calibration frames in `hil_run.py`'s output: finding 2. |
| Distance trigger resets, one reason per wake | PASS | Sequence 06: 195 wakes, each with exactly one reason; 356 quiet frames with none; the hook is called 195 times. Each `relocalize` wake comes after 200 m (trigger 200 m), then the count restarts. |
| Latency in separate parts | FIXED | Finding 4. On this CPU, software backend: read 3.8, resize 1.8, `predict()` 2.4, host logic 0.05 ms per frame. |

Two behaviours to know, not errors:

- A `new_or_changed` wake does not reset the distance trigger. Only a `relocalize` wake does (mapping a new place is not a pose correction).
- The calibration part is the first 30% of all query frames. On KITTI about 100 of those are excluded frames, so the threshold rests on 68 (sequence 06) to about 580 (sequence 00) labelled frames.

## 3. Ready to clone and run

Done in a new directory: `git clone`, `bash setup_env.sh` (fresh Python 3.11
environment), then the README's KITTI steps in order.

| README step | Result | Note |
|---|---|---|
| 1 `setup_env.sh` | PASS | 2 min 42 s. `all checks passed`. |
| 2 `prep_kitti.py` | PASS | 1101 frames in 1 min 52 s. |
| 4 `fit_check.py` | PASS | Same processor counts as the README. |
| 5 `check_labels.py` | **FAILED as written** | Finding 6. `--seq 06`: `LEAKAGE TEST: PASS`. |
| 6 `train_gate.py` (seed 0, sequence 06) | PASS | 5 min 53 s. `gate.fbz` byte-identical to the one in the repo. |
| 7 `gate_pretrained.py` | RUNS, numbers differ | Finding 1. Needs `data.brainchip.com`. |
| 8 `mapped_eval.py`, `change_experiment.py` | PASS | Akida, SAD, HOG and VPRTempo-style rows identical to the reported tables. Pretrained rows differ (finding 1). No SALAD row (finding 6). |
| 9 `hil_run.py` dry run, sequence 06 | PASS | Threshold 6.1737, 192 + 3 wakes, 142 of 184 events, false-wake rate 0.093, AUROC 0.93: identical to the reported run. |

Paths and files:

- No script contains an absolute path. Everything is resolved from the script's folder.
- The models the board commands use are in the repo: `runs/v2/kitti_<seq>/seed<k>/gate.fbz` (nine files) and `runs/v2/dry_kitti_06/results.json` for `--threshold-from`.
- Not in the repo, with the command that makes them: KITTI frames (`prep_kitti.py`), pretrained models `gate_edge.fbz` (README step 7), SALAD descriptors (README step 11).

### Code that only runs with the board

| Where | What it does | Tested with a simulated device | Still untested |
|---|---|---|---|
| `gatelib.Gate.__init__`: `akida.devices()` | Finds the board | No board -> `error:` line. A returned device object is taken. | That the driver exposes the board and `akida.devices()` lists it. |
| `gatelib.Gate.__init__`: `soc.power_measurement_enabled = True` | Turns the power meter on | `soc` missing, or enabling fails -> `note:`, run continues, energy "not measured". | The real meter. |
| `gatelib.Gate.__init__`: `model.map(device, mode)` | Maps the model to the chip | A failed mapping -> `error: the model could not be mapped ... MapMode.AllNps: <reason>`. | That the gate maps on the real chip in `AllNps` and in `Minimal`. On the AKD1000 device model: 77 and 4 processors. |
| `gatelib.Gate.potentials` | `predict()` on the chip | The host passes the same uint8 array as on the software backend. | Inference on hardware, and that its outputs equal the software backend's. |
| `gatelib.Gate.board_stats` | `statistics.fps`, `.energy`, `.powers`, `power_meter.floor` | A meter without a reading -> no energy keys, a reason in `power_meter`. | The values, their units, and that the energy includes the floor power. The attribute names exist in akida 2.19.3 (`PowerMeter.floor/events`, `PowerEvent.ts/power`, `statistics.energy/fps/powers`). |
| `gatelib.Gate.power_events` | Reads `power_meter.events()` | Returns an empty list when the meter is missing. | Real events. |
| `hil_run.py`, board block | Board-against-software agreement, 5 batch repeats for the power meter | Runs to the end; arithmetic checked by hand in the earlier pass with made-up inputs. | Everything measured. |
| `check_board.py` | Lists devices, reads the floor power | No board -> message, exit code 1. | With a board. |
| `add_keyframe.py`: `model.map` then `model.fit` | Learns one keyframe on the chip | No board with `--backend board` -> `error:` line. Software path works. | On-chip learning, and whether the saved file keeps what the chip learned. |
| `on_chip.py` (first round, unchanged) | Maps, predicts, prints statistics | Not touched. Without GardensPoint images: `FileNotFoundError`. Without a board: `No Akida device found.` | All of it. It assumes a power meter. |

Mapping mode: `board: map_mode` in `config.yaml`, default `AllNps`. It is
Akida's own default and what `on_chip.py` uses, so the two scripts are
comparable. `Minimal` (4 processors) is the mode behind the "4 of 78" statement.
Which uses less energy is unknown; the pre-flight checklist runs both.

Pre-flight checklist: README, step 10.
