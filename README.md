# A spiking wake-up gate for visual place recognition on the Akida AKD1000

## Start here

**What this repository is for right now:** a pipeline that is ready to be run
on an AKD1000 board, on three datasets, with the protocols of the last round
of tests. Everything below ran on the Akida **software backend** and
reproduces from a clean clone. **Nothing has run on a board or a GPU yet.**

### The three tests

| Dataset | Protocol that counts (the last one tested) | Models | Software result | Board run |
|---|---|---|---|---|
| **GardensPoint Walking** | Keyframes from `day_left`, folds A and B (100 keyframes each), query `day_right`, gate fires on a low score | `draft_reference/gate_A.fbz`, `gate_B.fbz` | These two gates: AUROC 0.93 (fold A), 0.88 (fold B). Gate trained here, 3 seeds: 0.93, 0.85 | **Yes**: `gardens_A`, `gardens_B` |
| **COLD-Freiburg** | Second protocol: every light condition in training, two splits of the rooms (A, B), setting `all`, held-out run `seq1_cloudy3` | `runs/v2/cold2_A_all/seed0/gate.fbz`, `runs/v2/cold2_B_all/seed0/gate.fbz` | These two gates on `seq1_cloudy3`: AUROC 0.99 (split A), 0.90 (split B). 3 seeds, three held-out runs pooled: 0.97, 0.85 | **Yes**: `cold2_A`, `cold2_B` |
| **St Lucia** | Several views per keyframe: all four traverses of 10 September 2009 in training, parts of each held out, splits A and B | `runs/v3/stlucia_mv_{A,B}/seed{0,1,2}/gate.fbz` | All traverses pooled, mean of 3 seeds: AUROC 0.92 on both splits. The board gate (split A, seed 0) on the 08:45 traverse: 0.80 | **Yes**, one gate: `stlucia_mv_A` (split A, seed 0, query 08:45). Split B and the other seeds: software only |

So the one board command runs **five** gates: two of GardensPoint, two of
COLD and one of St Lucia.

The St Lucia board gate is the weakest of the 12 seed-and-traverse cases of
split A: on the 08:45 traverse the three seeds give 0.80, 0.90 and 0.92, and
with the oracle threshold seed 0 wakes on 71% of the frames (false-wake rate
0.64). It was fixed as "split A, seed 0" and the 08:45 traverse is the
protocol's own default query; neither was picked by its result.

These are the numbers the board runs should reproduce. They do not show
that the gate beats the simple baselines given the same images. By the
interval rule of this file it is above HOG in none of these three tests. It
is above SAD on COLD split A (pooled) and in one St Lucia traverse. On COLD
split B, pooled over the held-out runs, it is below both SAD and HOG (0.85
against 0.98). "Current numbers" below has every comparison.

### The models are already in the repository

Nothing has to be trained. Each model trained here sits next to a
`train_report.json` (protocol, seed, keyframes, training steps); the two
GardensPoint board gates are the saved models of the first draft
(`draft_reference/results.json`). Each board gate has a stored
software dry run whose `results.json` records the SHA-256 of the model it was
made with. `hil_run.py` refuses a threshold from another model or protocol.

| Model file | Test it belongs to | Outputs (keyframes) | Used for | Threshold for the board from | SHA-256, first 12 |
|---|---|---|---|---|---|
| `draft_reference/gate_A.fbz` | GardensPoint, fold A, query `day_right` | 100 | board run `gardens_A` | `runs/v2/dry_gardens_A/results.json` | `3a7c15fa704f` |
| `draft_reference/gate_B.fbz` | GardensPoint, fold B, query `day_right` | 100 | board run `gardens_B` | `runs/v2/dry_gardens_B/results.json` | `5f34b5d00c1b` |
| `runs/v2/cold2_A_all/seed0/gate.fbz` | COLD second protocol, split A, setting `all`, query `seq1_cloudy3` | 119 | board run `cold2_A` | `runs/v3/dry_cold2_A/results.json` | `19be52960f16` |
| `runs/v2/cold2_B_all/seed0/gate.fbz` | COLD second protocol, split B, setting `all`, query `seq1_cloudy3` | 117 | board run `cold2_B` | `runs/v3/dry_cold2_B/results.json` | `b408d7a1c249` |
| `runs/v3/stlucia_mv_A/seed0/gate.fbz` | St Lucia several views, split A, query traverse `100909_0845` | 437 | board run `stlucia_mv_A` | `runs/v3/dry_stlucia_mv_A/results.json` | `ad8daccc4706` |
| `runs/v3/stlucia_mv_A/seed{1,2}/gate.fbz` | St Lucia several views, split A | 437 | software table only | none (no board run) | `95a9a7176357`, `893caa860015` (seeds 1, 2) |
| `runs/v3/stlucia_mv_B/seed{0,1,2}/gate.fbz` | St Lucia several views, split B | 436 | software table only | none (no board run) | `593ad007c78a`, `ae8f586f4342`, `b74c221ee26b` (seeds 0, 1, 2) |

The other models in `runs/` belong to the full result tables (other seeds and
settings of the same tests, and the older tests listed at the end of this
section). `HANDOFF.md`, section 6, lists them all.

### Run it

```bash
bash setup_env.sh                 # Python 3.11 environment from requirements.lock.txt, 1 to 2 minutes
bash get_data.sh                  # GardensPoint, COLD, St Lucia into data/: about 22 minutes, 690 MB
bash confirm_setup.sh tables      # software backend: must end with SETUP CONFIRMED, about 20 minutes
bash run_board_all.sh             # with the AKD1000 connected: the five board runs and their energy reports
```

`confirm_setup.sh tables` runs the five board gates through `hil_run.py`
against the stored scores (five times `MATCH`) and makes the result tables of
the three datasets again (each must come out `SAME`). Do not touch the board
before it passes. `HANDOFF.md` has every step with its expected numbers;
`BOARD_CHECKLIST.md` has the board steps and what to check when one fails.
The board code has only run against a simulated device.

### Kept in the repository, not part of these tests

KITTI, the first COLD protocol, St Lucia with one view per keyframe, the
draft framing (fire on a high score), the synthetic change and perturbation
experiments, the pretrained gate. Their tables are below and are not changed.

## What the gate does

A robot works in a facility that is already mapped. The map is a set of stored
keyframes. A small network on the Akida AKD1000 looks at every camera frame and
gives a score: high when the view looks like a stored keyframe, low when it does
not. The heavy place descriptor (SALAD, a DINOv2 transformer on a GPU) only runs
when there is a reason to run it.

```
camera -> 96x64 frame -> Akida network -> largest output -> 5-frame mean -> LOW?  -> wake: new_or_changed
            host            AKD1000            host             host       else, drift trigger active? -> wake: relocalize
```

Two decisions, made by two different parts:

1. **Novelty or change: the gate.** It fires on a LOW score. A low score means a
   new location, or a known location that has changed. It stays quiet on known,
   unchanged locations.
2. **Relocalization: the host.** The host keeps a trigger: distance travelled
   since the last correction (`relocalize: distance_m` in `config.yaml`, 200 m).
   When the trigger is active, the descriptor runs on the next frame where the
   gate says "known", and the trigger resets. The trigger is pluggable
   (`triggers.py`): a pose-uncertainty or a timer trigger can replace it.

Every wake in the log carries its reason: `new_or_changed` or `relocalize`.

The four cases:

| Location | Pose | What happens |
|---|---|---|
| Known, unchanged | Trusted | Nothing runs. |
| Known, unchanged | Drift trigger active | Wake for loop closure (`relocalize`). |
| New | Any | Wake to map it (`new_or_changed`). |
| Known, but changed | Any | Wake to update the map (`new_or_changed`). |

The draft framed the gate the other way round (fire on a HIGH score, to catch
revisits). The network, the scores and the draft's results are the same. Only
the side of the threshold that fires has changed. Tables in the old framing are
kept and labelled **draft framing**.

Words used everywhere here: **keyframes** (what the map stores), **gate** (the
small network plus the threshold), **wake** (the descriptor is called),
**known** / **new** (a frame taken where a keyframe is / is not stored),
**revisit** (the draft's word for a known frame).

**What is synthetic.** Neither dataset has locations that changed between two
visits. The "known location that changed" case is tested only with pasted
patches (`change_experiment.py`). Every number from it is labelled synthetic.
Everything else uses real images.

## Status in one table

Continuing this work on another computer: start with `HANDOFF.md`.

Nothing has been measured on the physical board or on a GPU. Every number in
this file comes from the Akida **software backend** on a CPU.

| Item | Status |
|---|---|
| Draft's numbers (GardensPoint) | The draft's **saved models** give the draft's numbers on the downloaded images: 16 of 16 cells, `REPRODUCED`. **Retraining** with `gate.py` here does not: 8 of 32 cells, largest difference 0.17. See step 3. |
| GardensPoint, mapped framing | Run on the software backend: keyframes `day_left`, query `day_right` and `night_right` (the hard case), 3 seeds, bootstrap intervals, oracle threshold. Numbers below. |
| GardensPoint day on the board | Ready: software dry run done for folds A and B with the draft's saved models and an **oracle** threshold (step 9); board commands in step 10, rows 4a to 4c. On the board: untested. |
| St Lucia (real change: same route at other times of day) | Run on the software backend: map 08:45, queries 10:00, 12:10 and 14:10 of the same day, first 4 km, labels from GPS, 3 seeds, bootstrap intervals, oracle threshold, SALAD 126x126 on a CPU. Numbers below. Other days and the rest of the route: not run. |
| COLD (several real views per keyframe, held-out light) | Run on the software backend: 119 keyframes, the gate trained with 1, 2 and all (6 runs) views per keyframe, 3 seeds each, tested on four sunny runs never used for training or tuning, SAD and HOG with the same images, leakage test passes. More views did not make the gate better than SAD or HOG. Numbers below. |
| COLD, second protocol (every light in training, two splits of the rooms, extended path, class "not in the map") | Run on the software backend: 18 models (2 splits, 3 settings, 3 seeds), steps scaled with the number of images, tested on one held-out run per condition and on two runs of the extended path, SAD and HOG with the same images. All models map on the AKD1000 device model. The network is not better than HOG. Numbers below. |
| St Lucia, several views per keyframe (all four traverses in training, parts of each held out) | Run once on the software backend: two splits, 3 seeds each, SAD and HOG with the same training views. Pooled AUROC: network 0.92 and 0.92, SAD 0.84 and 0.84, HOG 0.85 and 0.89; intervals overlap. Numbers below. |
| Time per frame against the number of keyframes | Run on a CPU for 100, 1,000 and 10,000 keyframes: SAD, HOG and the gate's forward pass on the software backend. Numbers below. |
| Board in one command | Ready, not run on hardware: `bash run_board_all.sh` (GardensPoint folds A and B, COLD second protocol splits A and B, St Lucia several views split A). The five gates map and their software runs match the stored results. See `BOARD_CHECKLIST.md`. |
| `RESULTS_SUMMARY.md` | One table per dataset, each number marked software backend or board; board numbers say "not measured". |
| Graded perturbation on KITTI | Run on 05 and 06. **Not run on 00** (stopped after 4 of 26 conditions to save time). |
| `gate.py`, `on_chip.py`, `fit_check.py` (first round) | Unchanged. |
| KITTI 00 / 05 / 06, mapped framing | Run on the software backend with corrected labels, 3 seeds, bootstrap intervals, calibrated threshold. Numbers below. |
| Synthetic change experiment | Run on KITTI 00, 05, 06. |
| Hardware-in-the-loop script | Dry run on the software backend: passed on KITTI 00, 05, 06. Board path: untested. |
| Pretrained backbone + on-chip learning | Software backend, 224x224 on 00, 05, 06 and 160x160 on 06. On the board: untested. |
| SALAD on the GPU | Script run on a CPU with the real weights. **Energy not measured**: no GPU here. |
| Energy per detected event, utility criterion | Code written and checked by hand on made-up inputs. **No real value**: needs the board and the GPU. |

## Files

| File | What it is |
|---|---|
| `gate.py`, `on_chip.py`, `fit_check.py` | First round, unchanged. |
| `draft_reference/` | Models, results and figure of the first round. Reference only, never overwritten. |
| `config.yaml` | Input size, 5-frame mean, framing (90% detected, 30% calibration part), relocalization trigger, KITTI protocol, board mapping mode. |
| `gatelib.py` | Shared module: config, frame sources, protocols and labels, the model on board or software backend. |
| `evalproto.py` | The evaluation protocol, both framings. Used by every gate. |
| `triggers.py` | The host's relocalization trigger and the wake decision with its reason. |
| `hil_run.py` | The hardware-in-the-loop run. One command, board or software backend. |
| `hooks.py` | Descriptor hook called on each wake. The stub only counts calls. |
| `train_gate.py` | Trains the gate on another dataset with the recipe of `gate.py` (its functions are loaded from that file, not copied). `--seed`. |
| `other_gates.py` | SAD baseline, VPRTempo-style network, low-resolution descriptor distance. CPU time per frame. |
| `mapped_eval.py` | All gates and seeds on one KITTI sequence, both framings, corrected labels next to the first labels. |
| `change_experiment.py` | The synthetic change experiment. |
| `perturb_experiment.py` | Graded perturbation on KITTI: brightness, contrast, horizontal and vertical shift of every query frame, AUROC against strength. |
| `gardens_eval.py` | All gates on GardensPoint in the mapped framing: keyframes `day_left`, query `day_right` and `night_right` (the hard case). |
| `get_stlucia.sh` | Downloads St Lucia one traverse at a time, keeps the reduced frames and the GPS file, deletes the video. |
| `prep_stlucia.py` | St Lucia: one video and one GPS file per traverse to frames with positions; `--check` gives label counts and contact sheets. |
| `stlucia_eval.py` | All gates on St Lucia in the mapped framing, one table per fold, query traverses in columns. |
| `run_stlucia.sh` | The St Lucia commands in order. |
| `get_cold.sh` | Downloads the ten COLD-Freiburg runs as streams and keeps the reduced forward-camera images with their poses. |
| `prep_cold.py` | COLD: one archive stream to frames and poses; `--check` gives the views per keyframe, the label counts, the leakage test and the contact sheets (`cold_check.py`). |
| `cold_eval.py` | COLD: the gate trained with 1, 2 and all views per keyframe against SAD and HOG with the same images, on the held-out runs. |
| `run_cold.sh` | The COLD commands in order. |
| `cold2_check.py` | COLD, second protocol: label counts per split, leakage test, floor plans and contact sheets. |
| `cold2_eval.py` | COLD, second protocol: the three settings against SAD and HOG on the held-out runs and on the extended path, per split. |
| `run_cold2.sh` | The commands of the second COLD protocol in order. |
| `stlucia_mv_check.py` | St Lucia with several views per keyframe: segments, label counts, leakage test, route map and contact sheets. |
| `stlucia_mv_eval.py` | St Lucia with several views per keyframe: the gate against SAD and HOG with the same training views, per traverse and pooled. |
| `run_stlucia_mv.sh` | The St Lucia multi-view commands in order. |
| `scaling_timing.py` | Time per frame of SAD, HOG and the gate's forward pass for 100, 1,000 and 10,000 keyframes. |
| `board_runs.py` | The five gates that go on the board: check that they map, run them in software against the stored results, run them on the board. |
| `compare_board.py` | Board run against its software dry run, frame by frame: correlation and largest difference of the raw scores. |
| `run_board_all.sh` | Everything that needs the board, in one command. |
| `BOARD_CHECKLIST.md` | Commands, runtime, expected files and what to check when a step fails, for the board and for the GPU. |
| `HANDOFF.md` | For whoever continues on another computer: what is done, what is left, environment, data, models, how to confirm the setup. |
| `requirements.lock.txt` | Every package with its exact version (Python 3.11, Linux x86_64). `requirements.txt` has the top-level pins only. |
| `get_data.sh` | Downloads GardensPoint, COLD and St Lucia into `data/`. |
| `check_data.py` | Confirms that every data folder is there with its number of frames. |
| `confirm_setup.sh` | Confirms that this machine gives the stored software-backend numbers: self-test, the five board gates, and on request the result tables again. |
| `make_summary.py` | Writes `RESULTS_SUMMARY.md` from the stored result files. |
| `RESULTS_SUMMARY.md` | One table per dataset; each number marked software backend or board; "not measured" where there is none. |
| `run_gardens.sh` | The GardensPoint commands in order: reproduction check, three seeds per fold, pretrained repeats, `gardens_eval.py`. |
| `check_labels.py` | Counts, leakage test and contact sheets for the KITTI labels. |
| `gate_pretrained.py` | Second configuration: frozen pretrained AkidaNet and an on-chip learning last layer. `--size 224` or `160`. |
| `add_keyframe.py` | Adds one keyframe from a single image, on the device if present. |
| `salad_measure.py` | Runs the real SALAD descriptor on the GPU and records energy and time per frame. |
| `energy_report.py` | Energy per detected event and the utility criterion, from the board run and the GPU run. |
| `compare_gates.py` | Draft-framing table from score files (first round of this work). |
| `check_reproduction.py` | Compares a run with the draft's numbers. |
| `check_board.py` | Lists Akida devices and reads the power meter. |
| `prep_kitti.py` | Downloads KITTI frames and poses with partial requests. |
| `selftest.py` | Checks that need no data and no board. |
| `verify_pipeline.py` | Checks of the input path, the labels, the host logic and the board error messages on KITTI. No training. |
| `verify_training.py` | Training sanity from re-runs of `train_gate.py`: loss, accuracy on the keyframes, layer activity, Akida against Keras. |
| `VERIFICATION.md` | What was verified, how, and what is still untested. |
| `runs/v1/` | Results of the first version of this work (first labels, one training run, draft framing). Kept, not updated. |
| `runs/v2/` | Current results. |
| `runs/label_check/` | Contact sheets of the labels. |
| `runs/verify/` | Outputs of the verification pass. |

`data/` and `.venv/` are not committed.

## The evaluation protocol

Every gate gives one score per query frame (higher means "looks like a stored
keyframe"). The gate fires when the 5-frame mean of the score is at or below the
threshold.

- **Positive**: the gate should fire (new location, or changed location).
- **Negative**: known, unchanged location.
- **False wake**: a known, unchanged frame on which the gate fires.
- **Miss**: a new or changed frame on which it does not.

Three primary metrics:

1. **AUROC** of new-or-changed against known.
2. **False-wake rate when 90% of the events are detected.**
3. **Energy per detected event** = (gate energy on all frames + descriptor energy on woken frames) / events detected.

Utility criterion, unchanged from the draft: with `Eg` the gate's energy per
frame, `Ed` the descriptor's and `w` the fraction of frames with a wake, the
gate saves energy when `Eg < (1 - w) * Ed`.

**The AUROC is the same number in both framings.** Flipping which class is
positive and which side of the threshold fires gives the same ranking problem.
`selftest.py` (check 4b) compares the two on 200 random cases and they agree to
1e-12. So every draft AUROC is also the AUROC of new against known. The
false-wake rate is **not** the same: the draft fixed 90% of revisits caught, the
new framing fixes 90% of new frames detected. These are two different points on
the same curve.

**Wake fraction.** KITTI's query halves are 40 to 80% new, which a mapped
facility is not. So `w` is reported for a stream in which a share `p_new` of the
frames is new: `w = p_new * TPR + (1 - p_new) * FPR` at the 90%-detected point,
for `p_new` = 0.5, 0.2, 0.1, 0.05, 0.01. Relocalization wakes come on top and
are reported separately.

**Two thresholds.**

- *Oracle*: set on the same frames it is scored on, to detect exactly 90%. It cannot be known in advance. Every "at 90% detected" column is this one.
- *Calibrated*: chosen on the first 30% of the query frames to detect 90% there, then applied to the other 70%. This is what a run can really use. `hil_run.py` uses this one.

**Intervals.** 95% block-bootstrap interval of the AUROC (blocks of 20 frames,
1000 resamples). Gates with random training (Akida gate, VPRTempo-style) are
trained with 3 seeds; the table gives mean (min-max) and the envelope of the
three intervals. One gate is called better than another only when their
intervals do not overlap.

## KITTI labels: what was checked and corrected

Protocol (`config.yaml`): keyframes come from the first half of the drive, one
every 5 m. The second half is the query. A query frame is **known** if a stored
keyframe is within 5 m and more than 100 frames away in time.

Three checks on the first version of the labels (`python check_labels.py`):

1. **Boundary frames.** A query frame within 5 m of a keyframe but fewer than 100 frames from it is the robot still standing next to where the map ended. These must be excluded, not counted as new. The first version already excluded them. Verified: 4 such frames on 00, none on 05 and 06.
2. **Leakage.** No query image is a keyframe or a training image in either version. But the first version **failed** the 100-frame rule: the first ~100 query frames follow directly after the last keyframes (00: 92 evaluated frames within 100 frames of a keyframe, 05: 98, 06: 97). On 05 these had even been labelled known, because the keyframe 5 m away was not their temporal neighbour. Corrected: every query frame within 100 frames of any keyframe is excluded ("guard"). The test now passes on all three sequences (0 shared images, smallest gap 101 frames).
3. **Label sanity.** `runs/label_check/kitti_<seq>_labels.png`: 10 "known" frames next to their matched keyframe, 10 "new" frames next to the nearest keyframe. The known pairs show the same locations. Two weak points on 06: frame 830 (5.5 m, new) and 831 (4.2 m, known) look the same, because 5 m is a hard line; and frame 1100 is known at 4.5 m while the car is turning, so the view differs. `kitti: ignore_band_m` can exclude new frames closer than a given distance. With a 15 m band the AUROC of the four small gates moves by at most 0.014 (largest: VPRTempo-style on 05, 0.663 to 0.677), so the tables below keep the band at 0.

| Sequence | Keyframes | Query frames | Known | New | Excluded (boundary + guard) | First version: known / new / excluded |
|---|---|---|---|---|---|---|
| 00 | 314 | 2271 | 614 | 1561 | 96 (4 + 92) | 614 / 1653 / 4 |
| 05 | 185 | 1381 | 259 | 1024 | 98 (0 + 98) | 357 / 1024 / 0 |
| 06 | 106 | 551 | 270 | 184 | 97 (0 + 97) | 270 / 281 / 0 |

## Current numbers

### GardensPoint Walking, the draft's numbers (draft framing, first round)

From `draft_reference/results.json`. Folds A / B. The "Akida model" and "SAD
baseline" rows were re-computed here from the draft's saved models and are the
same at 2 decimals. Retraining gives other numbers: see step 3.

day_right query

| Model | Recall@1 within 2 | AUROC single frame | AUROC 5-frame mean | False wakes at 90% of revisits |
|---|---|---|---|---|
| Floating point | 0.79 / 0.78 | 0.90 / 0.82 | 0.96 / 0.88 | 0.07 / 0.43 |
| Keras 4-bit | 0.78 / 0.75 | 0.85 / 0.79 | 0.93 / 0.87 | 0.21 / 0.48 |
| Akida model | 0.79 / 0.75 | 0.85 / 0.80 | 0.93 / 0.88 | 0.19 / 0.46 |
| SAD baseline | 0.55 / 0.52 | 0.69 / 0.83 | 0.78 / 0.89 | 0.77 / 0.49 |

night_right query

| Model | Recall@1 within 2 | AUROC single frame | AUROC 5-frame mean | False wakes at 90% of revisits |
|---|---|---|---|---|
| Akida model | 0.08 / 0.08 | 0.66 / 0.47 | 0.68 / 0.43 | 0.86 / 1.00 |
| SAD baseline | 0.18 / 0.07 | 0.46 / 0.51 | 0.46 / 0.54 | 0.95 / 0.97 |

The AUROC columns hold in the new framing too. The false-wake columns do not
(see above); the new-framing values are in the next section.

### GardensPoint Walking, mapped framing: same route from the other side of the path

Keyframes from `day_left`, query `day_right`: the same 200 locations seen from
the other side of the path, at the same time of day. Each fold holds 100
locations as keyframes (A: 0-99, B: 100-199); the query is the whole traverse,
so 100 frames are known and 100 are new. Software backend, oracle threshold,
5-frame mean. Full tables: `runs/v2/gardens/day_right_mapped.md` and
`night_right_mapped.md`. Command: `bash run_gardens.sh` (about 45 minutes).

Cells: fold A / fold B. A value with a range is the mean over seeds or repeats
(min-max). The interval is the block-bootstrap 95% interval of the AUROC, and
for several runs the envelope. **Each fold has 200 frames, so the bootstrap has
only 10 blocks: the intervals are wide and coarse.**

`day_right` (same location, looks somewhat different)

| Gate | Runs | AUROC, A / B | 95% interval, A / B | False wakes at 90% detected, A / B | Recall@1 within 2, A / B |
|---|---|---|---|---|---|
| Akida, trained from scratch | 3 seeds | 0.93 (0.91-0.95) / 0.85 (0.81-0.89) | 0.80-0.99 / 0.58-1.00 | 0.13 (0.08-0.18) / 0.26 (0.20-0.29) | 0.84 / 0.69 (0.61-0.74) |
| Akida, the draft's saved model | 1 | 0.93 / 0.88 | 0.87-0.98 / 0.66-1.00 | 0.25 / 0.22 | 0.79 / 0.75 |
| SAD | 1 | 0.78 / 0.89 | 0.56-0.97 / 0.74-0.98 | 0.44 / 0.24 | 0.55 / 0.52 |
| HOG | 1 | 0.80 / 0.82 | 0.58-0.96 / 0.61-0.98 | 0.52 / 0.41 | 0.73 / 0.47 |
| VPRTempo-style | 3 seeds | 0.66 (0.60-0.72) / 0.37 (0.21-0.53) | 0.34-0.91 / 0.05-0.69 | 0.64 / 0.95 | 0.18 / 0.17 |
| Pretrained 224x224 | 3 repeats | 0.91 (0.91-0.92) / 0.84 (0.84-0.84) | 0.74-1.00 / 0.67-0.97 | 0.18 / 0.35 | 0.74 / 0.51 |

`night_right` (**the hard case**: a night query against day keyframes)

| Gate | Runs | AUROC, A / B | 95% interval, A / B | False wakes at 90% detected, A / B | Recall@1 within 2, A / B |
|---|---|---|---|---|---|
| Akida, trained from scratch | 3 seeds | 0.67 (0.60-0.71) / 0.45 (0.37-0.54) | 0.40-0.93 / 0.23-0.77 | 0.63 (0.51-0.70) / 0.93 (0.86-1.00) | 0.08 / 0.09 |
| Akida, the draft's saved model | 1 | 0.68 / 0.43 | 0.46-0.89 / 0.21-0.66 | 0.57 / 0.86 | 0.08 / 0.08 |
| SAD | 1 | 0.46 / 0.54 | 0.31-0.61 / 0.33-0.78 | 0.91 / 1.00 | 0.18 / 0.07 |
| HOG | 1 | 0.57 / 0.53 | 0.27-0.85 / 0.29-0.76 | 0.83 / 0.79 | 0.24 / 0.14 |
| VPRTempo-style | 3 seeds | 0.59 (0.50-0.63) / 0.53 (0.45-0.57) | 0.33-0.87 / 0.33-0.75 | 0.94 / 0.93 | 0.10 / 0.06 |
| Pretrained 224x224 | 3 repeats | 0.73 (0.73-0.74) / 0.57 (0.57-0.57) | 0.44-0.97 / 0.29-0.81 | 0.62 / 0.75 | 0.37 / 0.22 |

What these tables support:

- **By the non-overlap rule the Akida gate is not better than SAD or HOG in any
  of the four cases** (day and night, folds A and B). Every pair of intervals
  overlaps.
- Day, fold A: the Akida gate has the higher AUROC (0.93 against 0.78 and 0.80)
  and fewer false wakes (0.13 against 0.44 and 0.52), and all three seeds are
  above both. The intervals still overlap (0.80-0.99 against 0.56-0.97 and
  0.58-0.96), so with 200 frames this is a difference in the point values only.
- Day, fold B: SAD has the higher AUROC (0.89 against 0.85). The order of the
  gates changes between folds.
- Night: no gate works. In fold B the Akida gate is below chance (0.45). The
  pretrained gate has the highest AUROC in both folds (0.73 / 0.57) with at
  least 62% false wakes.
- The seeds matter as much as the gate: on fold B day the three seeds give
  AUROC 0.81 to 0.89 and Recall@1 0.61 to 0.74.
- SALAD at 126x126 was **not run** on GardensPoint. Energy: not measured.
- The calibrated threshold was not used here (see step 9: it gives no threshold
  on fold A).

### St Lucia, mapped framing: the same route at other times of the same day (real change)

Keyframes from the 08:45 traverse of 10 September 2009, queries the 10:00,
12:10 and 14:10 traverses of the same day: the same streets with the sun
somewhere else, other shadows, other traffic and parked cars. Software
backend, 5-frame mean, oracle threshold. Data, labels and commands: step 13.
Full tables: `runs/v2/stlucia/mapped.md`. Each query has 2,139 to 2,260 frames
(about 1,400 known, 700 new), so the intervals are much narrower than on
GardensPoint.

Cell: AUROC [95% block-bootstrap interval; envelope over seeds or repeats],
then the false-wake rate at 90% detected. For the Akida gate the three seeds
are given too.

Fold A (keyframes: 0 to 2000 m of the route, 340 keyframes)

| Gate | Query 10:00 (1 h 15 later) | Query 12:10 | Query 14:10 |
|---|---|---|---|
| Akida, trained (3 seeds) | 0.79 [0.66-0.88], 0.46. Seeds 0.73, 0.83, 0.80 | 0.54 [0.43-0.64], 0.79. Seeds 0.53, 0.56, 0.52 | 0.49 [0.34-0.71], 0.90. Seeds 0.43, 0.43, 0.63 |
| SAD | 0.89 [0.84-0.93], 0.26 | 0.75 [0.67-0.83], 0.59 | 0.61 [0.53-0.71], 0.81 |
| HOG | 0.92 [0.88-0.96], 0.15 | 0.79 [0.72-0.85], 0.45 | 0.42 [0.33-0.51], 0.88 |
| VPRTempo-style (3 seeds) | 0.74 [0.63-0.82], 0.40 | 0.78 [0.71-0.84], 0.48 | 0.60 [0.51-0.70], 0.78 |
| Pretrained 224x224 (3 repeats) | 0.60 [0.51-0.69], 0.81 | 0.52 [0.42-0.61], 0.85 | 0.52 [0.45-0.61], 0.91 |
| SALAD at 126x126 (CPU) | 1.00 [1.00-1.00], 0.00 | 1.00 [1.00-1.00], 0.00 | 1.00 [0.99-1.00], 0.00 |

Fold B (keyframes: 2000 to 4000 m, 332 keyframes)

| Gate | Query 10:00 | Query 12:10 | Query 14:10 |
|---|---|---|---|
| Akida, trained (3 seeds) | 0.72 [0.62-0.82], 0.67. Seeds 0.71, 0.70, 0.75 | 0.58 [0.46-0.69], 0.83. Seeds 0.55, 0.60, 0.60 | 0.58 [0.47-0.68], 0.88. Seeds 0.58, 0.59, 0.58 |
| SAD | 0.89 [0.83-0.94], 0.33 | 0.76 [0.68-0.83], 0.54 | 0.60 [0.50-0.69], 0.76 |
| HOG | 0.90 [0.85-0.94], 0.25 | 0.71 [0.63-0.78], 0.55 | 0.57 [0.48-0.65], 0.77 |
| VPRTempo-style (3 seeds) | 0.87 [0.80-0.92], 0.25 | 0.77 [0.68-0.84], 0.45 | 0.60 [0.50-0.72], 0.69 |
| Pretrained 224x224 (3 repeats) | 0.67 [0.60-0.74], 0.66 | 0.64 [0.56-0.73], 0.76 | 0.76 [0.69-0.83], 0.56 |
| SALAD at 126x126 (CPU) | 1.00 [1.00-1.00], 0.00 | 1.00 [0.99-1.00], 0.00 | 1.00 [1.00-1.00], 0.00 |

What these tables support:

- **By the non-overlap rule the Akida gate is not better than SAD or HOG in
  any of the six cases.** It is not above either of them even as a point value,
  except against HOG at 14:10, where both are at chance.
- **It is worse than both, with separate intervals, in two cases**: fold A at
  12:10 (0.54 [0.43-0.64] against SAD [0.67-0.83] and HOG [0.72-0.85]) and
  fold B at 10:00 (0.72 [0.62-0.82] against SAD [0.83-0.94] and HOG
  [0.85-0.94]).
- Real change degrades every cheap gate, and the trained gate fastest. One
  hour after the map drive the Akida gate is at 0.79 / 0.72 (folds A / B) and
  SAD and HOG at 0.89 to 0.92. Three and a half hours later the Akida gate is
  at chance (0.54 / 0.58) while SAD and HOG are at 0.71 to 0.79. At 14:10
  the trained gate, SAD, HOG and the VPRTempo-style gate are all between 0.42
  and 0.61; only the pretrained gate in fold B is higher (0.76). For
  comparison, on KITTI 05 and 06 (revisit minutes later) the same recipe gives
  0.90 and 0.93.
- Its Recall@1 within 2 on the known frames falls the same way: 0.62 to 0.82
  at 10:00, 0.30 to 0.47 at 12:10, 0.17 to 0.28 at 14:10.
- The training itself is as healthy as on KITTI (finite, decreasing loss; the
  Akida model recognises 99 to 100% of its own keyframes within 2; correlation
  with Keras 0.998). The gate has learned the 08:45 images, not the places.
- SALAD at 126x126 separates known from new perfectly on every fold and query.
  So the labels are sound, the task is solvable from these 320x240 frames, and
  the gap is between the cheap gates and the descriptor. SALAD ran on a CPU;
  its energy is not measured, so this says nothing yet about a gate that costs
  less than it saves.
- The brightness augmentation of the training did not buy robustness to a real
  change of light, in line with the perturbation test below, where the trained
  gate was only more robust to shifts of the view.

### St Lucia, several views per keyframe: all four traverses in training, parts of each held out

The question: the COLD second protocol on an outdoor route. Every time of day
is in training; the test is on stretches of each drive that were never seen.
Dataset, segments, labels, leakage test and commands: step 16. Run once, no
tuning.

Software backend. Traverses 08:45, 10:00, 12:10 and 14:10 of 10 September
2009, the first 3200 m of the route in 16 segments of 200 m. Keyframes by GPS
position, one about every 6 m, 437 (split A) and 436 (split B), three training
views each. Two things are held out:

- **Known, held out**: every mapped segment is removed from training in one
  traverse (they take turns) and stays in the other three. The frames of that
  traverse there should be recognized.
- **Not in the map**: three segments are removed from every traverse (split A:
  2, 7, 12; split B: 4, 9, 14). Frames there should fire the gate.

The steps are scaled with the number of training images (9000 float + 4500
quantization-aware), 3 seeds per split. SAD and HOG use the same 1311 (1308)
training images as the network, best match over all of them.

Cell: AUROC of new against known on the 5-frame mean, mean over seeds (min-max) [95% block-bootstrap interval, envelope over seeds],
then the false-wake rate at 90% of the new frames detected with the ORACLE threshold (set on the scored frames).

#### Split A: segments not in the map [2, 7, 12]

| Gate | Runs | 08:45 | 10:00 | 12:10 | 14:10 | all traverses pooled |
|---|---|---|---|---|---|---|
| frames: known / new | | 601 / 312 | 267 / 367 | 318 / 236 | 255 / 294 | 1441 / 1209 |
| Akida gate | 3 | 0.88 (0.80-0.92) [0.68-0.97], 0.34 | 0.98 (0.98-1.00) [0.95-1.00], 0.06 | 0.95 (0.93-0.97) [0.86-0.99], 0.13 | 0.86 (0.81-0.92) [0.67-0.99], 0.33 | 0.92 (0.89-0.94) [0.84-0.97], 0.23 |
| SAD | 1 | 0.74 [0.57-0.88], 0.74 | 0.87 [0.76-0.95], 0.39 | 0.94 [0.87-0.98], 0.18 | 0.89 [0.76-0.97], 0.43 | 0.84 [0.78-0.89], 0.49 |
| HOG | 1 | 0.72 [0.59-0.84], 0.42 | 0.97 [0.93-1.00], 0.09 | 0.99 [0.98-1.00], 0.03 | 0.95 [0.90-0.99], 0.15 | 0.85 [0.78-0.91], 0.23 |

Recall@1 within 2 keyframes on the known frames (mean over seeds):

| Gate | 08:45 | 10:00 | 12:10 | 14:10 |
|---|---|---|---|---|
| Akida gate | 0.80 | 0.96 | 0.94 | 0.78 |
| SAD | 0.90 | 0.93 | 0.98 | 0.90 |
| HOG | 0.81 | 0.96 | 0.88 | 0.73 |

Akida gate against SAD and HOG with the same images, separate intervals (above / BELOW / no): 08:45: SAD no, HOG no; 10:00: SAD above, HOG no; 12:10: SAD no, HOG no; 14:10: SAD no, HOG no; all traverses pooled: SAD no, HOG no

#### Split B: segments not in the map [4, 9, 14]

| Gate | Runs | 08:45 | 10:00 | 12:10 | 14:10 | all traverses pooled |
|---|---|---|---|---|---|---|
| frames: known / new | | 379 / 240 | 340 / 226 | 489 / 209 | 263 / 217 | 1471 / 892 |
| Akida gate | 3 | 0.95 (0.92-0.97) [0.84-0.99], 0.18 | 0.97 (0.93-0.99) [0.86-1.00], 0.11 | 0.94 (0.92-0.96) [0.85-0.99], 0.18 | 0.74 (0.72-0.77) [0.56-0.90], 0.60 | 0.92 (0.89-0.94) [0.85-0.97], 0.24 |
| SAD | 1 | 0.82 [0.66-0.95], 0.73 | 0.90 [0.82-0.97], 0.19 | 0.80 [0.67-0.91], 0.48 | 0.84 [0.69-0.94], 0.39 | 0.84 [0.78-0.89], 0.40 |
| HOG | 1 | 0.89 [0.79-0.97], 0.34 | 0.95 [0.89-0.99], 0.15 | 0.91 [0.84-0.96], 0.20 | 0.78 [0.61-0.91], 0.54 | 0.89 [0.84-0.93], 0.30 |

Recall@1 within 2 keyframes on the known frames (mean over seeds):

| Gate | 08:45 | 10:00 | 12:10 | 14:10 |
|---|---|---|---|---|
| Akida gate | 0.85 | 0.98 | 0.94 | 0.81 |
| SAD | 0.90 | 0.97 | 0.93 | 0.97 |
| HOG | 0.91 | 0.94 | 0.89 | 0.83 |

Akida gate against SAD and HOG with the same images, separate intervals (above / BELOW / no): 08:45: SAD no, HOG no; 10:00: SAD no, HOG no; 12:10: SAD no, HOG no; 14:10: SAD no, HOG no; all traverses pooled: SAD no, HOG no

#### The trained models

Fit on the AKD1000 device model (MapMode.Minimal); agreement of the Akida model with the 4-bit Keras model on the query frames of the 08:45 traverse;
accuracy of the Akida model on its own training images as seen at inference (keyframe within 2).

| Split | Seed | Keyframes | Images | Steps float + QAT | Processors of 78 | Akida vs Keras: correlation / top-1 | All training images within 2 | Loss float first -> last | Loss QAT first -> last | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 0 | 437 | 1311 | 9000 + 4500 | 4 | 0.9980 / 0.838 | 1.00 | 3.38 -> 1.67 | 1.87 -> 1.73 | 18 |
| A | 1 | 437 | 1311 | 9000 + 4500 | 4 | 0.9981 / 0.855 | 1.00 | 3.31 -> 1.67 | 1.86 -> 1.73 | 18 |
| A | 2 | 437 | 1311 | 9000 + 4500 | 4 | 0.9982 / 0.866 | 1.00 | 3.23 -> 1.64 | 1.79 -> 1.70 | 19 |
| B | 0 | 436 | 1308 | 9000 + 4500 | 4 | 0.9979 / 0.860 | 1.00 | 3.28 -> 1.66 | 1.83 -> 1.71 | 16 |
| B | 1 | 436 | 1308 | 9000 + 4500 | 4 | 0.9981 / 0.865 | 1.00 | 3.29 -> 1.66 | 1.85 -> 1.73 | 16 |
| B | 2 | 436 | 1308 | 9000 + 4500 | 4 | 0.9976 / 0.864 | 1.00 | 3.30 -> 1.65 | 1.84 -> 1.74 | 16 |

**What the numbers say.**

- **Pooled over the four traverses** the network has 0.92 on both splits
  ([0.84-0.97] and [0.85-0.97]), SAD 0.84 on both ([0.78-0.89]), HOG 0.85
  [0.78-0.91] and 0.89 [0.84-0.93]. The intervals overlap, so by the rule used
  everywhere in this file the network is **not shown to be better** than SAD
  or HOG. Its mean is the highest on both splits.
- False wakes at 90% detected, pooled: network 0.23 and 0.24, HOG 0.23 and
  0.30, SAD 0.49 and 0.40.
- **Per traverse** there are 16 comparisons: 4 traverses, 2 splits, against
  SAD and against HOG. By mean AUROC the network is higher in 11 of them and
  lower in 5 (12:10 against HOG on split A; 14:10 against SAD and HOG on both
  splits). The criterion for "above" in this file is stricter than a higher
  mean: the network's 95% block-bootstrap interval, taken as the envelope over
  its 3 seeds, must lie entirely above the baseline's interval. By that
  criterion the network is above in 1 of the 16 (10:00 against SAD, split A),
  below in none, and in the other 15 the intervals overlap. Its weakest
  cell is 14:10 on split B: 0.74 [0.56-0.90] with 0.60 false wakes (HOG 0.78,
  SAD 0.84). HOG is at 0.99 at 12:10 on split A, where the network has 0.95.
- **Recall@1 on known frames**: network 0.78 to 0.98, SAD 0.90 to 0.98, HOG
  0.73 to 0.96. SAD names the right keyframe more often than the network in 5
  of the 8 cells. No interval was computed for Recall@1.
- **The models**: all 6 convert, map on the AKD1000 device model (4 of 78
  processors, 437 and 436 outputs) and agree with the 4-bit Keras model
  (correlation 0.998, same keyframe in 0.84 to 0.87 of the frames).

Limits of this test:

- Not comparable with the single-view St Lucia table above: other query
  frames, other labels (there the new frames are the other half of the route,
  here three 200 m segments), and here the network has seen each time of day
  on the rest of the route.
- One day, one route, clear weather. The held-out frames of a traverse have
  the light of that traverse's own training images.
- The route is cut at 3200 m: after 3300 m the drive goes again over its first
  600 m in the same direction, which would put the same place in two segments.
- Oracle threshold. One run of the experiment, no second choice of segment
  length, guard distance or steps.
- Not run: one view per keyframe with these labels, a class "not in the map",
  the pretrained gate, the VPRTempo-style gate, SALAD, the calibrated
  threshold, `hil_run.py`, energy, the board, the other six traverses.

Files: `runs/v3/stlucia_mv/results.md` and `.json`, `labels.md`,
`scores_A.npz`, `scores_B.npz`, `runs/v3/stlucia_mv_{A,B}/seed{0,1,2}/`.

### COLD, mapped framing: several real views per keyframe, tested on a run never seen

The question: the gate failed under real change when each keyframe was learned
from one image. Does the same small network, trained from scratch on several
real views of each keyframe taken on other days under other light, hold up on
a run it never saw? Dataset, labels, leakage test and commands: step 14.

Software backend. 119 keyframes from one cloudy run of an indoor robot path;
the stairs area and the toilet are not in the map and give the new frames.
Training light: cloudy and night. **Held-out light: sunny, four runs**, in no
training setting and never used for tuning. Same network, same augmentation,
same number of training steps in the three settings, 3 seeds each. SAD and HOG
use the same images as the network of the same row group (best match over all
views of all keyframes). No pretrained backbone anywhere.

Cell: AUROC of new against known on the 5-frame mean, mean over seeds
(min-max) [95% block-bootstrap interval, envelope over seeds], then the
false-wake rate at 90% of the new frames detected with the **oracle**
threshold. The last column pools the four held-out runs.

| Views per keyframe | Gate | Runs | sunny1 | sunny2 | sunny3 | sunny4 | all held-out runs |
|---|---|---|---|---|---|---|---|
| | frames: known / new / excluded | | 562 / 157 / 80 | 577 / 122 / 58 | 549 / 136 / 91 | 642 / 140 / 107 | 2330 / 555 / 336 |
| 1 (1 runs, 119 images) | Akida gate, 96x64, trained from scratch | 3 | 0.60 (0.53-0.70) [0.37-0.88], 0.81 | 0.78 (0.64-0.92) [0.42-0.99], 0.58 | 0.85 (0.72-0.93) [0.55-0.99], 0.35 | 0.72 (0.58-0.80) [0.39-0.91], 0.56 | 0.73 (0.67-0.82) [0.59-0.88], 0.60 |
| 1 (1 runs, 119 images) | SAD on 64x32 grey | 1 | 0.61 [0.46-0.76], 0.64 | 0.77 [0.65-0.89], 0.40 | 0.77 [0.65-0.88], 0.33 | 0.72 [0.59-0.84], 0.40 | 0.72 [0.66-0.78], 0.45 |
| 1 (1 runs, 119 images) | Low-resolution descriptor distance, HOG 64x32 | 1 | 0.93 [0.86-0.98], 0.16 | 0.97 [0.92-1.00], 0.11 | 0.95 [0.90-0.99], 0.11 | 0.95 [0.89-0.99], 0.14 | 0.95 [0.92-0.97], 0.15 |
| 2 (2 runs, 231 images) | Akida gate, 96x64, trained from scratch | 3 | 0.58 (0.54-0.64) [0.37-0.81], 0.74 | 0.78 (0.71-0.85) [0.54-0.98], 0.65 | 0.86 (0.84-0.89) [0.72-0.96], 0.37 | 0.73 (0.67-0.76) [0.54-0.90], 0.59 | 0.74 (0.69-0.78) [0.61-0.85], 0.59 |
| 2 (2 runs, 231 images) | SAD on 64x32 grey | 1 | 0.58 [0.43-0.74], 0.67 | 0.77 [0.64-0.88], 0.36 | 0.80 [0.69-0.91], 0.28 | 0.72 [0.60-0.82], 0.37 | 0.72 [0.65-0.78], 0.45 |
| 2 (2 runs, 231 images) | Low-resolution descriptor distance, HOG 64x32 | 1 | 0.90 [0.82-0.96], 0.24 | 0.97 [0.92-1.00], 0.09 | 0.95 [0.88-0.99], 0.09 | 0.92 [0.85-0.98], 0.19 | 0.93 [0.90-0.96], 0.17 |
| all (6 runs, 657 images) | Akida gate, 96x64, trained from scratch | 3 | 0.60 (0.42-0.71) [0.22-0.85], 0.72 | 0.78 (0.56-0.91) [0.33-0.99], 0.51 | 0.86 (0.76-0.92) [0.65-0.97], 0.34 | 0.84 (0.72-0.93) [0.58-0.98], 0.35 | 0.77 (0.61-0.86) [0.52-0.91], 0.50 |
| all (6 runs, 657 images) | SAD on 64x32 grey | 1 | 0.70 [0.56-0.81], 0.53 | 0.84 [0.72-0.93], 0.25 | 0.88 [0.78-0.95], 0.16 | 0.83 [0.75-0.91], 0.24 | 0.81 [0.76-0.86], 0.29 |
| all (6 runs, 657 images) | Low-resolution descriptor distance, HOG 64x32 | 1 | 0.84 [0.70-0.93], 0.38 | 0.95 [0.90-0.99], 0.11 | 0.97 [0.94-1.00], 0.09 | 0.91 [0.85-0.97], 0.20 | 0.92 [0.89-0.95], 0.20 |

Akida gate above the other gate with separate intervals, same views for both:
**no, in none of the 15 cells against SAD and in none against HOG.** It is
**below HOG** with separate intervals on the pooled runs with 1 view and with
2 views, and on `sunny1` with 2 views.

What more views change, pooled held-out runs, all views against 1 view:

| Gate | 1 view | all views | Difference | Intervals |
|---|---|---|---|---|
| Akida gate | 0.73 [0.59-0.88] | 0.77 [0.52-0.91] | +0.05 | overlap |
| SAD | 0.72 [0.66-0.78] | 0.81 [0.76-0.86] | +0.10 | overlap |
| HOG | 0.95 [0.92-0.97] | 0.92 [0.89-0.95] | -0.03 | overlap |

(Differences are taken before rounding.)

Read plainly:

- **More views did not make the gate work.** The mean went from 0.73 to 0.77,
  inside the intervals and inside the spread between seeds. With all views
  the three seeds give 0.86, 0.61 and 0.85 on the pooled runs: one seed is
  worse than any seed trained on one view.
- **More views helped SAD about as much or more** (+0.10 against +0.05), and
  neither change has separate intervals.
- **HOG on one image per keyframe is already at 0.95** and stays the best gate
  in every setting. More views did not help it.
- With every view available the gate still makes false wakes on half of the
  known frames at 90% detected (0.50, against 0.29 for SAD and 0.20 for HOG).

Which keyframe each gate names, on the known frames (Recall@1 within 2
keyframes, mean over seeds, no intervals computed):

| Views per keyframe | Gate | sunny1 | sunny2 | sunny3 | sunny4 |
|---|---|---|---|---|---|
| 1 | Akida gate, 96x64, trained from scratch | 0.73 | 0.90 | 0.86 | 0.47 |
| 1 | SAD on 64x32 grey | 0.46 | 0.67 | 0.65 | 0.61 |
| 1 | Low-resolution descriptor distance, HOG 64x32 | 0.53 | 0.73 | 0.67 | 0.60 |
| 2 | Akida gate, 96x64, trained from scratch | 0.73 | 0.91 | 0.89 | 0.70 |
| 2 | SAD on 64x32 grey | 0.54 | 0.72 | 0.67 | 0.70 |
| 2 | Low-resolution descriptor distance, HOG 64x32 | 0.56 | 0.78 | 0.67 | 0.67 |
| all | Akida gate, 96x64, trained from scratch | 0.75 | 0.92 | 0.91 | 0.75 |
| all | SAD on 64x32 grey | 0.73 | 0.84 | 0.82 | 0.82 |
| all | Low-resolution descriptor distance, HOG 64x32 | 0.71 | 0.86 | 0.78 | 0.79 |

Here the network is not the weak one. With 1 view it names the right keyframe
more often than SAD and HOG on three of the four runs (not on `sunny4`: 0.47
against 0.61 and 0.60); with 2 views on all four (equal to SAD on `sunny4`);
with all views on three, and less often on `sunny4` (0.75 against 0.82 and
0.79). So the network mostly recognises the mapped rooms under the unseen light, but its score
(the largest output) is also high on frames from the rooms outside the map.
Nothing in the training tells it what an unmapped room looks like: every
training image has a keyframe as target. That is a statement about this
recipe, not a tested fix.

The trained models on the chip side (software backend; fit on the AKD1000
device model, `MapMode.Minimal`; agreement measured on the frames of one
held-out run):

| Views | Seed | Training images | Processors (Minimal) of 78 | Akida vs Keras 4-bit: correlation / top-1 | Own keyframes within 2 | Loss float, QAT (first -> last epoch) | Training time |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 119 | 4 | 0.9989 / 0.900 | 1.00 | 2.80 -> 1.61, 1.68 -> 1.63 | 4.8 min |
| 1 | 1 | 119 | 4 | 0.9986 / 0.854 | 1.00 | 2.81 -> 1.63, 1.73 -> 1.65 | 5.0 min |
| 1 | 2 | 119 | 4 | 0.9990 / 0.876 | 1.00 | 2.75 -> 1.60, 1.68 -> 1.62 | 6.0 min |
| 2 | 0 | 231 | 4 | 0.9988 / 0.852 | 0.99 | 3.25 -> 1.69, 1.79 -> 1.72 | 4.9 min |
| 2 | 1 | 231 | 4 | 0.9988 / 0.860 | 0.99 | 3.16 -> 1.71, 1.82 -> 1.74 | 5.2 min |
| 2 | 2 | 231 | 4 | 0.9990 / 0.900 | 1.00 | 3.12 -> 1.68, 1.78 -> 1.70 | 4.8 min |
| all | 0 | 657 | 4 | 0.9987 / 0.900 | 0.99 | 3.33 -> 1.77, 1.90 -> 1.80 | 5.7 min |
| all | 1 | 657 | 4 | 0.9989 / 0.891 | 0.99 | 3.30 -> 1.79, 1.96 -> 1.84 | 5.0 min |
| all | 2 | 657 | 4 | 0.9989 / 0.876 | 0.97 | 3.29 -> 1.77, 1.89 -> 1.79 | 4.8 min |

All nine models convert, map on 4 of 78 processors, and follow the 4-bit Keras
model with output correlation 0.9986 to 0.9990. Top-1 agreement is 0.85 to
0.90, the same range as the GardensPoint and St Lucia models (0.86): the
disagreements are between outputs that are almost tied. With more views the
network still fits its training keyframes (0.97 to 1.00 within 2).

Limits of this test:

- One building, one path, one split of the rooms. The new frames are a stairs
  area and a toilet with plain walls and doors, which look unlike the
  corridor; that makes "new" easy for a gradient descriptor such as HOG.
- The number of training steps is the same in all settings, so with 657
  images each image is seen about 5.5 times less often than with 119.
  Training longer with more views was not tried.
- "2 views" is one cloudy and one night run. Three cloudy runs alone (more
  views, one condition) was not run.
- Not run on COLD: the pretrained gate (left out on purpose), the
  VPRTempo-style gate, SALAD, the calibrated threshold, `hil_run.py`, energy,
  the other two COLD laboratories and the extended path (a second split of
  the rooms, longer training and the extended path are in the next section).

Files: `runs/v2/cold/multiview.md` and `.json`, `runs/v2/cold/labels.md`,
`runs/v2/cold_v{1,2,all}/seed{0,1,2}/`.

### COLD, second protocol: every light in training, two splits of the rooms, the extended path, a class "not in the map"

The question: the first COLD test held out a whole light condition. A robot in
a mapped building has seen it under every condition. Here cloudy, night and
sunny runs are all in training and the test is one run of each condition that
was never used for training or tuning. Dataset, labels, leakage test and
commands: step 15.

Software backend. Keyframes from `seq1_cloudy1`. Training runs: cloudy1,
cloudy2, night1, night2, sunny1, sunny2, sunny3. **Held-out runs: cloudy3,
night3, sunny4.** Two splits of the rooms, each a separate set of models:

- **Split A**: the stairs area and the toilet (ST-A, TL-A) are left out of the map. 119 keyframes.
- **Split B**: the printer area and the two-person office (PA-A, 2PO1-A) are left out of the map. 117 keyframes.

The query is the full held-out run: frames in the left-out rooms are new, the
rest are known. Extra query, reported apart: two runs of the **extended path**
(`seq2_cloudy1`, `seq2_sunny1`), which goes through the same corridor and also
enters rooms the standard path never enters.

Three settings, 3 seeds each, the number of training steps scaled with the
number of training images (each image is seen about as often as with one
view):

1. `1`: one view per keyframe (the reference run only).
2. `all`: the seven training runs.
3. `all_notmap`: the seven training runs plus one more output, "not in the
   map", trained on images of other places: Freiburg part B (another part of
   the building, `seq3_cloudy1`, `seq3_sunny1`) and the Saarbruecken laboratory
   at night (`saarbruecken_seq1_night1`; part B has no night run). These runs
   are in no query. Score: largest keyframe output minus the output "not in
   the map" (margin). Second row: the keyframe outputs alone.

SAD and HOG use the same reference images as the network of the same setting.
With the class, their score is the best match over the map images minus the
best match over the "not in the map" images.

Cell: AUROC of new against known on the 5-frame mean, mean over seeds (min-max) [95% block-bootstrap interval, envelope over seeds],
then the false-wake rate at 90% of the new frames detected with the ORACLE threshold (set on the scored frames).

#### Split A: left out of the map: ST-A, TL-A (119 keyframes)

Held-out runs of the standard path:

| Setting | Gate | Runs | cloudy3 | night3 | sunny4 | held-out runs pooled |
|---|---|---|---|---|---|---|
| | frames: known / new | | 607 / 135 | 583 / 138 | 642 / 140 | 1832 / 413 |
| 1 | Akida gate | 3 | 0.54 (0.44-0.67) [0.23-0.82], 0.82 | 0.55 (0.44-0.72) [0.23-0.92], 0.83 | 0.72 (0.58-0.80) [0.39-0.91], 0.56 | 0.60 (0.48-0.73) [0.36-0.83], 0.76 |
| 1 | SAD | 1 | 0.69 [0.54-0.81], 0.54 | 0.69 [0.54-0.83], 0.57 | 0.72 [0.59-0.84], 0.40 | 0.70 [0.63-0.77], 0.50 |
| 1 | HOG | 1 | 0.97 [0.91-1.00], 0.13 | 0.94 [0.87-0.98], 0.15 | 0.95 [0.89-0.99], 0.14 | 0.95 [0.92-0.98], 0.15 |
| all | Akida gate | 3 | 1.00 (0.99-1.00) [0.99-1.00], 0.01 | 0.98 (0.98-0.98) [0.95-1.00], 0.05 | 0.94 (0.92-0.96) [0.85-0.99], 0.15 | 0.97 (0.96-0.98) [0.94-0.99], 0.07 |
| all | SAD | 1 | 0.88 [0.81-0.94], 0.21 | 0.87 [0.76-0.95], 0.29 | 0.84 [0.74-0.91], 0.21 | 0.86 [0.82-0.91], 0.24 |
| all | HOG | 1 | 0.97 [0.94-0.99], 0.07 | 0.97 [0.94-0.99], 0.06 | 0.94 [0.89-0.98], 0.14 | 0.96 [0.93-0.98], 0.09 |
| all_notmap | Akida gate, margin against 'not in the map' | 3 | 1.00 (1.00-1.00) [0.99-1.00], 0.00 | 1.00 (1.00-1.00) [0.99-1.00], 0.01 | 1.00 (0.99-1.00) [0.98-1.00], 0.01 | 1.00 (0.99-1.00) [0.99-1.00], 0.01 |
| all_notmap | Akida gate, keyframe outputs only | 3 | 1.00 (1.00-1.00) [0.99-1.00], 0.00 | 0.99 (0.98-1.00) [0.96-1.00], 0.03 | 0.98 (0.97-0.99) [0.94-1.00], 0.05 | 0.99 (0.98-0.99) [0.96-1.00], 0.02 |
| all_notmap | SAD, margin against 'not in the map' | 1 | 0.99 [0.96-1.00], 0.02 | 0.99 [0.98-1.00], 0.02 | 0.99 [0.97-1.00], 0.04 | 0.99 [0.98-1.00], 0.03 |
| all_notmap | HOG, margin against 'not in the map' | 1 | 0.97 [0.94-0.99], 0.07 | 0.96 [0.91-0.99], 0.10 | 0.97 [0.93-1.00], 0.08 | 0.97 [0.95-0.98], 0.09 |

Extended path (known = on route + off route; new = rooms left out + rooms only the extended path enters). Last columns, pooled runs: share of the frames of each kind on which the gate fires at the oracle threshold, and the AUROC of new against the off-route known frames only.

| Setting | Gate | extended cloudy1 | extended sunny1 | extended runs pooled | Fires: on route / off route / new left out / new other rooms | AUROC, new against off route only |
|---|---|---|---|---|---|---|
| | frames: known on route / off route / new | 667 / 57 / 306 | 541 / 98 / 478 | | | |
| 1 | Akida gate | 0.72 (0.67-0.74) [0.55-0.84], 0.65 | 0.57 (0.48-0.63) [0.36-0.75], 0.85 | 0.63 (0.57-0.68) [0.49-0.76], 0.77 | 0.75 / 0.92 / 0.98 / 0.85 | 0.36 (0.33-0.38) [0.22-0.50] |
| 1 | SAD | 0.72 [0.60-0.83], 0.74 | 0.69 [0.58-0.79], 0.79 | 0.70 [0.62-0.78], 0.79 | 0.77 / 0.97 / 1.00 / 0.85 | 0.53 [0.41-0.64] |
| 1 | HOG | 0.92 [0.87-0.96], 0.21 | 0.87 [0.80-0.92], 0.35 | 0.89 [0.85-0.93], 0.27 | 0.22 / 0.65 / 0.97 / 0.86 | 0.74 [0.61-0.85] |
| all | Akida gate | 0.90 (0.88-0.92) [0.78-0.97], 0.28 | 0.83 (0.81-0.88) [0.70-0.94], 0.51 | 0.87 (0.85-0.90) [0.78-0.94], 0.44 | 0.39 / 0.80 / 1.00 / 0.85 | 0.61 (0.52-0.70) [0.38-0.80] |
| all | SAD | 0.87 [0.78-0.95], 0.38 | 0.81 [0.70-0.89], 0.55 | 0.84 [0.76-0.89], 0.52 | 0.47 / 0.93 / 1.00 / 0.85 | 0.54 [0.42-0.66] |
| all | HOG | 0.95 [0.91-0.98], 0.13 | 0.90 [0.83-0.94], 0.24 | 0.92 [0.88-0.95], 0.18 | 0.10 / 0.74 / 0.96 / 0.87 | 0.68 [0.56-0.81] |
| all_notmap | Akida gate, margin against 'not in the map' | 0.97 (0.95-0.98) [0.90-0.99], 0.10 | 0.93 (0.91-0.94) [0.84-0.98], 0.21 | 0.95 (0.93-0.96) [0.89-0.98], 0.15 | 0.10 / 0.55 / 1.00 / 0.85 | 0.81 (0.77-0.86) [0.65-0.94] |
| all_notmap | Akida gate, keyframe outputs only | 0.95 (0.95-0.95) [0.90-0.99], 0.12 | 0.90 (0.89-0.92) [0.80-0.97], 0.24 | 0.92 (0.92-0.94) [0.87-0.96], 0.18 | 0.11 / 0.78 / 1.00 / 0.85 | 0.68 (0.61-0.77) [0.48-0.86] |
| all_notmap | SAD, margin against 'not in the map' | 0.93 [0.88-0.97], 0.17 | 0.91 [0.85-0.96], 0.21 | 0.92 [0.88-0.95], 0.19 | 0.11 / 0.80 / 1.00 / 0.85 | 0.64 [0.50-0.76] |
| all_notmap | HOG, margin against 'not in the map' | 0.93 [0.89-0.97], 0.17 | 0.88 [0.80-0.94], 0.28 | 0.90 [0.86-0.94], 0.22 | 0.15 / 0.77 / 0.97 / 0.86 | 0.67 [0.56-0.78] |

Recall@1 within 2 keyframes on the known frames with a keyframe at their pose (mean over seeds):

| Setting | Gate | cloudy3 | night3 | sunny4 | extended cloudy1 | extended sunny1 |
|---|---|---|---|---|---|---|
| 1 | Akida gate | 0.44 | 0.36 | 0.47 | 0.82 | 0.83 |
| 1 | SAD | 0.54 | 0.49 | 0.61 | 0.56 | 0.60 |
| 1 | HOG | 0.62 | 0.55 | 0.60 | 0.68 | 0.69 |
| all | Akida gate | 0.96 | 0.94 | 0.82 | 0.97 | 0.93 |
| all | SAD | 0.82 | 0.84 | 0.84 | 0.90 | 0.85 |
| all | HOG | 0.91 | 0.86 | 0.78 | 0.90 | 0.88 |
| all_notmap | Akida gate | 0.95 | 0.95 | 0.80 | 0.96 | 0.95 |
| all_notmap | SAD | 0.82 | 0.84 | 0.84 | 0.90 | 0.85 |
| all_notmap | HOG | 0.91 | 0.86 | 0.78 | 0.90 | 0.88 |

Setting all_notmap, the rule with no threshold (fire when the output 'not in the map' is the largest on the 5-frame mean): detected / false wakes

| Gate | cloudy3 | night3 | sunny4 | held-out runs pooled | extended cloudy1 | extended sunny1 | extended runs pooled |
|---|---|---|---|---|---|---|---|
| Akida gate, margin against 'not in the map' | 0.99 / 0.02 | 0.90 / 0.01 | 1.00 / 0.07 | 0.96 / 0.03 | 0.68 / 0.02 | 0.75 / 0.09 | 0.72 / 0.05 |
| SAD, margin against 'not in the map' | 0.97 / 0.05 | 0.91 / 0.02 | 0.95 / 0.07 | 0.94 / 0.05 | 0.60 / 0.08 | 0.65 / 0.10 | 0.63 / 0.09 |
| HOG, margin against 'not in the map' | 0.81 / 0.05 | 0.61 / 0.04 | 0.84 / 0.05 | 0.75 / 0.05 | 0.55 / 0.04 | 0.54 / 0.09 | 0.54 / 0.06 |

Akida gate against SAD and HOG with the same images, separate intervals (above / BELOW / no):

- 1, Akida gate: cloudy3: SAD no, HOG BELOW; night3: SAD no, HOG no; sunny4: SAD no, HOG no; held-out runs pooled: SAD no, HOG BELOW; extended cloudy1: SAD no, HOG BELOW; extended sunny1: SAD no, HOG BELOW; extended runs pooled: SAD no, HOG BELOW
- all, Akida gate: cloudy3: SAD above, HOG no; night3: SAD no, HOG no; sunny4: SAD no, HOG no; held-out runs pooled: SAD above, HOG no; extended cloudy1: SAD no, HOG no; extended sunny1: SAD no, HOG no; extended runs pooled: SAD no, HOG no
- all_notmap, Akida gate, margin against 'not in the map': cloudy3: SAD no, HOG no; night3: SAD no, HOG above; sunny4: SAD no, HOG no; held-out runs pooled: SAD no, HOG above; extended cloudy1: SAD no, HOG no; extended sunny1: SAD no, HOG no; extended runs pooled: SAD no, HOG no
- all_notmap, Akida gate, keyframe outputs only: cloudy3: SAD no, HOG no; night3: SAD no, HOG no; sunny4: SAD no, HOG no; held-out runs pooled: SAD no, HOG no; extended cloudy1: SAD no, HOG no; extended sunny1: SAD no, HOG no; extended runs pooled: SAD no, HOG no
- held-out runs pooled: best HOG row is all_notmap, HOG, margin against 'not in the map' (0.97). Network rows against it: 1, Akida gate 0.60 BELOW; all, Akida gate 0.97 no; all_notmap, Akida gate, margin against 'not in the map' 1.00 above; all_notmap, Akida gate, keyframe outputs only 0.99 no
- extended runs pooled: best HOG row is all, HOG (0.92). Network rows against it: 1, Akida gate 0.63 BELOW; all, Akida gate 0.87 no; all_notmap, Akida gate, margin against 'not in the map' 0.95 no; all_notmap, Akida gate, keyframe outputs only 0.92 no

#### Split B: left out of the map: PA-A, 2PO1-A (117 keyframes)

Held-out runs of the standard path:

| Setting | Gate | Runs | cloudy3 | night3 | sunny4 | held-out runs pooled |
|---|---|---|---|---|---|---|
| | frames: known / new | | 609 / 146 | 599 / 155 | 592 / 183 | 1800 / 484 |
| 1 | Akida gate | 3 | 0.67 (0.63-0.70) [0.46-0.82], 0.61 | 0.59 (0.54-0.62) [0.33-0.78], 0.74 | 0.64 (0.55-0.72) [0.41-0.83], 0.66 | 0.62 (0.56-0.66) [0.47-0.74], 0.68 |
| 1 | SAD | 1 | 0.93 [0.88-0.98], 0.18 | 0.86 [0.78-0.92], 0.31 | 0.91 [0.83-0.96], 0.23 | 0.90 [0.86-0.93], 0.24 |
| 1 | HOG | 1 | 0.94 [0.88-0.98], 0.14 | 0.81 [0.68-0.90], 0.32 | 0.90 [0.83-0.95], 0.21 | 0.88 [0.83-0.92], 0.22 |
| all | Akida gate | 3 | 0.92 (0.90-0.94) [0.80-0.99], 0.24 | 0.85 (0.79-0.92) [0.53-0.97], 0.52 | 0.77 (0.70-0.82) [0.56-0.91], 0.45 | 0.85 (0.84-0.85) [0.77-0.92], 0.35 |
| all | SAD | 1 | 0.99 [0.98-1.00], 0.03 | 0.98 [0.95-0.99], 0.07 | 0.96 [0.91-0.99], 0.09 | 0.98 [0.96-0.99], 0.07 |
| all | HOG | 1 | 0.99 [0.97-1.00], 0.03 | 0.98 [0.96-1.00], 0.05 | 0.97 [0.94-0.99], 0.07 | 0.98 [0.96-0.99], 0.07 |
| all_notmap | Akida gate, margin against 'not in the map' | 3 | 0.97 (0.95-0.97) [0.88-1.00], 0.15 | 0.96 (0.92-0.99) [0.82-1.00], 0.17 | 0.87 (0.84-0.89) [0.72-0.96], 0.34 | 0.93 (0.92-0.95) [0.87-0.97], 0.20 |
| all_notmap | Akida gate, keyframe outputs only | 3 | 0.98 (0.95-1.00) [0.89-1.00], 0.06 | 0.95 (0.88-0.99) [0.78-1.00], 0.18 | 0.90 (0.87-0.93) [0.78-0.98], 0.22 | 0.94 (0.93-0.97) [0.88-0.98], 0.17 |
| all_notmap | SAD, margin against 'not in the map' | 1 | 0.96 [0.92-0.99], 0.08 | 0.97 [0.94-1.00], 0.05 | 0.93 [0.87-0.97], 0.15 | 0.95 [0.93-0.97], 0.09 |
| all_notmap | HOG, margin against 'not in the map' | 1 | 0.96 [0.92-0.99], 0.09 | 0.99 [0.97-1.00], 0.04 | 0.93 [0.88-0.97], 0.16 | 0.96 [0.94-0.98], 0.10 |

Extended path (known = on route + off route; new = rooms left out + rooms only the extended path enters). Last columns, pooled runs: share of the frames of each kind on which the gate fires at the oracle threshold, and the AUROC of new against the off-route known frames only.

| Setting | Gate | extended cloudy1 | extended sunny1 | extended runs pooled | Fires: on route / off route / new left out / new other rooms | AUROC, new against off route only |
|---|---|---|---|---|---|---|
| | frames: known on route / off route / new | 627 / 57 / 299 | 571 / 105 / 429 | | | |
| 1 | Akida gate | 0.69 (0.61-0.75) [0.49-0.86], 0.73 | 0.63 (0.57-0.66) [0.47-0.75], 0.78 | 0.66 (0.59-0.70) [0.51-0.77], 0.76 | 0.74 / 0.91 / 0.91 / 0.90 | 0.38 (0.31-0.42) [0.22-0.57] |
| 1 | SAD | 0.90 [0.83-0.96], 0.27 | 0.84 [0.78-0.91], 0.40 | 0.87 [0.81-0.91], 0.33 | 0.26 / 0.78 / 0.98 / 0.87 | 0.70 [0.60-0.79] |
| 1 | HOG | 0.94 [0.90-0.97], 0.18 | 0.84 [0.78-0.90], 0.35 | 0.89 [0.85-0.93], 0.26 | 0.21 / 0.62 / 0.91 / 0.89 | 0.76 [0.65-0.84] |
| all | Akida gate | 0.92 (0.89-0.93) [0.83-0.97], 0.18 | 0.86 (0.83-0.89) [0.77-0.94], 0.33 | 0.89 (0.86-0.91) [0.82-0.94], 0.25 | 0.19 / 0.71 / 0.92 / 0.89 | 0.65 (0.58-0.74) [0.47-0.83] |
| all | SAD | 0.96 [0.91-0.99], 0.11 | 0.90 [0.84-0.95], 0.25 | 0.92 [0.89-0.96], 0.18 | 0.11 / 0.75 / 0.96 / 0.88 | 0.69 [0.58-0.80] |
| all | HOG | 0.97 [0.94-0.99], 0.10 | 0.94 [0.90-0.97], 0.14 | 0.95 [0.93-0.97], 0.13 | 0.06 / 0.59 / 0.88 / 0.91 | 0.77 [0.68-0.86] |
| all_notmap | Akida gate, margin against 'not in the map' | 0.98 (0.97-0.98) [0.95-1.00], 0.07 | 0.94 (0.90-0.97) [0.84-0.99], 0.19 | 0.96 (0.94-0.98) [0.90-0.99], 0.13 | 0.07 / 0.52 / 0.91 / 0.90 | 0.85 (0.77-0.89) [0.67-0.95] |
| all_notmap | Akida gate, keyframe outputs only | 0.97 (0.97-0.98) [0.93-1.00], 0.07 | 0.93 (0.92-0.97) [0.86-0.99], 0.19 | 0.95 (0.94-0.97) [0.91-0.99], 0.14 | 0.07 / 0.62 / 0.91 / 0.90 | 0.78 (0.68-0.86) [0.58-0.92] |
| all_notmap | SAD, margin against 'not in the map' | 0.95 [0.91-0.98], 0.11 | 0.92 [0.88-0.96], 0.21 | 0.94 [0.91-0.96], 0.16 | 0.09 / 0.67 / 0.95 / 0.88 | 0.72 [0.64-0.80] |
| all_notmap | HOG, margin against 'not in the map' | 0.94 [0.90-0.98], 0.14 | 0.92 [0.88-0.96], 0.16 | 0.93 [0.90-0.96], 0.13 | 0.07 / 0.59 / 0.91 / 0.89 | 0.74 [0.64-0.82] |

Recall@1 within 2 keyframes on the known frames with a keyframe at their pose (mean over seeds):

| Setting | Gate | cloudy3 | night3 | sunny4 | extended cloudy1 | extended sunny1 |
|---|---|---|---|---|---|---|
| 1 | Akida gate | 0.48 | 0.38 | 0.51 | 0.83 | 0.82 |
| 1 | SAD | 0.54 | 0.43 | 0.56 | 0.57 | 0.56 |
| 1 | HOG | 0.62 | 0.46 | 0.59 | 0.67 | 0.64 |
| all | Akida gate | 0.96 | 0.92 | 0.81 | 0.96 | 0.93 |
| all | SAD | 0.83 | 0.82 | 0.82 | 0.88 | 0.82 |
| all | HOG | 0.87 | 0.86 | 0.79 | 0.93 | 0.86 |
| all_notmap | Akida gate | 0.94 | 0.92 | 0.81 | 0.95 | 0.91 |
| all_notmap | SAD | 0.83 | 0.82 | 0.82 | 0.88 | 0.82 |
| all_notmap | HOG | 0.87 | 0.86 | 0.79 | 0.93 | 0.86 |

Setting all_notmap, the rule with no threshold (fire when the output 'not in the map' is the largest on the 5-frame mean): detected / false wakes

| Gate | cloudy3 | night3 | sunny4 | held-out runs pooled | extended cloudy1 | extended sunny1 | extended runs pooled |
|---|---|---|---|---|---|---|---|
| Akida gate, margin against 'not in the map' | 0.75 / 0.03 | 0.66 / 0.01 | 0.61 / 0.12 | 0.67 / 0.05 | 0.83 / 0.03 | 0.84 / 0.12 | 0.83 / 0.08 |
| SAD, margin against 'not in the map' | 0.60 / 0.04 | 0.52 / 0.02 | 0.53 / 0.06 | 0.55 / 0.04 | 0.51 / 0.04 | 0.66 / 0.08 | 0.60 / 0.06 |
| HOG, margin against 'not in the map' | 0.83 / 0.07 | 0.67 / 0.02 | 0.57 / 0.06 | 0.68 / 0.05 | 0.53 / 0.04 | 0.59 / 0.08 | 0.57 / 0.06 |

Akida gate against SAD and HOG with the same images, separate intervals (above / BELOW / no):

- 1, Akida gate: cloudy3: SAD BELOW, HOG BELOW; night3: SAD BELOW, HOG no; sunny4: SAD no, HOG BELOW; held-out runs pooled: SAD BELOW, HOG BELOW; extended cloudy1: SAD no, HOG BELOW; extended sunny1: SAD BELOW, HOG BELOW; extended runs pooled: SAD BELOW, HOG BELOW
- all, Akida gate: cloudy3: SAD no, HOG no; night3: SAD no, HOG no; sunny4: SAD no, HOG BELOW; held-out runs pooled: SAD BELOW, HOG BELOW; extended cloudy1: SAD no, HOG no; extended sunny1: SAD no, HOG no; extended runs pooled: SAD no, HOG no
- all_notmap, Akida gate, margin against 'not in the map': cloudy3: SAD no, HOG no; night3: SAD no, HOG no; sunny4: SAD no, HOG no; held-out runs pooled: SAD no, HOG no; extended cloudy1: SAD no, HOG no; extended sunny1: SAD no, HOG no; extended runs pooled: SAD no, HOG no
- all_notmap, Akida gate, keyframe outputs only: cloudy3: SAD no, HOG no; night3: SAD no, HOG no; sunny4: SAD no, HOG no; held-out runs pooled: SAD no, HOG no; extended cloudy1: SAD no, HOG no; extended sunny1: SAD no, HOG no; extended runs pooled: SAD no, HOG no
- held-out runs pooled: best HOG row is all, HOG (0.98). Network rows against it: 1, Akida gate 0.62 BELOW; all, Akida gate 0.85 BELOW; all_notmap, Akida gate, margin against 'not in the map' 0.93 no; all_notmap, Akida gate, keyframe outputs only 0.94 no
- extended runs pooled: best HOG row is all, HOG (0.95). Network rows against it: 1, Akida gate 0.66 BELOW; all, Akida gate 0.89 no; all_notmap, Akida gate, margin against 'not in the map' 0.96 no; all_notmap, Akida gate, keyframe outputs only 0.95 no

#### The trained models

Fit on the AKD1000 device model (MapMode.Minimal); agreement of the Akida model with the 4-bit Keras model on the frames of one held-out run;
accuracy of the Akida model on its own training images as seen at inference (keyframe within 2; for the class 'not in the map': named as such).

| Split | Setting | Seed | Images | Steps float + QAT | Processors of 78 | Akida vs Keras: correlation / top-1 | Own keyframes within 2 | All training images within 2 | 'Not in the map' images named so / keyframe images named so | Loss float first -> last | Loss QAT first -> last | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 1 | 0 | 119 | 3000 + 1500 | 4 | 0.9987 / 0.853 | 1.00 | 1.00 | - | 2.80 -> 1.61 | 1.68 -> 1.63 | 8 |
| A | 1 | 1 | 119 | 3000 + 1500 | 4 | 0.9981 / 0.821 | 1.00 | 1.00 | - | 2.81 -> 1.63 | 1.73 -> 1.65 | 8 |
| A | 1 | 2 | 119 | 3000 + 1500 | 4 | 0.9987 / 0.876 | 1.00 | 1.00 | - | 2.75 -> 1.60 | 1.68 -> 1.62 | 9 |
| A | all | 0 | 772 | 19460 + 9730 | 4 | 0.9977 / 0.870 | 1.00 | 0.99 | - | 2.35 -> 1.67 | 1.79 -> 1.71 | 43 |
| A | all | 1 | 772 | 19460 + 9730 | 4 | 0.9978 / 0.865 | 0.98 | 0.99 | - | 2.37 -> 1.67 | 1.78 -> 1.73 | 44 |
| A | all | 2 | 772 | 19460 + 9730 | 4 | 0.9979 / 0.898 | 1.00 | 0.99 | - | 2.31 -> 1.67 | 1.77 -> 1.71 | 49 |
| A | all_notmap | 0 | 1129 | 28460 + 14230 | 4 | 0.9975 / 0.906 | 0.99 | 0.99 | 1.00 / 0.00 | 1.81 -> 1.16 | 1.26 -> 1.20 | 74 |
| A | all_notmap | 1 | 1129 | 28460 + 14230 | 4 | 0.9975 / 0.890 | 1.00 | 1.00 | 1.00 / 0.00 | 1.77 -> 1.16 | 1.27 -> 1.20 | 73 |
| A | all_notmap | 2 | 1129 | 28460 + 14230 | 4 | 0.9975 / 0.898 | 0.99 | 0.98 | 1.00 / 0.01 | 1.77 -> 1.16 | 1.26 -> 1.19 | 73 |
| B | 1 | 0 | 117 | 3000 + 1500 | 4 | 0.9985 / 0.872 | 1.00 | 1.00 | - | 2.70 -> 1.61 | 1.68 -> 1.62 | 9 |
| B | 1 | 1 | 117 | 3000 + 1500 | 4 | 0.9988 / 0.872 | 0.99 | 0.99 | - | 2.80 -> 1.63 | 1.73 -> 1.65 | 8 |
| B | 1 | 2 | 117 | 3000 + 1500 | 4 | 0.9988 / 0.861 | 1.00 | 1.00 | - | 2.75 -> 1.61 | 1.68 -> 1.62 | 6 |
| B | all | 0 | 779 | 19970 + 9990 | 4 | 0.9981 / 0.895 | 1.00 | 0.99 | - | 2.31 -> 1.67 | 1.76 -> 1.70 | 50 |
| B | all | 1 | 779 | 19970 + 9990 | 4 | 0.9981 / 0.877 | 1.00 | 0.99 | - | 2.35 -> 1.67 | 1.77 -> 1.72 | 49 |
| B | all | 2 | 779 | 19970 + 9990 | 4 | 0.9980 / 0.891 | 1.00 | 1.00 | - | 2.30 -> 1.67 | 1.76 -> 1.70 | 50 |
| B | all_notmap | 0 | 1130 | 28970 + 14490 | 4 | 0.9975 / 0.898 | 0.98 | 0.99 | 1.00 / 0.01 | 1.82 -> 1.19 | 1.29 -> 1.23 | 74 |
| B | all_notmap | 1 | 1130 | 28970 + 14490 | 4 | 0.9982 / 0.908 | 1.00 | 0.98 | 0.98 / 0.01 | 1.84 -> 1.20 | 1.30 -> 1.25 | 68 |
| B | all_notmap | 2 | 1130 | 28970 + 14490 | 4 | 0.9978 / 0.879 | 0.98 | 0.99 | 0.99 / 0.01 | 1.84 -> 1.20 | 1.29 -> 1.24 | 68 |

Loss per epoch of every model: `runs/v2/cold2/loss_curves.png`. The target of
a keyframe image is spread over 5 keyframes, so the loss cannot go below 1.47
on those images (about 1.0 on average when the class is added); the curves
flatten at 1.6 to 1.7 and at 1.2.

**What the numbers say.**

- **The network is not better than HOG.** Out of four pooled comparisons with
  the class (two splits, held-out runs and extended path) it is above HOG in
  one, split A held-out runs, and there it is not above SAD given the same
  images. Without the class it is never above HOG, and on split B it is below
  both SAD and HOG.
- **One view** (reference): pooled AUROC 0.60 on split A and 0.62 on split B,
  below HOG on both splits and below SAD on split B.
- **All training runs**: the network goes from 0.60 to 0.97 on split A and
  from 0.62 to 0.85 on split B. Split A: above SAD (0.86), not different from
  HOG (0.96). Split B: below SAD and HOG (both 0.98), with false wakes at 0.35
  against 0.07.
- **With the class "not in the map"**: split A 1.00 [0.99-1.00] with 0.01
  false wakes, above HOG with the same images (0.97 [0.95-0.98]), not
  different from SAD with the same images (0.99 [0.98-1.00]). Split B 0.93
  [0.87-0.97] with 0.20 false wakes, not different from SAD (0.95) or HOG
  (0.96) with the same images. The best HOG row of split B is HOG without the
  class, 0.98 [0.96-0.99] with 0.07 false wakes; the intervals overlap, the
  network's mean is lower.
- **The result depends on the split.** The same recipe gives 0.97 on one pair
  of left-out rooms and 0.85 on the other; SAD and HOG move the other way
  (0.86 and 0.96 on split A, 0.98 and 0.98 on split B).
- **Extended path, pooled**: with the class the network has 0.95 (split A) and
  0.96 (split B), against 0.92 and 0.95 for the best HOG row. No difference by
  the interval rule in any row with all runs. With one view the network is
  below HOG.
- **Same place, different route**: weakly tested, and not solved by any gate.
  Only 57 and 98 frames (split A) and 57 and 105 frames (split B) are in a
  mapped room off the mapped route, and most are at doorways, turning toward a
  room that is not in the map. At the oracle threshold every gate fires on
  more than half of them (network with the class 0.55 and 0.52; HOG 0.59 to
  0.77; SAD 0.67 to 0.97). AUROC of new against these frames alone: network
  with the class 0.81 and 0.85, the highest means, with intervals that overlap
  every other gate with all runs.
- **Recall@1 on known frames**: with all runs the network names the right
  keyframe (within 2) in 0.96, 0.94 and 0.82 of the frames of cloudy3, night3
  and sunny4 on split A; HOG 0.91, 0.86, 0.78; SAD 0.82, 0.84, 0.84. Split B
  is similar. No interval was computed for Recall@1.
- **Rule with no threshold** (fire when "not in the map" wins): on the
  held-out runs the network detects 0.96 of the new frames with 0.03 false
  wakes on split A, and 0.67 with 0.05 on split B. On the extended path 0.72
  with 0.05 and 0.83 with 0.08.
- **The models**: all 18 convert, map on the AKD1000 device model (4 of 78
  processors, `MapMode.Minimal`) and agree with the 4-bit Keras model
  (correlation 0.997 to 0.999; same keyframe named in 0.82 to 0.91 of the
  frames). Own keyframes within 2: 0.98 to 1.00. The images of the class are
  named "not in the map" in 0.98 to 1.00 of the cases and keyframe images in
  0.00 to 0.01.

Limits of this test:

- The class "not in the map" is made of the same kinds of rooms as the
  left-out rooms (part B has a stairs area, a toilet and a two-person office;
  Saarbruecken has a printer area and a toilet). That helps every gate that
  uses it, on both splits. The rooms that only the extended path enters are
  the less favoured test.
- The poses of part B are in another coordinate frame, so its separation from
  part A could not be checked by distance, only by the room labels and by
  eye (`runs/label_check/cold2_notmap.png`).
- The oracle threshold is set on the scored frames. No calibrated threshold.
- One building, one reference run for the keyframes, two splits of the rooms.
- With one view the network names the right keyframe in 0.82 to 0.83 of the
  on-route frames of the extended runs and in 0.36 to 0.51 of the held-out standard
  runs. Recomputed apart, same numbers; the cause was not looked into.
- Not run: the pretrained gate, the VPRTempo-style gate, SALAD, the
  calibrated threshold, `hil_run.py`, energy, the board, the other extended
  runs, the Ljubljana laboratory, a third split.

Files: `runs/v2/cold2/results.md` and `.json`, `labels.md`, `loss_curves.png`,
`scores_A.npz`, `scores_B.npz`, `runs/v2/cold2_{A,B}_{1,all,all_notmap}/seed{0,1,2}/`.

### KITTI, mapped framing (software backend, corrected labels)

Full tables: `runs/v2/kitti_<seq>/mapped_framing.md`. Gate names: **Akida** =
96x64 gate trained from scratch; **Pretrained** = AkidaNet 0.5 edge backbone +
on-chip learning layer. "CPU ms" is the host CPU time of one frame (resize,
features, matching; image already decoded). For the two Akida rows it is the
software backend on the CPU, **not** the chip. The calibrated column is the mean over seeds; ranges are
in the full tables.

Sequence 00 (known 614, new 1561)

| Gate | Seeds | AUROC | 95% interval | False wakes at 90% detected (oracle) | Calibrated: detected / false wakes | CPU ms |
|---|---|---|---|---|---|---|
| HOG 64x32 | 1 | 0.91 | 0.84-0.96 | 0.14 | 0.93 / 0.12 | 0.83 |
| VPRTempo-style | 3 | 0.91 (0.89-0.92) | 0.84-0.96 | 0.20 (0.20-0.22) | 0.90 / 0.18 | 0.97 |
| SAD 64x32 | 1 | 0.89 | 0.83-0.95 | 0.18 | 0.90 / 0.16 | 2.38 |
| Akida | 3 | 0.88 (0.86-0.90) | 0.80-0.94 | 0.37 (0.30-0.49) | 0.95 / 0.56 | 2.65 |
| Pretrained 224x224 | 1 | 0.78 | 0.70-0.85 | 0.54 | 0.98 / 0.59 | 22.97 |

Sequence 05 (known 259, new 1024)

| Gate | Seeds | AUROC | 95% interval | False wakes at 90% detected (oracle) | Calibrated: detected / false wakes | CPU ms |
|---|---|---|---|---|---|---|
| Akida | 3 | 0.90 (0.89-0.92) | 0.79-0.98 | 0.17 (0.14-0.20) | 0.83 / 0.18 | 2.39 |
| HOG 64x32 | 1 | 0.86 | 0.73-0.96 | 0.25 | 0.93 / 0.23 | 0.83 |
| SAD 64x32 | 1 | 0.83 | 0.71-0.93 | 0.37 | 0.82 / 0.26 | 1.80 |
| Pretrained 224x224 | 1 | 0.71 | 0.57-0.84 | 0.65 | 0.87 / 0.40 | 22.80 |
| VPRTempo-style | 3 | 0.68 (0.66-0.70) | 0.52-0.84 | 0.54 (0.53-0.56) | 0.84 / 0.45 | 0.81 |

Sequence 06 (known 270, new 184)

| Gate | Seeds | AUROC | 95% interval | False wakes at 90% detected (oracle) | Calibrated: detected / false wakes | CPU ms |
|---|---|---|---|---|---|---|
| SALAD at 126x126 | 1 | 1.00 | 1.00-1.00 | 0.00 | 0.76 / 0.00 | not timed |
| HOG 64x32 | 1 | 0.98 | 0.96-1.00 | 0.05 | 0.16 / 0.00 | 0.86 |
| SAD 64x32 | 1 | 0.98 | 0.92-1.00 | 0.04 | 0.43 / 0.03 | 1.72 |
| Akida | 3 | 0.93 (0.91-0.94) | 0.84-0.98 | 0.20 (0.14-0.27) | 0.79 / 0.17 | 2.37 |
| VPRTempo-style | 3 | 0.92 (0.91-0.93) | 0.79-0.99 | 0.17 (0.15-0.20) | 0.95 / 0.19 | 0.77 |
| Pretrained 160x160 | 1 | 0.78 | 0.61-0.90 | 0.46 | 0.79 / 0.31 | 16.29 |
| Pretrained 224x224 | 1 | 0.78 | 0.63-0.91 | 0.48 | 0.49 / 0.25 | 20.11 |

Wake fraction `w` at the 90%-detected point (oracle), by share of new frames:

| Sequence | Gate | p_new 0.5 | 0.2 | 0.1 | 0.05 | 0.01 | Relocalization wakes (on known frames) |
|---|---|---|---|---|---|---|---|
| 00 | HOG 64x32 | 0.52 | 0.29 | 0.22 | 0.18 | 0.15 | 7 (2) |
| 00 | VPRTempo-style | 0.55 | 0.34 | 0.27 | 0.24 | 0.21 | 9 (3) |
| 00 | SAD 64x32 | 0.54 | 0.32 | 0.25 | 0.22 | 0.19 | 8 (3) |
| 00 | Akida | 0.64 | 0.48 | 0.42 | 0.40 | 0.38 | 7 (2) |
| 00 | Pretrained 224 | 0.72 | 0.61 | 0.58 | 0.56 | 0.54 | 7 (3) |
| 05 | Akida | 0.54 | 0.32 | 0.25 | 0.21 | 0.18 | 5 (0) |
| 05 | HOG 64x32 | 0.57 | 0.38 | 0.31 | 0.28 | 0.25 | 5 (1) |
| 05 | SAD 64x32 | 0.64 | 0.48 | 0.43 | 0.40 | 0.38 | 4 (1) |
| 05 | Pretrained 224 | 0.78 | 0.70 | 0.67 | 0.66 | 0.65 | 4 (1) |
| 05 | VPRTempo-style | 0.72 | 0.61 | 0.58 | 0.56 | 0.55 | 5 (2) |
| 06 | SALAD at 126 | 0.45 | 0.18 | 0.09 | 0.04 | 0.01 | 3 (2) |
| 06 | HOG 64x32 | 0.47 | 0.22 | 0.14 | 0.09 | 0.06 | 3 (2) |
| 06 | SAD 64x32 | 0.47 | 0.21 | 0.12 | 0.08 | 0.05 | 2 (1) |
| 06 | Akida | 0.55 | 0.34 | 0.27 | 0.23 | 0.20 | 3 (2) |
| 06 | VPRTempo-style | 0.53 | 0.32 | 0.24 | 0.21 | 0.18 | 3 (2) |
| 06 | Pretrained 224 | 0.69 | 0.57 | 0.52 | 0.50 | 0.49 | 2 (1) |
| 06 | Pretrained 160 | 0.68 | 0.55 | 0.50 | 0.48 | 0.46 | 2 (1) |

Relocalization wakes: distance trigger at 200 m, replayed on each sequence's
own poses. The trigger fires on the next frame the gate calls "known", so some
of these wakes land on frames that are really new (the gate missed them).
These counts are for the KITTI query stream, not for a facility.

Energy per detected event: **not measured** for any gate.

What these numbers say, without overreading them:

- **By the interval rule the Akida gate is not better than SAD, HOG or the VPRTempo-style network on any sequence, and none of them is better than it.** On 00 and 05 no pair of gates has separate intervals. On 06 the separate pairs are: SALAD at 126 above Akida, VPRTempo-style and both pretrained gates; HOG and SAD above both pretrained gates.
- In a mostly known environment (p_new 0.01 to 0.1) the wake fraction is close to the false-wake rate. At 90% detected the Akida gate would still wake the descriptor on 18 to 42% of the frames. Whether that saves energy depends on `Eg` and `Ed`, which are not measured.
- The calibrated threshold does not hold its 90% target everywhere. On 06, HOG detects 16% and SAD 43% of the new frames on the remaining 70%, the Akida gate 79% (0.70 to 0.96 by seed). On 00 the Akida gate keeps 95% detected but with 56% false wakes. A threshold from the first part of one drive does not transfer reliably to the rest.
- Seed-to-seed spread of the Akida gate is as large as some differences between gates (false wakes on 00: 0.30 to 0.49).
- The pretrained gate is the weakest of the Akida options and 160x160 is no worse than 224x224 on 06.
- CPU time: HOG and the VPRTempo-style network take under 1 ms per frame on this CPU, SAD about 2 ms. The Akida gate's time on the chip is unknown.

### KITTI, draft framing (fire on a HIGH score), corrected labels [first labels]

Each cell: AUROC / false wakes at 90% of revisits (oracle) / Recall@1 within 2.
Mean over seeds where there are seeds. Full tables with ranges:
`runs/v2/kitti_<seq>/draft_framing.md`.

| Gate | Sequence 00 | Sequence 05 | Sequence 06 |
|---|---|---|---|
| Akida | 0.88 / 0.27 / 0.90 [0.88 / 0.27 / 0.90] | 0.90 / 0.31 / 0.89 [0.93 / 0.19 / 0.91] | 0.93 / 0.21 / 0.98 [0.84 / 0.38 / 0.98] |
| SAD 64x32 | 0.89 / 0.54 / 0.82 [0.90 / 0.52 / 0.82] | 0.83 / 0.56 / 0.71 [0.88 / 0.52 / 0.79] | 0.98 / 0.03 / 0.96 [0.96 / 0.14 / 0.96] |
| HOG 64x32 | 0.91 / 0.32 / 0.83 [0.91 / 0.31 / 0.83] | 0.86 / 0.60 / 0.80 [0.90 / 0.42 / 0.85] | 0.98 / 0.04 / 0.97 [0.99 / 0.02 / 0.97] |
| VPRTempo-style | 0.91 / 0.39 / 0.62 [0.91 / 0.40 / 0.62] | 0.68 / 0.90 / 0.47 [0.77 / 0.83 / 0.59] | 0.92 / 0.32 / 0.78 [0.90 / 0.47 / 0.78] |
| Pretrained 224x224 | 0.78 / 0.61 / 0.63 [0.78 / 0.62 / 0.63] | 0.71 / 0.72 / 0.63 [0.77 / 0.65 / 0.69] | 0.78 / 0.66 / 0.78 [0.78 / 0.71 / 0.78] |
| Pretrained 160x160 | not run | not run | 0.78 / 0.74 / 0.79 [0.79 / 0.72 / 0.79] |
| SALAD at 126x126 | not run | not run | 1.00 / 0.00 / 1.00 [0.99 / 0.00 / 1.00] |

What moved with the corrected labels:

- **Sequence 06 got easier.** The 97 removed frames were "new" frames right after the map ended, which look like the last keyframes. Akida AUROC 0.84 to 0.93, false wakes 0.38 to 0.21. SAD false wakes 0.14 to 0.03.
- **Sequence 05 got harder.** The 98 removed frames had been counted as known and were easy. Akida AUROC 0.93 to 0.90, false wakes 0.19 to 0.31. SAD 0.88 to 0.83. HOG 0.90 to 0.86. VPRTempo-style 0.77 to 0.68. Pretrained 0.77 to 0.71.
- **Sequence 00 did not move** (at most 0.01 in AUROC).

The first version of this README gave one training run on the first labels
(Akida: 0.88 / 0.31 / 0.89 on 00, 0.92 / 0.32 / 0.93 on 05, 0.85 / 0.40 / 0.98 on
06). Those files are in `runs/v1/`. The bracketed values above are the mean of
three seeds on the same first labels, so they differ slightly from that single
run.

### Synthetic change experiment (SYNTHETIC, software backend)

`change_experiment.py`. A patch covering 5, 15, 30 or 50% of the image area is
pasted at a random position on every known query frame. The patch is cut from a
"new" frame of the same sequence. Unchanged frames are the negatives, the same
frames with the patch are the positives. Examples:
`runs/v2/change_synthetic_examples.png`.

Two rules: **plain** (the score against a threshold) and **relative** (the score
minus the usual score of the keyframe the gate picked; the usual score is the
median over calibration frames that picked the same keyframe). Calibration and
test frames are alternating blocks of 10 known frames, because the first 30% of
the query does not pass the same keyframes as the rest. 50 to 81% of the test
frames have a keyframe with a reference; the others fall back to the overall
median.

AUROC / false wakes at 90% detected (oracle), plain rule, by patch area:

| Sequence | Gate | 5% | 15% | 30% | 50% |
|---|---|---|---|---|---|
| 00 | Akida | 0.62 / 0.79 | 0.78 / 0.48 | 0.89 / 0.23 | 0.92 / 0.15 |
| 00 | SAD | 0.58 / 0.77 | 0.71 / 0.48 | 0.80 / 0.32 | 0.91 / 0.16 |
| 00 | HOG | 0.63 / 0.67 | 0.78 / 0.37 | 0.88 / 0.18 | 0.93 / 0.10 |
| 00 | VPRTempo-style | 0.57 / 0.83 | 0.69 / 0.59 | 0.80 / 0.33 | 0.89 / 0.24 |
| 00 | Pretrained 224 | 0.59 / 0.78 | 0.66 / 0.64 | 0.74 / 0.54 | 0.81 / 0.34 |
| 05 | Akida | 0.62 / 0.81 | 0.75 / 0.61 | 0.87 / 0.26 | 0.90 / 0.17 |
| 05 | SAD | 0.56 / 0.81 | 0.65 / 0.62 | 0.75 / 0.49 | 0.86 / 0.35 |
| 05 | HOG | 0.58 / 0.73 | 0.68 / 0.49 | 0.77 / 0.40 | 0.85 / 0.22 |
| 05 | VPRTempo-style | 0.54 / 0.77 | 0.57 / 0.69 | 0.59 / 0.60 | 0.68 / 0.51 |
| 05 | Pretrained 224 | 0.58 / 0.78 | 0.70 / 0.59 | 0.74 / 0.47 | 0.78 / 0.31 |
| 06 | Akida | 0.67 / 0.65 | 0.86 / 0.35 | 0.94 / 0.11 | 0.96 / 0.10 |
| 06 | SAD | 0.62 / 0.74 | 0.82 / 0.45 | 0.98 / 0.07 | 1.00 / 0.00 |
| 06 | HOG | 0.68 / 0.57 | 0.87 / 0.33 | 0.98 / 0.07 | 1.00 / 0.00 |
| 06 | VPRTempo-style | 0.57 / 0.79 | 0.69 / 0.58 | 0.84 / 0.32 | 0.93 / 0.16 |
| 06 | Pretrained 224 | 0.68 / 0.74 | 0.82 / 0.42 | 0.90 / 0.24 | 0.94 / 0.15 |
| 06 | Pretrained 160 | 0.65 / 0.75 | 0.79 / 0.53 | 0.92 / 0.25 | 0.97 / 0.08 |

Same, relative rule:

| Sequence | Gate | 5% | 15% | 30% | 50% |
|---|---|---|---|---|---|
| 00 | Akida | 0.63 / 0.83 | 0.78 / 0.45 | 0.87 / 0.27 | 0.88 / 0.25 |
| 00 | SAD | 0.57 / 0.84 | 0.70 / 0.64 | 0.84 / 0.34 | 0.94 / 0.15 |
| 00 | HOG | 0.62 / 0.81 | 0.78 / 0.51 | 0.92 / 0.17 | 0.98 / 0.05 |
| 00 | VPRTempo-style | 0.56 / 0.82 | 0.69 / 0.61 | 0.77 / 0.38 | 0.83 / 0.28 |
| 00 | Pretrained 224 | 0.64 / 0.78 | 0.73 / 0.62 | 0.83 / 0.46 | 0.90 / 0.26 |
| 05 | Akida | 0.69 / 0.71 | 0.85 / 0.28 | 0.94 / 0.14 | 0.96 / 0.09 |
| 05 | SAD | 0.57 / 0.81 | 0.64 / 0.68 | 0.81 / 0.39 | 0.90 / 0.22 |
| 05 | HOG | 0.59 / 0.75 | 0.72 / 0.59 | 0.84 / 0.32 | 0.92 / 0.16 |
| 05 | VPRTempo-style | 0.55 / 0.77 | 0.60 / 0.71 | 0.64 / 0.66 | 0.69 / 0.58 |
| 05 | Pretrained 224 | 0.61 / 0.78 | 0.74 / 0.40 | 0.73 / 0.47 | 0.78 / 0.39 |
| 06 | Akida | 0.72 / 0.74 | 0.88 / 0.34 | 0.95 / 0.07 | 0.97 / 0.05 |
| 06 | SAD | 0.64 / 0.73 | 0.84 / 0.55 | 0.97 / 0.05 | 1.00 / 0.00 |
| 06 | HOG | 0.71 / 0.75 | 0.90 / 0.27 | 0.98 / 0.03 | 1.00 / 0.00 |
| 06 | VPRTempo-style | 0.59 / 0.81 | 0.70 / 0.64 | 0.87 / 0.34 | 0.93 / 0.18 |
| 06 | Pretrained 224 | 0.69 / 0.67 | 0.83 / 0.36 | 0.91 / 0.27 | 0.95 / 0.11 |
| 06 | Pretrained 160 | 0.68 / 0.74 | 0.80 / 0.68 | 0.92 / 0.24 | 0.96 / 0.10 |

Drop of the Akida gate's score, in standard deviations of its unchanged score:
0.35 / 0.82 / 1.17 / 1.29 on 00, 0.35 / 0.82 / 1.26 / 1.45 on 05, 0.44 / 1.09 /
1.60 / 1.72 on 06 (for 5 / 15 / 30 / 50%). All gates and columns:
`runs/v2/kitti_<seq>/change_synthetic.md`.

Reading, including the negative results:

- **5% patch: no gate detects it** (AUROC 0.54 to 0.72, false wakes 0.57 to 0.84).
- **15% patch: not usable.** Best cases are the Akida gate with the relative rule on 05 (0.85 / 0.28) and HOG with the relative rule on 06 (0.90 / 0.27); everywhere else false wakes are 0.33 or more.
- **30% patch: detection becomes usable for the Akida gate** (AUROC 0.87 to 0.94, false wakes 0.11 to 0.26 plain; 0.07 to 0.27 relative). SAD and HOG are better than it on 06 and worse on 05.
- **50% patch:** Akida 0.90 to 0.96 with 0.10 to 0.17 false wakes. Half the image has to change before the false-wake rate is near 10%.
- **The relative rule is not a reliable gain.** It helps the Akida gate on 05 (15%: 0.75 to 0.85) and slightly on 06, and hurts it on 00 (50%: 0.92 to 0.88). It helps HOG and SAD at 30 and 50% on 00 and 05.
- The VPRTempo-style network is the least sensitive to the patches. On 05 it stays below 0.70 at every size.
- These are one seed per gate, one random patch per frame, and no intervals. They show the trend with patch size, not a ranking of gates.
- A pasted patch is not a real change (moved furniture, a closed door, different lighting). This says how much of the image must differ, not how the gate reacts to real changes.

### Graded perturbation on KITTI: same location, looks somewhat different

`perturb_experiment.py`. Software backend, mapped framing, 5-frame mean. Every
query frame of the sequence (known and new alike) gets the same perturbation,
one kind at a time, at increasing strength. The keyframes and the gates are not
changed. The perturbation is applied to the full-resolution camera image,
before each gate's own resize. Examples: `runs/v2/perturbation_examples.png`.

- **Brightness**: pixel values times a gain, clipped to 0..255.
- **Contrast**: distance of each pixel from the image mean times a factor, clipped.
- **Shift right / down**: the image moved by a fraction of its width / height;
  the empty strip is filled by repeating the edge column / row.

**This test favours the trained gate by construction.** The Akida gate was
trained with augmentations of this kind: random brightness gain (0.25 to 1.3),
gamma (0.6 to 1.6), noise, and random crops (60 to 100% of the height, 51 to
100% of the width), which move the view by up to about a quarter of its width
and a fifth of its height. SAD and HOG have
no training and saw none of this. So a result in favour of the Akida gate here
says that the augmentation did its job, not that the gate is better on
conditions nobody prepared it for.

Two things the augmentation does not cover, and one thing the other gates have
built in:

- No contrast change around the mean was in the training, and no gain above 1.3.
- SAD and the VPRTempo-style gate normalise each image patch to zero mean and
  unit variance, and HOG compares normalised gradient histograms. They are
  invariant to gain and contrast by design, as long as nothing clips. On
  brightness and contrast the test therefore favours **them**.

Run on KITTI 05 (known 259, new 1024) and 06 (known 270, new 184). **Not run
on KITTI 00** (stopped after 4 of 26 conditions to save time; no result file).
SALAD at 126x126: **not run** (it needs the network at every strength). The
pretrained gate is one run per size, without a seed; 160x160 exists only on 06.
The Akida and VPRTempo-style values are the mean over 3 seeds. Full tables with
the bootstrap intervals: `runs/v2/kitti_<seq>/perturbation.md`.

First tested strength with AUROC below 0.8, KITTI 05 / 06.

| Gate | Unperturbed AUROC | Darker (gain, to 0.25) | Brighter (gain, to 2.0) | Lower contrast (to 0.25) | Higher contrast (to 3.0) | Shift right (to 0.30) | Shift down (to 0.30) |
|---|---|---|---|---|---|---|---|
| Akida, trained | 0.90 / 0.93 | not reached / not reached | 2.0 / 2.0 | 0.4 / 0.6 | 3.0 / not reached | 0.3 / 0.2 | 0.3 / not reached |
| SAD | 0.83 / 0.98 | not reached / not reached | not reached / not reached | not reached / not reached | not reached / not reached | 0.1 / 0.3 | 0.05 / 0.1 |
| HOG | 0.86 / 0.98 | not reached / not reached | not reached / not reached | not reached / not reached | not reached / not reached | 0.1 / 0.1 | 0.2 / 0.2 |
| VPRTempo-style | 0.68 / 0.92 | already below / not reached | already below / not reached | already below / not reached | already below / not reached | already below / 0.05 | already below / 0.05 |
| Pretrained 160x160 | not run / 0.78 | not run / already below | not run / already below | not run / already below | not run / already below | not run / already below | not run / already below |
| Pretrained 224x224 | 0.71 / 0.78 | already below / already below | already below / already below | already below / already below | already below / already below | already below / already below | already below / already below |

"Not reached" means the AUROC stayed at or above 0.8 up to the strongest value
tested (in the column head). "Already below" means below 0.8 without any
perturbation.

AUROC against strength, cells KITTI 05 / 06:

Brightness gain (unperturbed = 1.0). AUROC, KITTI 05 / 06.

| Gate | 0.25 | 0.4 | 0.6 | 0.8 | 1.0 | 1.25 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|---|---|
| Akida, trained | 0.82 / 0.80 | 0.89 / 0.91 | 0.90 / 0.92 | 0.90 / 0.93 | 0.90 / 0.93 | 0.89 / 0.90 | 0.86 / 0.86 | 0.78 / 0.71 |
| SAD | 0.83 / 0.98 | 0.83 / 0.98 | 0.83 / 0.98 | 0.83 / 0.98 | 0.83 / 0.98 | 0.83 / 0.98 | 0.83 / 0.97 | 0.84 / 0.96 |
| HOG | 0.87 / 0.98 | 0.86 / 0.99 | 0.86 / 0.98 | 0.86 / 0.98 | 0.86 / 0.98 | 0.85 / 0.98 | 0.84 / 0.98 | 0.81 / 0.95 |
| VPRTempo-style | 0.69 / 0.92 | 0.69 / 0.92 | 0.68 / 0.92 | 0.68 / 0.92 | 0.68 / 0.92 | 0.69 / 0.92 | 0.69 / 0.92 | 0.68 / 0.90 |
| Pretrained 160x160 | not run / 0.41 | not run / 0.55 | not run / 0.67 | not run / 0.72 | not run / 0.78 | not run / 0.78 | not run / 0.77 | not run / 0.71 |
| Pretrained 224x224 | 0.65 / 0.51 | 0.68 / 0.56 | 0.70 / 0.72 | 0.70 / 0.74 | 0.71 / 0.78 | 0.70 / 0.75 | 0.68 / 0.71 | 0.65 / 0.68 |

Contrast factor (unperturbed = 1.0). AUROC, KITTI 05 / 06.

| Gate | 0.25 | 0.4 | 0.6 | 0.8 | 1.0 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|---|---|---|---|
| Akida, trained | 0.57 / 0.66 | 0.66 / 0.66 | 0.83 / 0.77 | 0.88 / 0.89 | 0.90 / 0.93 | 0.89 / 0.88 | 0.83 / 0.87 | 0.75 / 0.86 |
| SAD | 0.83 / 0.98 | 0.83 / 0.98 | 0.83 / 0.98 | 0.83 / 0.98 | 0.83 / 0.98 | 0.83 / 0.98 | 0.83 / 0.98 | 0.84 / 0.98 |
| HOG | 0.86 / 0.98 | 0.86 / 0.98 | 0.86 / 0.98 | 0.86 / 0.98 | 0.86 / 0.98 | 0.85 / 0.98 | 0.85 / 0.97 | 0.86 / 0.96 |
| VPRTempo-style | 0.69 / 0.92 | 0.69 / 0.92 | 0.68 / 0.92 | 0.68 / 0.92 | 0.68 / 0.92 | 0.68 / 0.92 | 0.68 / 0.91 | 0.69 / 0.89 |
| Pretrained 160x160 | not run / 0.45 | not run / 0.51 | not run / 0.59 | not run / 0.68 | not run / 0.78 | not run / 0.79 | not run / 0.77 | not run / 0.68 |
| Pretrained 224x224 | 0.65 / 0.50 | 0.69 / 0.54 | 0.69 / 0.64 | 0.69 / 0.77 | 0.71 / 0.78 | 0.67 / 0.75 | 0.65 / 0.71 | 0.62 / 0.68 |

Shift to the right, fraction of the width (unperturbed = 0.0). AUROC, KITTI 05 / 06.

| Gate | 0.0 | 0.02 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|
| Akida, trained | 0.90 / 0.93 | 0.90 / 0.92 | 0.90 / 0.92 | 0.89 / 0.92 | 0.88 / 0.87 | 0.86 / 0.79 | 0.77 / 0.64 |
| SAD | 0.83 / 0.98 | 0.85 / 0.96 | 0.82 / 0.90 | 0.65 / 0.90 | 0.63 / 0.87 | 0.59 / 0.85 | 0.50 / 0.73 |
| HOG | 0.86 / 0.98 | 0.86 / 0.96 | 0.85 / 0.91 | 0.77 / 0.71 | 0.67 / 0.63 | 0.61 / 0.67 | 0.43 / 0.50 |
| VPRTempo-style | 0.68 / 0.92 | 0.78 / 0.82 | 0.61 / 0.66 | 0.51 / 0.55 | 0.60 / 0.50 | 0.45 / 0.56 | 0.52 / 0.61 |
| Pretrained 160x160 | not run / 0.78 | not run / 0.78 | not run / 0.73 | not run / 0.70 | not run / 0.68 | not run / 0.62 | not run / 0.65 |
| Pretrained 224x224 | 0.71 / 0.78 | 0.69 / 0.78 | 0.68 / 0.72 | 0.64 / 0.68 | 0.63 / 0.65 | 0.61 / 0.60 | 0.57 / 0.62 |

Shift down, fraction of the height (unperturbed = 0.0). AUROC, KITTI 05 / 06.

| Gate | 0.0 | 0.02 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|
| Akida, trained | 0.90 / 0.93 | 0.90 / 0.93 | 0.89 / 0.90 | 0.87 / 0.90 | 0.84 / 0.90 | 0.80 / 0.86 | 0.65 / 0.85 |
| SAD | 0.83 / 0.98 | 0.81 / 0.97 | 0.77 / 0.95 | 0.60 / 0.72 | 0.42 / 0.66 | 0.48 / 0.59 | 0.49 / 0.47 |
| HOG | 0.86 / 0.98 | 0.85 / 0.99 | 0.84 / 0.99 | 0.84 / 0.99 | 0.81 / 0.92 | 0.70 / 0.76 | 0.58 / 0.70 |
| VPRTempo-style | 0.68 / 0.92 | 0.67 / 0.87 | 0.51 / 0.63 | 0.41 / 0.41 | 0.40 / 0.43 | 0.43 / 0.56 | 0.41 / 0.52 |
| Pretrained 160x160 | not run / 0.78 | not run / 0.74 | not run / 0.75 | not run / 0.75 | not run / 0.70 | not run / 0.64 | not run / 0.47 |
| Pretrained 224x224 | 0.71 / 0.78 | 0.68 / 0.77 | 0.63 / 0.77 | 0.64 / 0.73 | 0.61 / 0.66 | 0.61 / 0.58 | 0.59 / 0.51 |

**Where is the Akida gate better than SAD and HOG by the non-overlap rule?**
In one condition out of 52 (26 per sequence):

- **KITTI 05, shift to the right by 20% of the width**: Akida 0.86
  [0.73-0.96], SAD 0.59 [0.46-0.72], HOG 0.61 [0.48-0.72]. The three seeds
  give 0.84, 0.89, 0.86.
- KITTI 06: none.

And the other way round, on KITTI 06 the Akida gate is **below** both with
separate intervals at contrast 0.25 and 0.4 (0.66 against 0.98 and 0.98), and
by a hair at brightness 0.25 (0.80 [0.67-0.92] against SAD [0.92-1.00]).

What else the tables support, as point values only (intervals overlap):

- Shifts: the Akida gate degrades more slowly than SAD and HOG on both
  sequences. It stays at or above 0.8 up to a 15 to 20% shift to the right and
  a 20 to 30% shift down; SAD drops below 0.8 at 5 to 10% down and HOG at 10%
  to the right. On 05 the Akida gate is also separate from SAD alone at shift
  down 10, 15 and 20%, and from HOG alone at shift right 30%.
- Brightness: the Akida gate holds from gain 0.25 to 1.5 and falls below 0.8
  at 2.0 on both sequences. Gain 2.0 is outside its training range and clips
  the bright parts of the image. SAD and HOG do not move.
- Contrast: the Akida gate falls below 0.8 at factor 0.4 (05) and 0.6 (06),
  and on 05 also at factor 3.0. This perturbation was not in its training.
  SAD and HOG do not move.
- Without perturbation nothing changed from the tables above: on 05 the Akida
  gate has the highest point value (0.90 against 0.83 and 0.86), on 06 SAD and
  HOG do (0.98 against 0.93); the intervals overlap on both.
- So the answer depends on the kind of change. For a view that moved, the
  trained gate is the more robust one (and it was trained for it). For a
  change of exposure or contrast, patch normalisation does better than
  augmentation did. Feeding the Akida gate a patch-normalised image is the
  obvious thing to try next; it was **not tried**.

### Pretrained gate (second configuration)

- Runs at **224x224** (`akida_models.akidanet_edge_imagenet_pretrained()`), not at the draft's 96x64. Also run at **160x160** on sequence 06 (file fetched by URL from BrainChip's server; the installed package has no helper for it, so its hash is not checked).
- Learns each keyframe from **one image, with no augmentation**, with Akida's built-in learning rule. No gradient training.
- **Not reproducible run to run.** The learning step has no seed in akida 2.19.3, so the same command gives a slightly different model each time. The values in the tables above are one run. Three runs per configuration are in `VERIFICATION.md`: the AUROC moves by up to 0.04 between runs (sequence 05: 0.71, 0.68, 0.72) and the false-wake rate at 90% detected by up to 0.07 (sequence 06 at 224x224: 0.48, 0.41, 0.41).
- Run on: 00, 05, 06 at 224x224; 06 at 160x160. **Not run**: 160x160 on 00 and 05, GardensPoint.

| Sequence | Input | Keyframes | `num_weights` | Each keyframe image recalls itself | Processors (Minimal) |
|---|---|---|---|---|---|
| 00 | 224x224 | 314 | 91 | 0.96 | 46 of 78 |
| 05 | 224x224 | 185 | 92 | 0.96 | 46 of 78 |
| 06 | 224x224 | 106 | 78 | 0.91 | 46 of 78 |
| 06 | 160x160 | 106 | 112 | 0.99 | 38 of 78 |

The 06 model at 224x224 is the one learned in the first version (the keyframes did not change with
the label correction); its report is `runs/v1/kitti_06_pretrained/train_report.json`.

### Time per frame against the number of stored keyframes (CPU, nothing trained)

SAD and HOG compare a frame with every stored keyframe, so their time grows
with the map. The gate's time is one forward pass; only its output layer
grows. `python scaling_timing.py`, random images, 100 frames timed one at a
time on 4 cores of an Intel Xeon at 2.3 GHz. The gate runs on the Akida
**software backend** with untrained weights: this is CPU time of a simulation,
not the chip.

| Stored keyframes | SAD, ms per frame (median / p95) | HOG, ms per frame (median / p95) | Akida gate on the software backend, ms per frame (median / p95) | Gate parameters | Gate on the AKD1000 device model (MapMode.Minimal) |
|---|---|---|---|---|---|
| 100 | 0.56 / 0.64 | 0.43 / 0.49 | 1.77 / 1.81 | 26052 | 4 of 78 processors |
| 1000 | 3.84 / 4.40 | 0.79 / 0.86 | 1.81 / 2.04 | 142152 | 4 of 78 processors |
| 10000 | 53.85 / 71.24 | 4.15 / 4.41 | 1.85 / 2.88 | 1303152 | 4 of 78 processors |

![time per frame](runs/v3/scaling/timing.png)

- SAD: 0.56, 3.8 and 54 ms. HOG: 0.43, 0.79 and 4.2 ms. Gate on the software
  backend: 1.77, 1.81 and 1.85 ms.
- With 100 keyframes the gate is the slowest of the three on a CPU. With 1,000
  it is faster than SAD. With 10,000 it is faster than both.
- The gate with 10,000 outputs still maps on the AKD1000 device model with 4
  processors. Its parameters grow from 26,052 to 1,303,152.
- SAD and HOG here are the plain NumPy code of `other_gates.py` (every
  keyframe is compared, no index structure).
- Not measured: the time on the chip, and whether a gate with 1,000 or 10,000
  keyframes can be trained to work. Trained gates took 2.1 to 2.8 ms per frame
  on the software backend in the dry runs.

Files: `runs/v3/scaling/timing.md`, `timing.json`, `timing.png`.

### Fit on the AKD1000 device model (`fit_check.py`, `MapMode.Minimal`)

| Network | Processors of 78 | Passes |
|---|---|---|
| Gate (26,052 parameters) | 4 | 1 |
| AkidaNet 0.25, 160x160 | 20 | 1 |
| AkidaNet 0.5, 160x160 | 24 | 1 |
| AkidaNet 0.5, 224x224 | 32 | 1 |
| AkidaNet 1.0, 224x224 | 116 | 2 (does not fit in one pass) |
| AkidaNet 0.5 edge model + learning layer, 224x224 | 46 | 1 |
| AkidaNet 0.5 edge model + learning layer, 160x160 | 38 | 1 |

## Where three claims come from

| Claim | Source | Kind |
|---|---|---|
| The board's power and energy readings include the floor power | BrainChip user guide, `https://doc.brainchipinc.com/user_guide/akida.html`: "displayed numbers include the floor power" | Online documentation |
| The floor power is about 0.9 W | The example outputs on that same page ("Floor power (mW): 914.03", "912.23"). That is BrainChip's board in their example. **Your board's value is unknown** until `check_board.py` reads it. | Online documentation, example only |
| On-chip learning needs 1-bit inputs and 1-bit weights | Same page, "Learning constraints": the layer "must be of type FullyConnected, must have binary weights, must receive binary inputs". Confirmed by a test here on akida 2.19.3: `Model.compile()` raises `ValueError: Only layers receiving binary inputs can be trained.` and `Only layers with binary weights can be trained.` The message comes from the compiled core, not from a docstring. The `akida.FullyConnected` docstring only lists the bit widths the layer accepts for inference. | Online documentation + own test |
| The pretrained AkidaNet edge model exists only at 224x224 | **This was my inference and it was wrong.** The installed helpers (`akida_models/imagenet/model_akidanet_edge.py::akidanet_edge_imagenet_pretrained`, `model_akidanet.py::akidanet_imagenet_pretrained`) only reference 224 files. BrainChip's server (`https://data.brainchip.com/models/AkidaV1/akidanet_edge/`) also has `akidanet_imagenet_160_alpha_50_edge_iq8_wq4_aq4.h5`, and the model zoo page (`https://doc.brainchipinc.com/model_zoo_performance.html`) lists "AkidaNet 0.5 edge 160". | Corrected |

## Mistakes already found. Do not repeat them

1. **Activation scale.** QuantizeML defaults to one activation scale per channel. Akida 1.0 needs one per layer. Without `per_tensor_activations=True` the converted model silently disagrees with the Keras model (correlation 0.40 instead of 0.999). `train_gate.py` checks the correlation after every conversion and stops below 0.99.
2. **Softmax, small crops, hard labels.** The first gate used them and was at chance (AUROC 0.53 to 0.58).
3. **Processor count.** The default mapping (`AllNps`) spreads a model over all processors, so "77 of 78" did not mean the chip was full. Use `akida.MapMode.Minimal` to measure the fit.
4. **Statistics before mapping.** After mapping to the virtual AKD1000, `forward()` fails with "An actual hardware device is required".
5. **Night.** The night failure is not caused by 4-bit quantization or by the chip. The float model fails the same way.
6. **Pretrained weights.** They can be downloaded when `data.brainchip.com` is reachable.
7. **Software only.** Power, latency and board-against-backend agreement are unknown.
8. **The board's energy statistic includes its floor power.** Do not compare it with a GPU number that has idle power subtracted. `hil_run.py` stores both the total and the above-floor value; `energy_report.py --above-idle` uses above-idle on both sides.
9. **On-chip learning needs binary inputs and binary weights.** The gate trained from scratch (4-bit) cannot learn on chip as it is. The pretrained edge model can.
10. **SALAD has a minimum input size** of 126x126.
11. **Newest `akida_models` loading the edge model** prints a warning about an older version. It still loads and converts.
12. **Query frames right after the map ends.** They are within 100 frames of the last keyframes and must be excluded (see the label section). The first version did not, and it moved the AUROC by up to 0.09.
13. **One training run is not a result.** The Akida gate's false-wake rate changes by up to 0.19 between seeds.
14. **A threshold set on the scored frames is an oracle.** Report the calibrated one next to it, and score it only on frames it was not chosen on.
15. **"Only published at 224x224" was an inference from the installed package**, not a fact. Check the server listing.
16. **The pretrained gate has no seed.** One run is one draw; repeat it before quoting a number.
17. **Correlation 0.998 is not top-1 agreement.** The Akida model and the Keras 4-bit model pick a different keyframe on 11 to 18% of the query frames. The gate score is unaffected (AUROC within 0.004).

## Step by step

All commands run from this folder.

### 1. Environment

```bash
bash setup_env.sh
source .venv/bin/activate
```

Needs Python 3.11 (the numbers here were made with 3.11.18 on Linux x86_64).
Installs the exact versions of `requirements.lock.txt` (128 packages, written
with `pip freeze`). On another platform, `bash setup_env.sh requirements.txt`
installs only the top-level pins (akida
2.19.3, cnn2snn 2.19.3, quantizeml 1.2.5, akida-models 1.14.2, TensorFlow
2.19.1, tf-keras 2.19.0) and runs `selftest.py`. Expected last line:
`all checks passed`.

### 2. Data

The three datasets of the board runs and of the handoff (`HANDOFF.md`) in one
command, and the check that they are in place:

```bash
bash get_data.sh              # GardensPoint, COLD (15 runs), St Lucia (4 traverses): 690 MB kept in data/
python check_data.py          # every folder with its number of frames; last line DATA OK
```

**Where the data comes from.** No dataset file is in this repository; `data/`
is ignored by git. Images with dataset frames (the contact sheets of
`runs/label_check/`, the example sheets of the synthetic and perturbation
experiments) are not in the repository either: the scripts named next to them
in this file write them again.

| Dataset | Source used here | Authors, reference | License as found (December 2026) |
|---|---|---|---|
| GardensPoint Walking | 32 MB archive hosted by TU Chemnitz (`tu-chemnitz.de/etit/proaut/datasets/GardensPoint_Walking.zip`) | A. Glover, Queensland University of Technology, "Day and night with lateral pose change datasets", 2014 (Zenodo 4590133) | Not confirmed: the Zenodo record could not be opened from the machine used here. Check it before redistributing images. |
| COLD (Freiburg, Saarbruecken) | `cas.kth.se/COLD`, one archive per run | A. Pronobis and B. Caputo, "COLD: COsy Localization Database", IJRR 28(5), 2009 | The site states no license. It asks for a citation of the paper. |
| St Lucia Multiple Times of Day | Hugging Face mirror `medwa126/UQStLuciaMultipleToD` | A. Glover, W. Maddern, M. Milford, G. Wyeth, "FAB-MAP + RatSLAM: Appearance-based SLAM for Multiple Times of Day", ICRA 2010 | Listed as CC BY-NC 3.0 in Research Data Australia (record 448380, seen through a web search only). The mirror states no license. |
| KITTI odometry | `cvlibs.net` archive, read by `prep_kitti.py` | A. Geiger, P. Lenz, R. Urtasun, CVPR 2012 | CC BY-NC-SA 3.0 |

GardensPoint Walking alone (`bash get_data.sh gardens` does the same). The copy
used here is the 32 MB archive of TU Chemnitz (200 frames per traverse, 960x540):

```bash
mkdir -p data/gardenspoint && cd data/gardenspoint
curl -LO https://www.tu-chemnitz.de/etit/proaut/datasets/GardensPoint_Walking.zip
unzip GardensPoint_Walking.zip        # gives day_left/, day_right/, night_right/
cd ../..
```

Exact paths:

```
data/gardenspoint/day_left/Image000.jpg    ... Image199.jpg
data/gardenspoint/day_right/Image000.jpg   ... Image199.jpg
data/gardenspoint/night_right/Image000.jpg ... Image199.jpg
```

KITTI odometry, left camera, grayscale:

```bash
python prep_kitti.py                  # sequence 06 only: 1101 frames, 289 MB, about 2 minutes
python prep_kitti.py --seq 00 05 06   # all three: 8403 frames, 2.1 GB, about 13 minutes
```

It reads the index of the 23 GB archive and fetches only the needed images.

St Lucia Multiple Times of Day: `bash get_stlucia.sh 100909_0845 100909_1000 100909_1210 100909_1410`
(about 600 MB of download, 221 MB kept). Details: step 13.

Optional, not downloaded and not run: **Nordland** (the same railway in four
seasons). Put one folder per season under `data/nordland/` and add a protocol
function next to `gardens_protocol` in `gatelib.py`.

### 3. Check that the draft's numbers reproduce (first thing to do)

```bash
python check_reproduction.py --saved-models
```

About 20 seconds, no training. Expected: the "Akida model" and "SAD baseline"
rows of the GardensPoint tables, then `16 of 16 table cells are the same at 2
decimals` and `REPRODUCED`.

Full check, retrains both folds with the original script, about 10 minutes:

```bash
python gate.py data/gardenspoint runs/gardens_repro
python check_reproduction.py runs/gardens_repro/results.json
```

If the quick check fails, the images or their decoding differ from the first
round.

**Result here.** Quick check: `16 of 16 table cells are the same at 2
decimals`, largest difference 0.0000, `REPRODUCED`. Full check: `8 of 32 table
cells are the same`, largest difference 0.17, `NOT REPRODUCED`. The 8 equal
cells are the SAD rows. So the images are the draft's images and the saved
models are the draft's models, but training again in this environment gives a
different model (`gate_A.fbz` differs from `draft_reference/gate_A.fbz`), and
the draft's numbers are those of one training run. Output:
`runs/v2/gardens_repro/results.json`.

| day_right, Akida model, folds A / B | Draft | Retrained here |
|---|---|---|
| Recall@1 within 2 | 0.79 / 0.75 | 0.83 / 0.74 |
| AUROC single frame | 0.85 / 0.80 | 0.89 / 0.76 |
| AUROC 5-frame mean | 0.93 / 0.88 | 0.95 / 0.84 |
| False wakes at 90% of revisits (draft framing) | 0.19 / 0.46 | 0.09 / 0.63 |

Night, Akida model: AUROC 5-frame 0.68 / 0.43 in the draft, 0.70 / 0.37 here.
Training is deterministic inside one environment: `train_gate.py --seed 0` on
fold A gives the same file as `gate.py` here, byte for byte.

### 4. Fit check

```bash
python fit_check.py draft_reference/gate_A.fbz
```

Expected: `gate: (4, 1)` and the AkidaNet rows of the fit table.

### 5. Check the labels

```bash
python check_labels.py --seq 06                   # counts, leakage test, contact sheet
python check_labels.py --seq 06 --first-version   # the same on the first labels: the leakage test fails
```

Expected: `LEAKAGE TEST: PASS`. Without `--seq` it checks 00, 05 and 06, which need
`python prep_kitti.py --seq 00 05 06` first. A sequence that is not downloaded gives
`error: KITTI sequence 00 is not in ... Download it with: python prep_kitti.py --seq 00`.

Then the pipeline checks (about 1 minute, no training):

```bash
python verify_pipeline.py --seq 06
```

Expected last line: `20 passed, 0 failed`. What each check does is in `VERIFICATION.md`.

### 6. Train on KITTI, three seeds

```bash
for k in 0 1 2; do python train_gate.py --dataset kitti --seq 06 --seed $k --out runs/v2/kitti_06/seed$k; done
```

About 5 minutes per run on a laptop CPU. Each prints the Akida-against-Keras
correlation (must be above 0.99; the nine runs here gave 0.9973 to 0.9985) and
the processor count, and writes the loss per epoch, the accuracy on the
keyframes and the layer activity to `train_report.json`. Training is
deterministic: the same seed gives a byte-identical `gate.fbz` (checked for all
nine models, and in a fresh environment), so this command leaves the models in
the repo unchanged.

### 7. Pretrained gate

```bash
python gate_pretrained.py --dataset kitti --seq 06 --out runs/v2/kitti_06/pretrained_224
python gate_pretrained.py --dataset kitti --seq 06 --size 160 --out runs/v2/kitti_06/pretrained_160
```

How it works, as checked against akida 2.19.3:

- The ImageNet classifier is removed (`model.pop_layer()`) and replaced with `akida.FullyConnected(units=keyframes, activation=False)`, 1-bit weights.
- `model.compile(akida.AkidaUnsupervised(num_weights, num_classes, learning_competition))`. `num_weights` is 1.2 times the mean number of spikes entering the layer and cannot exceed 2048.
- One `model.fit(image, keyframe_index)` call per keyframe. `model.add_classes(1)` adds a neuron and keeps the earlier ones.

Adding one keyframe later (run in the first version, files in `runs/v1/`):

```bash
python gate_pretrained.py --dataset kitti --seq 06 --hold-out 1 --out runs/x_holdout
python add_keyframe.py --model runs/x_holdout/gate_edge.fbz --image data/kitti/sequences/06/image_0/000546.png --out runs/x_holdout/gate_edge_plus1.fbz
```

It printed `keyframes: 105 -> 106` and `the image now selects the new keyframe: True`.

### 8. All gates, both framings, and the synthetic experiment

```bash
python mapped_eval.py --seq 06          # writes runs/v2/kitti_06/mapped_framing.md, draft_framing.md, scores/
python change_experiment.py --seq 06    # writes runs/v2/kitti_06/change_synthetic.md  (SYNTHETIC)
```

`mapped_eval.py` scores what is in the folder, so its table depends on what you have:

- the three seed models are in the repo;
- the pretrained rows need step 7 first (the `gate_edge.fbz` files are 2.4 MB each and not in the repo);
- the SALAD row needs `runs/v1/salad_126_kitti_06_cpu/descriptors.npz`, which is not in the repo. Make it with
  `python salad_measure.py --salad-repo ../salad --dataset kitti --seq 06 --size 126 --device cpu --out runs/v1/salad_126_kitti_06_cpu` (step 11).

Both scripts overwrite the tables in `runs/v2/kitti_06/`. Use `git diff` to see what changed, `git checkout runs/v2` to go back.

### 9. Dry run without the board

```bash
python hil_run.py --dataset kitti --seq 06 --model runs/v2/kitti_06/seed0/gate.fbz --out runs/v2/dry_kitti_06
```

First line: `backend: software (no Akida device found)`. The sequence is
replayed at 10 fps (`--fps 0` runs as fast as possible). The default is
`--framing mapped`. With no `--threshold`, the threshold is chosen after the run
on its first 30% of frames (the calibration part) and saved in `results.json`.
`--framing draft` gives the old behaviour (fire on HIGH, oracle threshold).

Output of the three dry runs here (seed 0). The threshold is chosen on the first 30% of the frames. "Whole query"
counts include those frames; "after calibration" leaves them out and is the honest value.

| Sequence | Threshold | Wakes `new_or_changed` | Wakes `relocalize` | Detected, whole query | Detected, after calibration | False-wake rate, whole / after |
|---|---|---|---|---|---|---|
| 00 | 6.514 | 1870 | 6 | 1467 of 1561 (0.94) | 975 of 1014 (0.96) | 0.52 / 0.52 |
| 05 | 5.291 | 1014 | 4 | 952 of 1024 (0.93) | 746 of 795 (0.94) | 0.24 / 0.22 |
| 06 | 6.174 | 192 | 3 | 142 of 184 (0.77) | 81 of 116 (0.70) | 0.09 / 0.09 |

Median time per frame on this CPU (software backend, not the chip): read and decode 3.8 to 4.4 ms, resize 1.8 to
1.9 ms, `predict()` 2.4 to 2.5 ms, host logic 0.05 ms.

**GardensPoint day (keyframes `day_left`, query `day_right`): an ORACLE threshold.**
GardensPoint has no calibration split. In fold A the first 30% of the query
(60 frames) are all known, so there is no new frame to set a threshold on; in
fold B they are all new, so the false-wake rate of a threshold cannot be
checked. The dry run therefore uses `--oracle-threshold`: the threshold is set
after the run on the same 200 frames it is scored on, to detect 90% of the new
frames. It is written to `results.json` with `"threshold_kind": "oracle"`, and
every later run that takes it with `--threshold-from` prints it as `ORACLE
threshold of the software run ...`. **The detected and false-wake rates at this
threshold are not results.** The GardensPoint board run is for energy, speed
and the board-against-software agreement.

```bash
python hil_run.py --dataset gardens --fold A --query day_right --oracle-threshold --out runs/v2/dry_gardens_A
python hil_run.py --dataset gardens --fold B --query day_right --oracle-threshold --out runs/v2/dry_gardens_B
```

The model is the draft's saved one (`draft_reference/gate_A.fbz`, `gate_B.fbz`,
set in `config.yaml` under `models`), which reproduces the draft's numbers
exactly (step 3). 20 s per fold at 10 fps. Output here:

| Fold | Model | ORACLE threshold | Wakes `new_or_changed` | Wakes `relocalize` | AUROC [95% interval] | At the oracle threshold: detected / false-wake rate |
|---|---|---|---|---|---|---|
| A | `draft_reference/gate_A.fbz` | 4.3450 | 115 of 200 | 0 | 0.93 [0.87-0.98] | 90 of 100 / 0.25 |
| B | `draft_reference/gate_B.fbz` | 5.1086 | 112 of 200 | 0 | 0.88 [0.66-1.00] | 90 of 100 / 0.22 |

GardensPoint has no odometry, so the relocalization trigger counts frames
(200); on a 200-frame query it does not fire. `night_right` is left out of the
board runs: the gate does not work on it (see the tables above).

Any folder of frames or a video works too, without labels and so without metrics:

```bash
python hil_run.py --dataset folder --source my_video.mp4 --model runs/v2/kitti_06/seed0/gate.fbz --threshold 6.17 --out runs/video
```

Without poses the relocalization trigger counts frames (`relocalize: frames`).

### 10. With the board connected: pre-flight checklist

The five board runs of GardensPoint, COLD and St Lucia in one command: step 18 and
`BOARD_CHECKLIST.md`. This step is the longer, KITTI-based checklist.

Nothing in this step has run on hardware. The expected outputs marked "unknown"
are what you will be measuring. Every board problem below prints one line
starting with `error:` or `note:`; none should end in a Python stack trace
(checked with a simulated device, see `VERIFICATION.md`).

**The day before, without the board** (all verified from a clean clone):

| # | Command | Expected |
|---|---|---|
| a | `git pull && bash setup_env.sh && source .venv/bin/activate` | last lines `all checks passed`, `Environment ready` (about 3 minutes) |
| b | `python prep_kitti.py` | `done: data/kitti` (1101 frames, about 2 minutes) |
| c | `python verify_pipeline.py --seq 06` | `20 passed, 0 failed` |
| d | `python hil_run.py --dataset kitti --seq 06 --model runs/v2/kitti_06/seed0/gate.fbz --out runs/v2/dry_kitti_06` | `backend: software (no Akida device found)`, `threshold 6.1737...`, `wakes by reason: {'new_or_changed': 192, 'relocalize': 3}`, `142 of 184 events detected` |

| e | Put the GardensPoint images in `data/gardenspoint/` (step 2), then `python check_reproduction.py --saved-models` | `16 of 16 table cells are the same at 2 decimals`, `REPRODUCED` |
| f | `python hil_run.py --dataset gardens --fold A --query day_right --oracle-threshold --out runs/v2/dry_gardens_A` | `backend: software (no Akida device found)`, `model: .../draft_reference/gate_A.fbz  input 96x64  outputs 100`, `threshold 4.3449... (ORACLE threshold: ...)`, `wakes by reason: {'new_or_changed': 115}  (115 of 200 frames, w = 0.575)`, `90 of 100 events detected, false-wake rate 0.25` |
| g | The same with `--fold B` and `--out runs/v2/dry_gardens_B` | `gate_B.fbz`, `threshold 5.1085... (ORACLE threshold: ...)`, `{'new_or_changed': 112}`, `90 of 100 events detected, false-wake rate 0.22` |

The model `runs/v2/kitti_06/seed0/gate.fbz`, the draft's models and the dry
runs' `results.json` files (`runs/v2/dry_kitti_06`, `dry_gardens_A`,
`dry_gardens_B`) are in the repo, so (d), (f) and (g) are checks, not
requirements. The GardensPoint images are not in the repo: (e) is required
before the GardensPoint board runs.

**Install (not verifiable here).** The AKD1000 PCIe board needs BrainChip's
kernel driver (`github.com/Brainchip-Inc/akida_dw_edma`). Follow the board's
quick-start guide. Then `lsmod | grep akida` should list the module and
`ls -l /dev/akida*` should show a device node your user can read and write.

**With the board, in this order:**

| # | Command | Expected |
|---|---|---|
| 1 | `python check_board.py` | `device 0: version BC.00.000.002, ..., 78 neural processors` and `power meter: available, floor power <number> mW`. Write the floor power down. `No Akida device found` (exit code 1): driver or permissions. `power meter: not available`: the run still works, energy will say "not measured". |
| 2 | `python hil_run.py --dataset kitti --seq 06 --model runs/v2/kitti_06/seed0/gate.fbz --backend board --fps 0 --limit 50 --threshold 6.1737 --out runs/v2/board_smoke` | A 50-frame smoke test. First line `backend: board (BC.00.000.002)`. A `note:` that 50 frames cannot be scored. `board statistics: {...}` with `fps`, and `energy_mJ_per_frame` if the meter works. `board against software:` top-1 agreement (hoped: 1.0). |
| 3 | `python hil_run.py --dataset kitti --seq 06 --model runs/v2/kitti_06/seed0/gate.fbz --backend board --threshold-from runs/v2/dry_kitti_06/results.json --out runs/v2/board_kitti_06` | The real run, 55 s at 10 fps. If the chip matches the software backend: the same `192` + `3` wakes and `142 of 184` as the dry run. `fps_achieved` 10.0 and `frames_late` 0 in `results.json`. Energy, chip rate and agreement: unknown. |
| 4 | Set `board: map_mode: Minimal` in `config.yaml`, repeat 3 with `--out runs/v2/board_kitti_06_minimal` | Same wakes. Power and speed probably differ. |
| 4a | `python hil_run.py --dataset gardens --fold A --query day_right --backend board --threshold-from runs/v2/dry_gardens_A/results.json --out runs/v2/board_gardens_A` | GardensPoint day, fold A, the draft's saved model, 20 s at 10 fps. `backend: board (BC.00.000.002)`, `model: .../draft_reference/gate_A.fbz  input 96x64  outputs 100`, `threshold: 4.34498... (ORACLE threshold of an earlier run)`. If the chip matches the software backend: `wakes by reason: {'new_or_changed': 115}  (115 of 200 frames, w = 0.575)`, AUROC 0.93, `90 of 100 events detected, false-wake rate 0.25`, then the `note: oracle threshold: ...` line. `fps_achieved` 10.0, `frames_late` 0. **What this run is for, all unknown:** `board statistics` (`fps`, `energy_mJ_per_frame`, floor power) and `board against software` (top-1 agreement, hoped 1.0). |
| 4b | `python hil_run.py --dataset gardens --fold B --query day_right --backend board --threshold-from runs/v2/dry_gardens_B/results.json --out runs/v2/board_gardens_B` | Fold B, `gate_B.fbz`. `threshold: 5.10855... (ORACLE threshold of an earlier run)`, `{'new_or_changed': 112}  (112 of 200 frames, w = 0.560)`, AUROC 0.88, `90 of 100 events detected, false-wake rate 0.22`. Energy, chip rate, agreement: unknown. |
| 4c | Optional: repeat 4a and 4b with `board: map_mode: Minimal` and `--out runs/v2/board_gardens_A_minimal`, `..._B_minimal` | Same wakes. The draft's "4 of 78 processors" statement is for `Minimal`. |
| 5 | `python energy_report.py --gate-run runs/v2/board_kitti_06 --salad <GPU run> --out runs/v2/board_kitti_06` | Needs step 11 first. Without it: `Ed = None`, `missing: descriptor energy per frame`. |
| 6 | `python gate_pretrained.py --dataset kitti --seq 06 --hold-out 1 --out runs/x_holdout` then `python add_keyframe.py --model runs/x_holdout/gate_edge.fbz --image data/kitti/sequences/06/image_0/000546.png --backend board --out runs/x_holdout/plus1.fbz` | Optional: on-chip learning. `learning on the board: ...`, `keyframes: 105 -> 106`, `the image now selects the new keyframe: True`. Never run on hardware. |
| 7 | `python on_chip.py draft_reference/gate_A.fbz data/gardenspoint` | Optional second opinion from the first-round script. Needs the GardensPoint images. It is unchanged and has no error handling: without the images it stops with a `FileNotFoundError`, and it assumes the power meter exists. |

`--backend board` fails with a message instead of silently falling back to
software. `--threshold-from` refuses a file made with the other framing or
without a threshold, and says which kind of threshold it took (calibrated or
ORACLE).

**GardensPoint on the board (rows 4a to 4c).** The threshold is an oracle one
from the software dry run, so the wake counts, the detected rate and the
false-wake rate of these runs only tell you whether the chip decides like the
software backend. The numbers to take from them are the energy per frame, the
chip's frame rate, the latency parts and the board-against-software agreement.
`energy_report.py --gate-run runs/v2/board_gardens_A ...` works on these runs
too, but its energy per detected event then rests on an oracle threshold and
must be labelled so. `night_right` is not part of the board runs.

**Mapping mode.** `hil_run.py` and `add_keyframe.py` map with `board: map_mode`
from `config.yaml` and write the mode into `results.json`. The default is
`AllNps`, because that is Akida's own default and what `on_chip.py` uses, so
the two scripts can be compared. On the AKD1000 device model the gate takes 77
processors with `AllNps` and 4 with `Minimal`. `Minimal` is the mode behind the
"4 of 78 processors" statement. Which one uses less energy per frame is
unknown, so run both (rows 3 and 4) and report the one you use.

**What the timing columns mean.** `frames.csv` logs each part of a frame
separately: `read_ms` (file read and decode, which a camera would replace),
`resize_ms` (RGB conversion and bilinear resize on the host), `infer_ms` (one
`predict()` call), `logic_ms` (largest output, 5-frame mean, decision) and
`hook_ms`. On the board `infer_ms` is transfer to the device, chip inference and
read-back together; the host cannot split them. The chip's own rate is `fps`
in `board statistics`. Compare the two: the difference is transfer overhead.

### 11. The heavy descriptor on the GPU

```bash
git clone https://github.com/serizba/salad ../salad
pip install -r requirements-gpu.txt
python salad_measure.py --salad-repo ../salad --dataset kitti --seq 06 --out runs/v2/salad_kitti_06
python salad_measure.py --salad-repo ../salad --dataset kitti --seq 06 --size 126 --out runs/v2/salad_126_kitti_06
```

The first run downloads the SALAD checkpoint (`dino_salad.ckpt`, 352 MB) and
DINOv2 through torch.hub. If torch.hub cannot reach GitHub, clone
`https://github.com/facebookresearch/dinov2` and add `--dinov2-repo ../dinov2`.
Frames are processed one at a time at 322x322. GPU power comes from NVML.

### 12. Energy per detected event and the utility criterion

```bash
python energy_report.py --gate-run runs/v2/board_kitti_06 --salad runs/v2/salad_kitti_06 --out runs/v2/board_kitti_06
python energy_report.py --gate-run runs/v2/board_kitti_06 --salad runs/v2/salad_kitti_06 --above-idle --out runs/v2/board_kitti_06
```

Prints `w` (both wake reasons counted), `Eg`, `Ed`, whether
`Eg < (1 - w) * Ed`, and the energy per detected event. The first form uses
total energy on both sides. The second subtracts the board's floor power and the
GPU's idle power.

### 13. St Lucia: the same route under real, different conditions

Run here on four traverses of one day. Results: "St Lucia, mapped framing" above.

**The dataset.** St Lucia Multiple Times of Day (Glover et al., ICRA 2010): one
17.6 km suburban route in Brisbane driven ten times, at five times of day, and
again two weeks later. Forward webcam on the car roof, 640x480, colour. Each
traverse is one compressed video of about 150 MB (about 20,000 frames) and
`fGPS.txt`, one `latitude,longitude` line per video frame. The video header
says 15 fps; the dataset's `frame_log.txt` gives 12.7 fps. The GPS receiver
updates once per second and the latitude is stored without its minus sign
(this mirrors the map and changes no distance and no heading difference).
All ten traverses together are 1.55 GB.

**Getting it.** From the Hugging Face mirror
(`huggingface.co/datasets/medwa126/UQStLuciaMultipleToD`), one traverse at a
time; the video is deleted as soon as its frames are extracted:

```bash
bash get_stlucia.sh 100909_0845 100909_1000 100909_1210 100909_1410
```

This is what was run here. Kept per traverse: the frames of the first 4 km,
every second video frame (6.3 fps), **one copy at 320x240** (half the camera
resolution), and `fGPS.txt`. Every gate resizes from that copy; the largest
input any of them needs is 224x224 (pretrained gate), SALAD needs 126x126.
On disk: 221 MB for the four traverses (2,139 to 2,434 frames each), in
`data/stlucia/`, not committed. Other traverses in the mirror: `110909_1545`,
`180809_1545`, `190809_0845`, `190809_1410`, `210809_1000`, `210809_1210`.

If you have the files already, put one folder per traverse with one video and
its GPS file and run `python prep_stlucia.py`:

```
data/stlucia/100909_0845/webcam_video.avi     <- map (keyframes)
data/stlucia/100909_0845/fGPS.txt
data/stlucia/100909_1410/webcam_video.avi     <- query
data/stlucia/100909_1410/fGPS.txt
```

**How it fits the protocol.**

- Every traverse covers the whole route, so keyframes from the whole map
  traverse would leave no new frame. As on GardensPoint there are two folds:
  keyframes come from one part of the map traverse (`100909_0845`; A: 0 to
  2000 m, B: 2000 to 4000 m, one keyframe every 5 m of travel, 340 and 332
  keyframes), and the query is the whole 4 km of a later traverse.
- Labels from GPS (`gatelib.stlucia_protocol`). **Known**: a keyframe within
  10 m, driven in the same direction (heading within 30 degrees). **New**: no
  keyframe within 25 m. **Excluded**: in between, or a keyframe within 10 m but
  only with another heading. The radii are wider than KITTI's 5 m because this
  GPS is good to a few metres only. All of these are in `config.yaml`.
- There is no temporal guard: the keyframes and the query are different drives.
- The first 4 km drive some streets twice, so a query frame can be known in
  both folds (703 of 2,229 frames at 14:10).

**Commands.**

```bash
python prep_stlucia.py            # only if you placed videos yourself
python prep_stlucia.py --check    # label counts per fold and query, contact sheets in runs/label_check/stlucia_*.png
bash run_stlucia.sh               # the two above, then 3 seeds and 3 pretrained repeats per fold, then stlucia_eval.py
```

`run_stlucia.sh` took about 1 hour here on 4 CPU cores. `prep_stlucia.py`
prints how it read the GPS file and stops, writing nothing, if the result is
not a plausible drive. Output here, per traverse: `one line per video frame`,
track 17.64 to 17.67 km, median speed while moving 40 to 44 km/h.

Label counts here (`prep_stlucia.py --check`):

| Fold | Query | Keyframes | Query frames | Known | New | Excluded: band | Excluded: heading | Median distance, known frame to its keyframe |
|---|---|---|---|---|---|---|---|---|
| A | 10:00 | 340 | 2260 | 1451 | 771 | 23 | 15 | 2.2 m |
| A | 12:10 | 340 | 2139 | 1419 | 691 | 22 | 7 | 2.8 m |
| A | 14:10 | 340 | 2229 | 1408 | 785 | 25 | 11 | 2.0 m |
| B | 10:00 | 332 | 2260 | 1427 | 769 | 36 | 28 | 2.6 m |
| B | 12:10 | 332 | 2139 | 1312 | 703 | 50 | 74 | 2.5 m |
| B | 14:10 | 332 | 2229 | 1502 | 670 | 40 | 17 | 2.3 m |

Contact sheets: `runs/label_check/stlucia_<fold>_<query>.png` (top: query
frame, bottom: its keyframe). Almost all known pairs show the same place under
different light. About one pair per sheet, 6 to 9 m apart at a junction, does
not clearly show the same view: a small share of label noise remains. The
heading limit was tightened from 60 to 30 degrees after looking at the first
sheet and before any metric was computed (it moves about 11 frames per fold
from known to excluded). SALAD at 126x126 separates known from new with AUROC
1.00 on every fold and query, which is the strongest evidence that the labels
are right.

SALAD at 126x126 as a gate (optional; needs the GPU environment and the clones
of step 11; on a CPU it takes about 5 minutes per fold and query):

```bash
for F in A B; do for Q in 100909_1000 100909_1210 100909_1410; do
  python salad_measure.py --salad-repo ../salad --dataset stlucia --fold $F --query $Q --size 126 --device cpu \
    --out runs/v2/stlucia_$F/salad_126_$Q
done; done
python stlucia_eval.py            # picks the descriptor files up
```

Optional dry run of the host loop on one traverse (also the board command with
`--backend board`; **not run**):

```bash
python hil_run.py --dataset stlucia --fold A --query 100909_1410 --model runs/v2/stlucia_A/seed0/gate.fbz --oracle-threshold --out runs/v2/dry_stlucia_A
```

In fold A the first 30% of the query is all known, so there is no calibrated
threshold (as on GardensPoint). With several traverses a cleaner choice
exists: take the threshold of one query traverse for a run on another. **Not
tried.**

To try other values without editing `config.yaml`, copy it and point to the
copy: `GATE_CONFIG=my_config.yaml python prep_stlucia.py --force`. A gate
trained with one setting of `folds` or `keyframe_spacing_m` does not fit
another; `stlucia_eval.py` stops and says so.

Not run on St Lucia: the other six traverses (other days, 15:45), the route
beyond the first 4 km, the calibrated threshold, `hil_run.py`, the pretrained
gate at 160x160, energy.

### 14. COLD: several real views per keyframe, tested on a run never seen

Run here. Results: "COLD, mapped framing" above.

**The question.** On GardensPoint and St Lucia every keyframe was learned from
one image, and the gate did not hold up when the place looked different. Here
each keyframe gets images from several runs made on other days under other
light, and the test is a run under a light that is in no training image.

**The dataset.** COLD-Freiburg, part A, standard path (Pronobis and Caputo,
IJRR 2009): a robot driven by hand through the same corridor and rooms of one
laboratory, ten times: `seq1_cloudy1..3`, `seq1_night1..3`, `seq1_sunny1..4`.
Forward camera, 640x480, about 5 images per second, about 1,500 to 1,900
images and 70 m per run. Every image name carries the robot pose from laser
localization (`t<time>_x<m>_y<m>_a<rad>.jpeg`) and `localization/places.lst`
gives the room of every image. Rooms along the path, in order: corridor
(CR-A), printer area (PA-A), corridor, two-person office (2PO1-A), corridor,
stairs area (ST-A), toilet (TL-A), stairs area, corridor.

**Getting it.** One archive per run (533 to 725 MB) from
`https://www.cas.kth.se/COLD/db/cold-freiburg/part_a/`. The archive is read as
a stream and never stored: only the forward-camera images are kept, at
320x240, with their poses. The reader stops when those images are over, so
`curl` ends with code 23; that is expected.

```bash
bash get_cold.sh          # the ten runs, one at a time; 277 MB kept in data/cold/
```

Kept per run: `data/cold/<run>/frames/<time>.jpg`, `frames.csv` (file, time,
x, y, heading) and `places.lst`. Nothing of it is committed.

**Keyframes and labels** (`gatelib.cold_protocol`, settings under `cold:` in
`config.yaml`).

- Keyframes: poses of `seq1_cloudy1` in the mapped rooms, a new one after
  0.5 m of travel or 30 degrees of turning (the robot turns on the spot):
  119 keyframes.
- Not in the map: the stairs area and the toilet. Their frames are the
  **new** frames. No training image comes from them.
- Views: for every other training run, the image closest to the keyframe's
  pose, if one is within 0.5 m and 30 degrees. A keyframe has at most one
  image per run. The runs do not follow exactly the same line, so some
  keyframes have no image from some runs (table in `runs/v2/cold/labels.md`).
- Settings: **1** = `cloudy1` (119 images); **2** = `cloudy1` + `night1`
  (231 images); **all** = three cloudy and three night runs (657 images).
- Held out: the four **sunny** runs. No sunny image is in any training
  setting, and nothing was tuned on them: the recipe, the number of steps and
  every radius were fixed before the first score was computed.
- Query: every second frame of a held-out run. Known: a keyframe within
  0.5 m and 30 degrees. New: no keyframe within 1.5 m. Excluded: in between,
  or a keyframe is close but the robot looks another way.

**Leakage test** (`python prep_cold.py --check`, written to
`runs/v2/cold/labels.md`): the held-out run is in no training setting; it
shares no file and no byte-identical image with the training images; it does
not overlap any training run in time; every new frame is at least 1 m from
every training image; no training image is from a room outside the map. All
pass for the four held-out runs. Contact sheets:
`runs/label_check/cold_views.png` (keyframes with their views) and
`runs/label_check/cold_seq1_sunny*.png`.

**Training and evaluation.**

```bash
python prep_cold.py --check
for V in 1 2 all; do for K in 0 1 2; do
  python train_gate.py --dataset cold --views $V --seed $K --out runs/v2/cold_v$V/seed$K
done; done
python cold_eval.py          # runs/v2/cold/multiview.md and .json
```

or `bash run_cold.sh` for all of it. The network, the augmentation, the batch
size and the number of steps (3000 float, 1500 quantization-aware) are the
same in the three settings: with more views each image is seen fewer times,
the number of updates does not change. The target of an image is its
keyframe, softened over the two neighbours on each side, as before.
SAD and HOG get the same images as the network of the same setting: every
view of every keyframe is a reference and the score is the best match over
all of them.

`train_gate.py` loads one held-out run to write its report (layer activity
and Akida-against-Keras agreement on those frames). It does not train,
quantize or select anything with it.

### 15. COLD, second protocol: every light in training, two splits, the extended path, a class "not in the map"

Run here. Results: "COLD, second protocol" above.

**Extra data** (same site and license as step 14; 157 MB more, 434 MB in all):

```bash
bash get_cold.sh          # the ten runs of step 14, if not there yet
bash get_cold.sh cold-freiburg/part_a/seq2_cloudy1 cold-freiburg/part_a/seq2_sunny1 \
     cold-freiburg/part_b/seq3_cloudy1 cold-freiburg/part_b/seq3_sunny1 cold-saarbruecken/part_a/seq1_night1
```

`seq2_*` is the extended path of Freiburg part A (same map and same pose frame
as the standard path). `seq3_*` is Freiburg part B, another part of the
building with its own pose frame. `saarbruecken_seq1_night1` is another
laboratory.

**Protocol** (`gatelib.cold2_protocol`, settings under `cold2:` in
`config.yaml`; distances and angles are those of step 14):

- Keyframes from `seq1_cloudy1`, outside the left-out rooms of the split.
  A training run gives a keyframe one image if it passed within 0.5 m and
  30 degrees of it.
- Held-out runs `seq1_cloudy3`, `seq1_night3`, `seq1_sunny4`: known within
  0.5 m and 30 degrees of a keyframe, new in a left-out room and more than
  1.5 m from every keyframe, the rest excluded.
- Extended runs, one label per frame:
  - on route: a keyframe within 0.5 m and 30 degrees. Known.
  - off route: in a mapped room, a keyframe position within 1.5 m, but not on
    route (other heading, or 0.5 to 1.5 m aside). Known.
  - new, left out: in a left-out room of the split, more than 1.5 m from every keyframe.
  - new, other rooms: in a room the standard path never enters, more than 1.5 m from every keyframe.
  - excluded: in between, or in a mapped room more than 1.5 m from every keyframe (0 frames here).
  Recall@1 is computed on the on-route frames only: an off-route frame has no
  keyframe at its pose.
- Class "not in the map": from each of the three runs, as many images as the
  split has keyframes, evenly spaced over the run.
- Steps: 3000 float + 1500 quantization-aware times (training images /
  keyframes), rounded to a multiple of 10 (`train_gate.py --scale-steps`).

**Leakage test** (`python cold2_check.py`, written to
`runs/v2/cold2/labels.md`), per split and per query: the run is no training
run and no run of the class; no shared file and no byte-identical image,
class images included; no overlap in time with a training run; every new
frame at least 1 m from every map training image; no map training image from
a left-out room; the class has no image of Freiburg part A. It passes for both
splits. Contact sheets: `runs/label_check/cold2_map_<split>.png` (poses and
labels on the floor plan), `cold2_<split>_views.png`,
`cold2_<split>_<query>.png`, `cold2_notmap.png`.

**Commands:**

```bash
python cold2_check.py
for V in 1 all all_notmap; do for F in A B; do for K in 0 1 2; do
  python train_gate.py --dataset cold2 --fold $F --views $V --seed $K --scale-steps --out runs/v2/cold2_${F}_$V/seed$K
done; done; done
python cold2_eval.py         # runs/v2/cold2/results.md and .json, about 20 minutes
```

or `bash run_cold2.sh` for all of it (four trainings at a time; about 3.5
hours on 4 CPU cores: 8 minutes per model with one view, 45 with all runs, 72
with the class).

### 16. St Lucia with several views per keyframe

Run here, once. Results: "St Lucia, several views per keyframe" above.

```bash
bash get_stlucia.sh 100909_0845 100909_1000 100909_1210 100909_1410    # the data of step 13
bash run_stlucia_mv.sh        # labels and sheets, 6 trainings (3 at a time), evaluation: about 1 hour on 4 CPU cores
```

or step by step:

```bash
python stlucia_mv_check.py
for F in A B; do for K in 0 1 2; do
  python train_gate.py --dataset stlucia_mv --fold $F --seed $K --scale-steps --out runs/v3/stlucia_mv_$F/seed$K
done; done
python stlucia_mv_eval.py     # runs/v3/stlucia_mv/results.md and .json
```

**Protocol** (`gatelib.stlucia_mv_protocol`, settings under `stlucia_mv:` in
`config.yaml`; radii and heading as in step 13):

- The route is the first 3200 m of the 08:45 traverse, in 16 segments of
  200 m counted from 0. Each frame of each traverse gets the route position
  of the nearest 08:45 frame within 10 m and 30 degrees.
- Split A: segments 2, 7 and 12 are in no training image. Split B: 4, 9, 14.
- Each other segment is held out from one traverse, in turn (the table is in
  `runs/v3/stlucia_mv/labels.md`).
- Keyframes: 08:45 positions, at least 5 m apart, outside the segments not in
  the map. A traverse gives a keyframe its nearest frame within 10 m and 30
  degrees, unless the keyframe's segment is held out for that traverse. Every
  keyframe gets 3 views.
- Query of a traverse: its held-out frames and its frames in the segments not
  in the map. Known: a keyframe within 10 m and 30 degrees, and at least 10 m
  from every training image of the same traverse. New: no keyframe within
  25 m. The rest is excluded.
- The 5-frame mean is computed inside each continuous piece of the drive.

**Leakage test** (`stlucia_mv_check.py`), per split and traverse: no query
image is a training image or byte-identical to one; every known frame is at
least 10 m from every training image of its own traverse; every new frame is
at least 15 m from every training image of any traverse; known frames only in
segments held out for their traverse; new frames only in segments not in the
map; no keyframe in a segment not in the map. It passes for both splits.
Sheets: `runs/label_check/stlucia_mv_map_<split>.png`,
`stlucia_mv_<split>_views.png`, `stlucia_mv_<split>_<traverse>.png`.

### 17. Time per frame against the number of keyframes

```bash
python scaling_timing.py      # about 3 minutes; runs/v3/scaling/timing.md, timing.json, timing.png
```

Run it on an idle machine. Results: "Time per frame against the number of
stored keyframes" above.

### 18. The board in one command

Not run on hardware. `BOARD_CHECKLIST.md` has every command, the expected
files and what to check when a step fails.

```bash
python board_runs.py check        # the five gates load and map: 4 neural processors each (no board needed)
python board_runs.py software     # the five gates through hil_run.py on the software backend, against the stored results
bash run_board_all.sh             # with the board: check_board.py, the five board runs, the energy reports
```

The five runs are GardensPoint folds A and B (the draft's saved models),
COLD second protocol splits A and B (setting `all`, seed 0, query
`seq1_cloudy3`) and St Lucia with several views, split A (seed 0, query
traverse `100909_0845`); the list is `board_runs:` in `config.yaml`. The St
Lucia query is 7 separate pieces of the drive (1041 frames): `hil_run.py`
starts the 5-frame mean again at each piece, as `stlucia_mv_eval.py` does,
and counts no distance for the jump between two pieces. Each board run
takes its threshold from its software dry run, reads the idle power before
the first inference, logs per frame the raw score, the time of the
`predict()` call and the power, and writes to `runs/v2/board_<name>/`.
`compare_board.py` then compares the per-frame scores with the dry run.
Without a device, `run_board_all.sh` and `hil_run.py --backend board` stop
with a message; nothing falls back to the software backend.

Checked here: the five gates map (4 of 78 processors, `MapMode.Minimal`); the
five software runs give the stored numbers (largest score difference 0.0,
same AUROC, same oracle threshold and wakes for GardensPoint); the board
branch runs with a **simulated** device and its energy arithmetic matches a
hand calculation (no number from that is a measurement); `salad_measure.py`
runs on a CPU for GardensPoint, COLD and St Lucia with several views.

The St Lucia dry run (`runs/v3/dry_stlucia_mv_A/`, software backend): 1041
frames in 7 pieces, AUROC 0.80 [0.68-0.91], the same value and interval as
seed 0 on 08:45 in `stlucia_mv_eval.py`; oracle threshold 5.1862; 736 wakes
for a low score and 4 for relocalization, 71% of the frames; false-wake rate
0.64 at 90% detected.

After the board runs, `python make_summary.py` rewrites `RESULTS_SUMMARY.md`
with the measured board numbers.

## What each output file contains

`hil_run.py` writes to `--out`:

| File | Content |
|---|---|
| `frames.csv` | One row per frame: time, lateness, `read_ms`, `resize_ms`, `infer_ms`, `logic_ms`, score, 5-frame mean, wake, **reason**, best keyframe, label, true keyframe, `hook_ms`., and on the board `power_mW` and `power_samples` (the power readings taken during that frame). |
| `results.json` | Framing, backend, device version, model file and SHA-256, replay rate, latency and its parts, the threshold and where it came from, the relocalization trigger, wakes by reason, the values at this threshold (events detected, false-wake rate, relocalization wakes, `w`, energy per detected event, utility; the first two also for the frames after the calibration part), metrics in both framings, energy inputs, board statistics, board-against-software agreement. Anything not measured says so in words. |
| `scores_akida.json` | Scores, best keyframes and labels. |
| `power.csv` | Board only. Every reading of the board's power meter. |

Other scripts:

| File | Written by | Content |
|---|---|---|
| `seed<k>/gate.fbz` | `train_gate.py` | Converted model. |
| `pretrained_<size>/train_report.json`, `gate_edge.fbz` | `gate_pretrained.py` | Metrics, and the model (not committed, 2.4 MB). |
| `scores/<gate>.json` | `mapped_eval.py` | Scores, best keyframes and labels per gate and seed. |
| `mapped_framing.md/json`, `draft_framing.md` | `mapped_eval.py` | The tables above. |
| `change_synthetic.md/json` | `change_experiment.py` | The synthetic tables. |
| `salad_results.json`, `descriptors.npz` | `salad_measure.py` | Energy and time per frame, GPU, SALAD's own Recall@1. Descriptors (not committed). |
| `energy_report.json` | `energy_report.py` | `w`, `Eg`, `Ed`, the criterion, energy per detected event. |

## What was run here, and what was not

Run on the software backend:

- Verification pass (`VERIFICATION.md`): `verify_pipeline.py` (24 checks pass), all nine gates retrained and byte-identical to the reported ones, and the README followed step by step in a fresh clone with a fresh environment.
- `selftest.py`: all checks pass, including the AUROC equality of the two framings and the two wake reasons on a hand-made stream.
- `check_labels.py` on 00, 05, 06: leakage test passes with the corrected labels and fails with the first ones.
- `train_gate.py` with seeds 0, 1, 2 on 00, 05, 06.
- `gate_pretrained.py` at 224x224 on 00, 05, 06 and at 160x160 on 06.
- `mapped_eval.py` and `change_experiment.py` on 00, 05, 06.
- `hil_run.py --framing mapped` on 00, 05, 06. On 06, a second run with the threshold fixed beforehand made the same 195 wake decisions. `--framing draft` still gives the first version's 355 wakes on 06.
- The board-only branches of `hil_run.py` and `energy_report.py`, with a **simulated** device object, only to check that the code runs and the arithmetic matches a hand calculation. No number from that is a measurement and none is in this repo.
- GardensPoint: `check_reproduction.py --saved-models` (passes), `gate.py` retrained with the full check (does not pass, step 3), `train_gate.py` with seeds 0, 1, 2 on folds A and B, `gate_pretrained.py` three times per fold, `gardens_eval.py` on `day_right` and `night_right`.
- `perturb_experiment.py` on 05 and 06.
- St Lucia: `get_stlucia.sh` on four traverses of 10 September 2009, `prep_stlucia.py --check`, `run_stlucia.sh` (`train_gate.py` with seeds 0, 1, 2 and `gate_pretrained.py` three times on folds A and B, `stlucia_eval.py` on three query traverses), and `salad_measure.py --size 126 --device cpu` for every fold and query.
- `hil_run.py --dataset gardens --query day_right --oracle-threshold` on folds A and B with the draft's saved models (software dry run). A replay with the saved oracle threshold through the board branch, with a **simulated** device, made the same 115 and 112 wake decisions; no number from that is a measurement.
- COLD: `get_cold.sh` on the ten runs of the Freiburg standard path, `prep_cold.py --check` (leakage test passes), `train_gate.py --dataset cold` with views 1, 2 and all and seeds 0, 1, 2, `cold_eval.py` on the four sunny runs.
- COLD, second protocol: `get_cold.sh` on five more runs (two of the extended path, two of Freiburg part B, one of Saarbruecken), `cold2_check.py` (leakage test passes for both splits), `train_gate.py --dataset cold2 --scale-steps` for splits A and B, settings 1, all and all_notmap, seeds 0, 1, 2, and `cold2_eval.py`.
- St Lucia with several views per keyframe: `stlucia_mv_check.py` (leakage test passes for both splits), `train_gate.py --dataset stlucia_mv --scale-steps` for splits A and B with seeds 0, 1, 2, `stlucia_mv_eval.py`. Run once.
- `scaling_timing.py` for 100, 1,000 and 10,000 keyframes.
- Board readiness: `board_runs.py check`, `board_runs.py software` (five runs match the stored results; the fifth, St Lucia with several views split A, was added last, with `hil_run.py --dataset stlucia_mv`), `hil_run.py` on the software backend for COLD second protocol (also with the class "not in the map"), the board branch of `hil_run.py` and `energy_report.py` with a **simulated** device (no number from that is a measurement), `run_board_all.sh` without a board (stops at step 1 with the message), `salad_measure.py --device cpu --size 126` with `--limit 20` on COLD split A and `--limit 10` on GardensPoint fold A.
- First version (kept in `runs/v1/`): `gate.py` and `fit_check.py` unchanged, `prep_kitti.py`, `add_keyframe.py`, `salad_measure.py` on a CPU at 126 and 322, `hil_run.py` on a folder and a video.

Not run, with the reason:

- Anything on the physical board: no board.
- SALAD energy on a GPU: no GPU.
- Energy per detected event and the utility criterion for any gate: need both of the above.
- Energy of the CPU gates (SAD, HOG, VPRTempo-style): only CPU time per frame was measured.
- SALAD at 126x126 as a gate on 00 and 05; its CPU time per frame.
- Pretrained gate at 160x160 on 00 and 05, and on GardensPoint.
- Graded perturbation on KITTI 00: started and stopped after 4 of 26 conditions to save time; no result file. Command: `python perturb_experiment.py --seq 00` (about 2 hours on 4 CPU cores).
- Graded perturbation and GardensPoint for SALAD at 126x126.
- `on_chip.py` on GardensPoint (it needs the board).
- Synthetic experiment with more than one seed or with intervals.
- Real changed locations: no such data.
- St Lucia beyond what is listed above: the other six traverses, the route after the first 4 km, the calibrated threshold, `hil_run.py`, energy.
- COLD beyond what is listed above: the Ljubljana laboratory, the other runs of the extended path, a third split of the rooms, three cloudy views alone, the pretrained gate, the VPRTempo-style gate, SALAD, the calibrated threshold, `hil_run.py`, energy.
- St Lucia with several views beyond what is listed above: one view per keyframe with the same labels, a class "not in the map", other segment lengths, the pretrained gate, the VPRTempo-style gate, SALAD, the calibrated threshold, `hil_run.py`, the other six traverses.
- `run_board_all.sh` with a board, and `salad_measure.py` on a GPU for the five board sequences: no board, no GPU.
- Gates trained with 1,000 or 10,000 keyframes: the timing test uses untrained weights.
- 7-Scenes: reachable, not used (no change of light between its sequences).
- Nordland.

## Checklist of what is still unverified

| # | What | Command | What to expect |
|---|---|---|---|
| 1 | Draft numbers reproduce on your machine | Step 3 | Quick check `REPRODUCED` (it did here). The full check did not pass here; whether it passes on the machine of the first round is unknown. |
| 2 | Board visible, power meter readable | `python check_board.py` | Device version, `power meter: available`, floor power |
| 3 | Gate runs on the chip | Step 10 | `backend: board (...)`, no error |
| 4 | Board agrees with the software backend | `board against software` in the same output | Unknown. The backend is meant to be bit-accurate, so top-1 agreement near 1.0 is the hope. |
| 5 | Frames per second and latency on the chip | `board statistics`, `latency_ms` | Unknown |
| 6 | Energy per frame of the gate, `Eg` | `board statistics` | Unknown. Check that the energy includes the floor power: `energy x fps` should be close to the mean power |
| 7 | Floor power of your board | `check_board.py` | Unknown. 0.9 W is BrainChip's example, not yours |
| 8 | Power in `Minimal` against `AllNps` mapping | Change `board: map_mode`, repeat step 10 | Unknown |
| 9 | Replay keeps 10 fps with the board in the loop | `fps_achieved`, `frames_late` | 10.0 and 0 |
| 10 | `on_chip.py` works at all | Step 10 | It has never run |
| 11 | On-chip learning of one keyframe | `add_keyframe.py ... --backend board` | `learning on the board`, `the image now selects the new keyframe: True`. Reload the saved `.fbz` and predict again |
| 12 | Pretrained gate on the chip | `hil_run.py --model runs/v2/kitti_06/pretrained_224/gate_edge.fbz ...` | 46 processors (38 at 160x160) |
| 13 | SALAD energy and time per frame, `Ed` | Step 11 | A number, `device` names the GPU |
| 14 | Energy per detected event and the criterion | Step 12 | A number and `True` or `False` |
| 15 | GardensPoint day on the chip, folds A and B, the draft's saved models | Step 10, rows 4a and 4b | Same wakes as the dry run (115 and 112) if the chip matches the software backend. Energy, speed, agreement: unknown. |
| 16 | St Lucia on other days (for example map `190809_0845`, query `180809_1545`) and beyond the first 4 km | Step 13 with other traverses in `config.yaml` | Unknown |

## Choices I made that you should confirm

1. **Relocalization trigger**: 200 m travelled since the last correction. The value is a placeholder, not derived from any drift model.
2. **The relocalization wake waits for a frame the gate calls "known".** If the gate never says "known", it never fires.
3. **Calibration part**: the first 30% of the query frames. It gives no threshold on GardensPoint fold A, so the GardensPoint runs use an oracle threshold, labelled as such (step 9). A threshold from a separate calibration drive would be better.
4. **Temporal guard**: query frames within 100 frames of any keyframe are excluded. This is stricter than the boundary rule you described and is what the leakage test needs.
5. **`ignore_band_m` is 0.** New frames 5 to 15 m from a keyframe are counted as new.
6. **Synthetic calibration split**: alternating blocks of 10 known frames, not the first 30%.
7. **Bootstrap**: blocks of 20 consecutive frames, 1000 resamples.
8. **"Descriptor distance at low resolution"**: HOG on 64x32, and the real SALAD at 126x126.
9. **VPRTempo-style network**: written from the paper's description. Not the authors' code, not tuned.
10. **`gate.py` keeps its own words** ("places", "mapped"). I did not edit it. All new code says keyframes.
11. **GardensPoint on the board**: the draft's saved models, `day_right` only, oracle threshold from the software dry run. Use those runs for energy, speed and agreement, not for the false-wake rate.
12. **St Lucia**: known within 10 m and 30 degrees of heading, new beyond 25 m, excluded in between. First 4 km of the route, folds 0-2000 m and 2000-4000 m, one keyframe every 5 m, every second video frame, frames stored once at 320x240. Map traverse `100909_0845`, queries the later traverses of the same day.
13. **COLD**: keyframes from `seq1_cloudy1`, one every 0.5 m or 30 degrees; known within 0.5 m and 30 degrees, new beyond 1.5 m; the stairs area and the toilet left out of the map; training light cloudy and night, held-out light sunny; "2 views" is one cloudy and one night run; the same number of training steps in every setting; every second query frame; images stored once at 320x240.
14. **COLD, second protocol**: training runs cloudy1, cloudy2, night1, night2, sunny1, sunny2, sunny3; held-out runs cloudy3, night3, sunny4; split A leaves out the stairs area and the toilet, split B the printer area and the two-person office; extended runs `seq2_cloudy1` and `seq2_sunny1`; a frame of the extended path in a mapped room within 1.5 m of a keyframe position counts as known; the class "not in the map" comes from Freiburg part B and Saarbruecken at night; the gate with the class is scored by the margin between the best keyframe output and the class output.
15. **St Lucia, several views**: route cut at 3200 m (after 3300 m the drive repeats its first 600 m); segments of 200 m; three segments not in the map per split (A: 2, 7, 12; B: 4, 9, 14); every other segment held out from one traverse in turn; a held-out frame must be at least 10 m from the training images of its own traverse; no class "not in the map"; 3 seeds.
16. **Board runs**: for COLD the gate trained with all runs (setting `all`), seed 0, query `seq1_cloudy3`, so the score is the largest output as on GardensPoint; oracle threshold from the software dry run for all four; new result folders go to `runs/v3/`, except the board runs, which go to `runs/v2/board_<name>/`.
17. **St Lucia on the board**: one gate, split A, seed 0; query traverse `100909_0845`, the protocol's default query (the reference traverse, the one with the most query frames). Its software result is the lowest of the three seeds on that traverse (0.80 against 0.90 and 0.92). Another seed or traverse is one line in `board_runs:` of `config.yaml`, followed by `python board_runs.py software`.
