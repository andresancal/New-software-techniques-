# Board checklist: AKD1000 runs and the GPU run

Nothing in this file has been run on a board or on a GPU. The software parts of
every step were run (step 0 to 3 and the software side of step 4). The board
branch of `hil_run.py` was exercised only with a simulated device object, to
check that the code runs and that the energy arithmetic matches a hand
calculation. No number from that is a measurement.

## One command

```bash
bash run_board_all.sh        # from the folder that holds this file
```

It runs steps 1 to 5 below in order and stops at the first one that fails.
If no device is found it stops at step 1 with a message. It never falls back
to the software backend.

Five board runs:

| Name | Gate | Sequence | Threshold from |
|---|---|---|---|
| `gardens_A` | `draft_reference/gate_A.fbz` (100 keyframes) | GardensPoint `day_right`, 200 frames | `runs/v2/dry_gardens_A/results.json` |
| `gardens_B` | `draft_reference/gate_B.fbz` (100 keyframes) | GardensPoint `day_right`, 200 frames | `runs/v2/dry_gardens_B/results.json` |
| `cold2_A` | `runs/v2/cold2_A_all/seed0/gate.fbz` (119 keyframes) | COLD `seq1_cloudy3`, 836 frames | `runs/v3/dry_cold2_A/results.json` |
| `cold2_B` | `runs/v2/cold2_B_all/seed0/gate.fbz` (117 keyframes) | COLD `seq1_cloudy3`, 836 frames | `runs/v3/dry_cold2_B/results.json` |
| `stlucia_mv_A` | `runs/v3/stlucia_mv_A/seed0/gate.fbz` (437 keyframes) | St Lucia several views, split A, traverse `100909_0845`, 1041 frames in 7 pieces | `runs/v3/dry_stlucia_mv_A/results.json` |

The list is `board_runs:` in `config.yaml`. The COLD gates are the ones trained
with all training runs (setting `all`), seed 0: their score is the largest
output, the same code path as GardensPoint. The St Lucia gate is split A,
seed 0, on the protocol's default query traverse; its query is 7 separate
pieces of the drive and the 5-frame mean starts again at each piece. On the
software backend it is the weakest of the five (AUROC 0.80, wakes on 71% of
the frames). All five thresholds are **oracle** thresholds of the software
dry run (no calibration split): use the board runs for energy, speed and
board-against-software agreement, not for the false-wake rate.

## Step 0. Before plugging in the board (once per machine)

```bash
bash setup_env.sh                 # .venv from requirements.lock.txt, then selftest.py: 1 to 2 minutes
bash get_data.sh                  # GardensPoint (32 MB), 15 COLD runs (434 MB kept), 4 St Lucia traverses (221 MB kept): about 22 minutes
python check_data.py              # last line: DATA OK
```

The board runs read GardensPoint, ten COLD runs (the reference run, the
seven training runs and the query run are among them) and the four St Lucia
traverses (the protocol reads all four). `HANDOFF.md` has the
sizes, the folder layout and what to do when a download fails.

Expected: `data/gardenspoint/day_left/Image000.jpg`, `data/cold/seq1_cloudy3/frames.csv`, `data/stlucia/100909_0845/frames.csv`.

## Step 1. The board is visible

```bash
python check_board.py
```

Runtime: a few seconds. Expected output: `device 0: version BC.00.000.002, ...`
and `power meter: available, floor power <number> mW`. Exit code 0.

If it fails:

- `No Akida device found.` Is the board seated or plugged in? Is the driver
  loaded (`lsmod | grep akida`)? Does `/dev/akida*` exist and can your user
  read it? Is the installed `akida` version 2.19.3 (`pip show akida`)?
- `power meter: not available` or `could not be read`. The runs still work.
  Every energy field will say `not measured`. Speed and agreement are still
  measured.

## Step 2. The five gates load and map

```bash
python board_runs.py check
```

Runtime: about 10 seconds. No board needed. Result here (AKD1000 device model,
`MapMode.Minimal`):

| Gate | Outputs | Neural processors |
|---|---|---|
| `gardens_A` | 100 | 4 of 78 |
| `gardens_B` | 100 | 4 of 78 |
| `cold2_A` | 119 | 4 of 78 |
| `cold2_B` | 117 | 4 of 78 |
| `stlucia_mv_A` | 437 | 4 of 78 |

If it fails: `MISSING` means the file is not in the checkout (`git pull`,
`git status`). `FAILED` prints the error of `akida.Model` or of the mapping.

## Step 3. Software dry runs (the thresholds)

```bash
python board_runs.py software
```

Runtime: under 1 minute (28 s here). `run_board_all.sh` skips it when the five dry runs
are already there (they are in the repository). Run it by hand to confirm
that this machine reproduces the stored numbers before the board is used.
Expected last lines: five times `MATCH`, largest score difference 0.0.
Result here:

| Run | Frames | AUROC (stored) | Oracle threshold (stored) | Wakes (stored) | Largest score difference |
|---|---|---|---|---|---|
| `gardens_A` | 200 | 0.9326 (0.9326) | 4.3450 (4.3450) | 115 (115) | 0.0 |
| `gardens_B` | 200 | 0.8805 (0.8805) | 5.1086 (5.1086) | 112 (112) | 0.0 |
| `cold2_A` | 836 | 0.9944 (0.9944) | 2.5485 | 165 | 0.0 |
| `cold2_B` | 836 | 0.8984 (0.8984) | 5.9963 | 410 | 0.0 |
| `stlucia_mv_A` | 1041 | 0.8033 (0.8033) | 5.1862 | 740 (736 for a low score, 4 for relocalization) | 0.0 |

GardensPoint is compared with the dry runs stored in `runs/v2/dry_gardens_*`
(written to `runs/v3/swcheck_gardens_*`, the stored ones are not touched).
COLD is compared with the per-frame scores saved by `cold2_eval.py`
(`runs/v2/cold2/scores_<split>.npz`); its dry run is written to
`runs/v3/dry_cold2_<split>`. St Lucia is compared with the per-frame scores
saved by `stlucia_mv_eval.py` (`runs/v3/stlucia_mv/scores_A.npz`); its dry
run is written to `runs/v3/dry_stlucia_mv_A`.

If it fails: `frames.csv not found` or `No such file` means the data of step 0
is missing. `MISMATCH` means this machine gives other scores than the stored
ones: check the package versions (`pip freeze | grep -i -E "akida|cnn2snn|quantizeml|tensorflow|numpy|pillow"`
against `requirements.lock.txt`) and that the images were extracted with
`get_cold.sh` of this repository.

## Step 4. The five runs on the board

```bash
python board_runs.py board
# one run only:           python board_runs.py board cold2_A
# the command behind it:  python hil_run.py --dataset cold2 --fold A --views all --query seq1_cloudy3 \
#     --model runs/v2/cold2_A_all/seed0/gate.fbz --backend board \
#     --threshold-from runs/v3/dry_cold2_A/results.json --out runs/v2/board_cold2_A
```

What one run does, in order:

1. Maps the model on the board (`board: map_mode` in `config.yaml`, `AllNps`).
2. Reads the power for 3 seconds with nothing running: the idle floor
   (`board: idle_seconds`).
3. Replays the sequence at 10 frames per second (`playback: fps`): each frame
   is resized to 96x64 and sent with one `predict()` call; the largest output
   goes through the 5-frame causal mean and is compared with the threshold.
4. Sends the same frames once more, one at a time, to the board and to the
   software backend, for the agreement.
5. Sends the sequence 5 times as a batch for the board's own statistics
   (`board: power_repeats`).
6. `compare_board.py` compares the per-frame scores with the dry run.

Runtime: the replay alone takes 20 s per GardensPoint run, 84 s per COLD
run and 104 s for the St Lucia run (frame count divided by 10 fps), plus 3 s
of idle reading each. The time of
parts 4 and 5 on the board is not known: it was never run on a board.

Expected files in each `runs/v2/board_<name>/`:

| File | Content |
|---|---|
| `frames.csv` | one row per frame: raw `score`, 5-frame `mean`, `infer_ms` (the `predict()` call seen from the host), `power_mW` and `power_samples` (power readings taken during that frame), wake decision |
| `power.csv` | every power reading: frame it came after, timestamp, mW (only if the meter gave readings) |
| `results.json` | `backend: board`, `device_version`, `idle_before_inference`, `energy_per_frame` (with and without the floor), `board` (statistics of the batch), `board_vs_software`, `latency_ms`, `frames_late`, wakes at the threshold |
| `scores_akida.json` | scores and labels in the format of the other evaluation scripts |
| `comparison.json` | board against software dry run: correlation and largest absolute difference of the raw scores, frames with another keyframe, frames with another wake decision |
| `energy_report.json` | written by step 5 |

Also `runs/v2/logs/board_runs.log` (ignored by git).

Energy per frame in `results.json`, two figures, each with and without the floor:

- `from_board_statistics`: the board's own figure for a batch sent as fast as
  it goes (`model.statistics`). Without the floor: minus floor power divided
  by the frame rate.
- `at_the_replay_rate`: mean power during the replay times the time between
  two frames. What the board draws per camera frame at 10 fps, waiting
  included.

The floor is the mean power read in part 2. If the meter gave no samples
there, it is the meter's own `floor` value, and `floor_source` says so.

What to check after a run:

- `results.json`: `backend` is `board`. `board_vs_software.score_correlation`
  and `score_max_abs_difference`. `frames_late` (frames that missed their
  time slot at 10 fps).
- `comparison.json`: `frames_with_another_wake_decision`.
- `frames.csv`: the `power_mW` column is filled. If it is empty in most rows
  the meter samples slower than the replay rate: use `power.csv` and
  `energy_per_frame.at_the_replay_rate.power_samples`.

If it fails:

- `NO AKIDA DEVICE FOUND. Nothing was run.` Back to step 1.
- `the model could not be mapped to the device with MapMode.AllNps`. Set
  `board: map_mode: Minimal` in `config.yaml` and run again. Step 2 shows the
  gates map with `Minimal` on the device model.
- `... not found. Make the software dry runs first`. Run step 3.
- `The threshold must come from the dry run of the same model` or `of the
  same sequence`. A model file or `board_runs:` in `config.yaml` was changed
  after the dry run. Run step 3 again (it rewrites `runs/v3/dry_cold2_*`).
- `note: no energy reading from the board`. The run is valid for speed and
  agreement. Energy stays `not measured`.
- Many `frames_late`. Lower `playback: fps` in `config.yaml`, or pass
  `--fps 5` to `hil_run.py` by hand.

## Step 5. Energy reports

```bash
for N in gardens_A gardens_B cold2_A cold2_B stlucia_mv_A; do
  python energy_report.py --gate-run runs/v2/board_$N --out runs/v2/board_$N
done
```

Runtime: seconds. Without the GPU results it reports the gate's energy per
frame (with and without the floor) and writes `not measured` for the
descriptor, for the energy per detected event and for the utility criterion.

## Step 6. The heavy descriptor on a GPU machine

`salad_measure.py` was run here on a CPU only (`--device cpu --size 126
--limit 20` on COLD split A, `--limit 10` on GardensPoint fold A and on St
Lucia split A, with the real SALAD checkpoint): the script runs to the end and writes
`salad_results.json` with `energy: not measured: no GPU`. The GPU path (power
read from the NVIDIA driver) was never run.

On the machine with the GPU (NVIDIA driver and CUDA working, the same
repository checkout and the data of step 0):

```bash
git clone https://github.com/serizba/salad ../salad
python3 -m venv .venv-gpu
.venv-gpu/bin/pip install -r requirements-gpu.txt
.venv-gpu/bin/python salad_measure.py --salad-repo ../salad --dataset gardens --fold A --query day_right   --out runs/v2/salad_gardens_A
.venv-gpu/bin/python salad_measure.py --salad-repo ../salad --dataset gardens --fold B --query day_right   --out runs/v2/salad_gardens_B
.venv-gpu/bin/python salad_measure.py --salad-repo ../salad --dataset cold2   --fold A --query seq1_cloudy3 --out runs/v2/salad_cold2_A
.venv-gpu/bin/python salad_measure.py --salad-repo ../salad --dataset cold2   --fold B --query seq1_cloudy3 --out runs/v2/salad_cold2_B
.venv-gpu/bin/python salad_measure.py --salad-repo ../salad --dataset stlucia_mv --fold A --query 100909_0845 --out runs/v2/salad_stlucia_mv_A
```

The first run downloads the SALAD checkpoint (352 MB, GitHub release) and the
DINOv2 code (torch.hub). If torch.hub cannot reach GitHub:
`git clone https://github.com/facebookresearch/dinov2 ../dinov2` and add
`--dinov2-repo ../dinov2`. Input size 322x322 (SALAD's evaluation size), one
frame at a time. Runtime on a GPU: not known, never run.

Expected in each `runs/v2/salad_<name>/`: `salad_results.json` with
`energy_mJ_per_frame`, `energy_above_idle_mJ_per_frame`, `idle_power_W`,
`mean_power_W`, the GPU name and the time per frame; `descriptors.npz`
(ignored by git).

If it fails: `no CUDA GPU found` means torch does not see the GPU
(`nvidia-smi`, and `python -c "import torch; print(torch.cuda.is_available())"`).
`energy_mJ_per_frame` saying `not measured` on a GPU means the driver gave no
power reading (`nvidia-smi --query-gpu=power.draw --format=csv`).

Then copy `runs/v2/salad_*` next to the board runs and make the full reports
(energy per detected event and the utility criterion):

```bash
for N in gardens_A gardens_B cold2_A cold2_B stlucia_mv_A; do
  python energy_report.py --gate-run runs/v2/board_$N --salad runs/v2/salad_$N --out runs/v2/board_$N
  python energy_report.py --gate-run runs/v2/board_$N --salad runs/v2/salad_$N --above-idle --out runs/v2/board_$N/above_idle
done
```

(`mkdir -p runs/v2/board_$N/above_idle` first for the second line.)

## What stays unmeasured until these steps are run

Gate energy per frame, idle floor, inference time on the chip, board-against-
software agreement, descriptor energy on the GPU, energy per detected event,
utility criterion. `RESULTS_SUMMARY.md` marks each of them `not measured`.
