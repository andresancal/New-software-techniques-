"""Evaluation protocol shared by every gate.

Input: one score per query frame (higher = more like a stored keyframe) and the
revisit label of each frame. Output: the draft's three primary metrics, plus
Recall@1 for reference.

  1. AUROC of revisits detected against false wakes on new frames
  2. false-wake rate when 90% of revisits are detected
  3. energy per detected revisit
     = (gate energy on all frames + descriptor energy on woken frames) / revisits detected

The gate score is used after the host's causal 5-frame mean, as in the draft's
pipeline. The single-frame values are reported next to it.
"""
import json
import numpy as np
from sklearn.metrics import roc_auc_score

NOT_MEASURED = "not measured"


def smooth(scores, k=5):
    """Causal mean over the last k frames."""
    s = np.asarray(scores, float)
    c = np.cumsum(np.insert(s, 0, 0.0))
    idx = np.arange(1, len(s) + 1)
    lo = np.maximum(idx - k, 0)
    return (c[idx] - c[lo]) / (idx - lo)


def smooth_pieces(scores, k=5, chunk=None):
    """Causal mean over the last k frames that starts again at every piece of the sequence.

    chunk: one integer per frame, the same for the frames of one continuous piece (St Lucia with several views:
    the query is several separate stretches of one drive). None: one piece, the same as smooth().
    """
    if chunk is None:
        return smooth(scores, k)
    s, chunk = np.asarray(scores, float), np.asarray(chunk)
    cut = np.flatnonzero(np.diff(chunk) != 0) + 1
    return np.concatenate([smooth(p, k) for p in np.split(s, cut)]) if len(s) else s


def threshold_at(scores, revisit, caught=0.90):
    """Threshold that keeps the given fraction of revisit frames at or above it."""
    return float(np.quantile(np.asarray(scores, float)[np.asarray(revisit) == 1], 1 - caught))


def gate_metrics(scores, revisit, caught=0.90, threshold=None):
    """AUROC, false-wake rate and wake counts. Frames with revisit == -1 are not scored."""
    s, r = np.asarray(scores, float), np.asarray(revisit)
    keep = r >= 0
    s, r = s[keep], r[keep] == 1
    thr = threshold_at(s, r, caught) if threshold is None else float(threshold)
    wake = s >= thr
    return {"auroc": float(roc_auc_score(r, s)),
            "threshold": thr,
            "false_wake_rate": float(wake[~r].mean()),
            "revisits_caught": float(wake[r].mean()),
            "wake_fraction": float(wake.mean()),
            "frames": int(len(s)), "revisits": int(r.sum()), "new_frames": int((~r).sum()),
            "wakes": int(wake.sum()), "revisits_detected": int(wake[r].sum())}


def recall_at_1(pred, truth, revisit, tolerance=2):
    """Share of revisit frames whose top keyframe is within `tolerance` of the true one."""
    if pred is None or truth is None:
        return None
    pred, truth, r = np.asarray(pred), np.asarray(truth), np.asarray(revisit) == 1
    if not r.any():
        return None
    return float((np.abs(pred[r] - truth[r]) <= tolerance).mean())


def board_energy(board, idle, replay_power_mW, frames, elapsed_s):
    """Gate energy per frame on the board, with and without the idle floor. Measured numbers only.

    board             Gate.board_stats(): energy per frame and frame rate of the last batch (model.statistics)
    idle              Gate.idle_power(): power read before the first inference, model mapped, nothing running
    replay_power_mW   the power readings taken during the replay
    Two figures, both given with and without the floor:
      from_board_statistics  the chip's own figure for a batch sent as fast as it goes
      at_the_replay_rate     mean power during the replay times the time between two frames: what the board
                             draws per camera frame at the replay rate, waiting included
    The floor is the mean idle power read before inference; if the meter gave no idle samples, its own floor value.
    """
    idle = idle or {}
    floor, src = idle.get("mean_power_mW"), "mean power read before the first inference"
    if floor is None:
        floor, src = idle.get("floor_power_mW"), "the power meter's floor value (no idle samples were read)"
    out = {"floor_mW": floor if floor is not None else NOT_MEASURED, "floor_source": src if floor is not None else NOT_MEASURED,
           "from_board_statistics": NOT_MEASURED, "at_the_replay_rate": NOT_MEASURED}
    e, fps = (board or {}).get("energy_mJ_per_frame"), (board or {}).get("fps")
    if e is not None and fps:
        out["from_board_statistics"] = {"with_floor_mJ_per_frame": e, "frames_per_second": fps,
                                        "without_floor_mJ_per_frame": e - floor / fps if floor is not None else NOT_MEASURED}
    if replay_power_mW and frames:
        p, period = float(np.mean(replay_power_mW)), elapsed_s / frames
        out["at_the_replay_rate"] = {"mean_power_mW": p, "power_samples": len(replay_power_mW), "seconds_per_frame": period,
                                     "with_floor_mJ_per_frame": p * period,
                                     "without_floor_mJ_per_frame": (p - floor) * period if floor is not None else NOT_MEASURED}
    return out


def energy_per_detected_revisit(gate_mJ_per_frame, descriptor_mJ_per_frame, frames, wakes, revisits_detected):
    """(gate energy on all frames + descriptor energy on woken frames) / revisits detected, in mJ."""
    if gate_mJ_per_frame is None or descriptor_mJ_per_frame is None or not revisits_detected:
        return None
    return (gate_mJ_per_frame * frames + descriptor_mJ_per_frame * wakes) / revisits_detected


def utility(gate_mJ_per_frame, descriptor_mJ_per_frame, wake_fraction):
    """The draft's criterion: the gate saves energy when Eg < (1 - w) * Ed."""
    if gate_mJ_per_frame is None or descriptor_mJ_per_frame is None:
        return {"w": wake_fraction, "Eg_mJ": gate_mJ_per_frame, "Ed_mJ": descriptor_mJ_per_frame,
                "criterion_holds": None, "note": NOT_MEASURED}
    bound = (1 - wake_fraction) * descriptor_mJ_per_frame
    return {"w": wake_fraction, "Eg_mJ": gate_mJ_per_frame, "Ed_mJ": descriptor_mJ_per_frame,
            "bound_mJ": bound, "criterion_holds": bool(gate_mJ_per_frame < bound)}


def evaluate(scores, revisit, pred=None, truth=None, k=5, caught=0.90, tolerance=2, threshold=None,
             gate_mJ_per_frame=None, descriptor_mJ_per_frame=None, chunk=None):
    """All metrics for one gate on one query sequence.

    threshold: fixed threshold on the k-frame mean (an online run). If None, it is
    set after the run to the value that catches `caught` of the revisits.
    """
    single = gate_metrics(scores, revisit, caught)
    mean_scores = smooth_pieces(scores, k, chunk)
    mean = gate_metrics(mean_scores, revisit, caught, threshold)
    # energy and w count every frame that was played, including the ones that are not scored
    frames, wakes = len(mean_scores), int((mean_scores >= mean["threshold"]).sum())
    energy = energy_per_detected_revisit(gate_mJ_per_frame, descriptor_mJ_per_frame, frames, wakes,
                                         mean["revisits_detected"])
    return {"auroc": mean["auroc"],
            "false_wake_rate_at_90": mean["false_wake_rate"] if threshold is None else None,
            "false_wake_rate": mean["false_wake_rate"],
            "energy_mJ_per_detected_revisit": NOT_MEASURED if energy is None else energy,
            "recall1_within_%d" % tolerance: recall_at_1(pred, truth, revisit, tolerance),
            "auroc_single_frame": single["auroc"],
            "false_wake_rate_at_90_single_frame": single["false_wake_rate"],
            "threshold": mean["threshold"],
            "threshold_source": "fixed before the run" if threshold is not None
                                else f"set after the run to catch {caught:.0%} of revisits",
            "revisits_caught": mean["revisits_caught"],
            "counts": {"frames_played": frames, "frames_scored": mean["frames"], "revisits": mean["revisits"],
                       "new_frames": mean["new_frames"], "wakes": wakes,
                       "revisits_detected": mean["revisits_detected"]},
            "utility": utility(gate_mJ_per_frame, descriptor_mJ_per_frame, wakes / frames)}


def table(rows):
    """rows: list of (gate name, evaluate() result). Returns a markdown table."""
    def f(v):
        return "n/a" if v is None else v if isinstance(v, str) else f"{v:.2f}"
    rec = [k for k in rows[0][1] if k.startswith("recall1")][0]
    head = ["gate", "AUROC (5-frame mean)", "false wakes at 90% of revisits", "energy per detected revisit (mJ)",
            rec.replace("_", " "), "AUROC (single frame)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, r in rows:
        lines.append("| " + " | ".join([name, f(r["auroc"]), f(r["false_wake_rate_at_90"]),
                                        f(r["energy_mJ_per_detected_revisit"]), f(r[rec]),
                                        f(r["auroc_single_frame"])]) + " |")
    return "\n".join(lines)


def save_scores(path, gate, protocol, scores, pred=None, extra=None):
    """Common file every gate writes, so compare_gates.py can score them the same way."""
    d = {"gate": gate, "protocol": protocol["name"], "scores": [float(s) for s in scores],
         "pred": None if pred is None else [int(p) for p in pred],
         "revisit": [int(r) for r in protocol["revisit"]], "truth": [int(t) for t in protocol["truth"]]}
    d.update(extra or {})
    json.dump(d, open(path, "w"))


# ---------------------------------------------------------------------------------------------
# Mapped-facility framing: the gate fires on a LOW score.
#   positive = a frame that should fire: a new location, or a known location that changed
#   negative = a known, unchanged frame
#   false wake = a known, unchanged frame that fires     miss = a new or changed frame that does not
# Labels keep the convention of the protocols: 1 known, 0 new (or changed), -1 excluded.
# ---------------------------------------------------------------------------------------------
P_NEW = (0.5, 0.2, 0.1, 0.05, 0.01)


def auroc_new(scores, labels):
    """AUROC of new-or-changed (positive) against known, using minus the score."""
    s, r = np.asarray(scores, float), np.asarray(labels)
    return float(roc_auc_score(r[r >= 0] == 0, -s[r >= 0]))


def auroc_interval(scores, labels, n=1000, block=20, seed=0):
    """Bootstrap 95% interval of the AUROC. Blocks of consecutive frames are resampled, because
    neighbouring frames are nearly the same image and resampling single frames would be too optimistic."""
    s, r = np.asarray(scores, float), np.asarray(labels)
    s, pos = s[r >= 0], r[r >= 0] == 0
    rng = np.random.default_rng(seed)
    starts = np.arange(0, len(s), block)
    out = []
    for _ in range(n):
        idx = np.concatenate([np.arange(b, min(b + block, len(s))) for b in rng.choice(starts, len(starts))])
        if pos[idx].any() and not pos[idx].all():
            out.append(roc_auc_score(pos[idx], -s[idx]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def fire_threshold(scores, labels, detected=0.90):
    """Score threshold at or below which the given fraction of new-or-changed frames lies."""
    s, r = np.asarray(scores, float), np.asarray(labels)
    return float(np.quantile(s[r == 0], detected))


def fire_rates(scores, labels, threshold):
    """The gate fires when the score is at or below the threshold."""
    s, r = np.asarray(scores, float), np.asarray(labels)
    fire = s <= threshold
    new, known = r == 0, r == 1
    return {"threshold": float(threshold),
            "detected": float(fire[new].mean()) if new.any() else None,
            "false_wake_rate": float(fire[known].mean()) if known.any() else None,
            "new_or_changed": int(new.sum()), "known": int(known.sum()),
            "events_detected": int(fire[new].sum()), "false_wakes": int(fire[known].sum())}


def wake_fraction(detected, false_wake_rate, p_new=P_NEW):
    """w = p_new * TPR + (1 - p_new) * FPR: share of frames that wake the descriptor when a share p_new is new."""
    return {str(p): float(p * detected + (1 - p) * false_wake_rate) for p in p_new}


def calibrated_threshold(mean_scores, labels, part=0.30, detected=0.90):
    """Threshold chosen on the first `part` of the frames and applied to the rest. No look at the test part."""
    s, r = np.asarray(mean_scores, float), np.asarray(labels)
    cut = int(len(s) * part)
    if not (r[:cut] == 0).any():
        return {"threshold": None, "note": "no new frames in the calibration part"}
    thr = fire_threshold(s[:cut], r[:cut], detected)
    out = {"threshold": thr, "calibration_frames": cut, "calibration_new": int((r[:cut] == 0).sum()),
           "calibration_known": int((r[:cut] == 1).sum())}
    out["test"] = fire_rates(s[cut:], r[cut:], thr)
    return out


def evaluate_mapped(scores, labels, k=5, detected=0.90, part=0.30, gate_mJ_per_frame=None,
                    descriptor_mJ_per_frame=None, relocalize_wakes=0, chunk=None):
    """All metrics of the mapped-facility framing for one gate on one query sequence.

    chunk: pieces of the sequence (see smooth_pieces); the k-frame mean starts again at each piece."""
    mean = smooth_pieces(scores, k, chunk)
    oracle = fire_rates(mean, labels, fire_threshold(mean, labels, detected))
    frames = len(mean)
    wakes = int((mean <= oracle["threshold"]).sum()) + relocalize_wakes
    energy = energy_per_detected_revisit(gate_mJ_per_frame, descriptor_mJ_per_frame, frames, wakes,
                                         oracle["events_detected"])
    return {"auroc": auroc_new(mean, labels), "auroc_interval95": auroc_interval(mean, labels),
            "auroc_single_frame": auroc_new(scores, labels),
            "oracle": oracle,                       # threshold set on the same frames it is scored on
            "calibrated": calibrated_threshold(mean, labels, part, detected),
            "wake_fraction_by_p_new": wake_fraction(oracle["detected"], oracle["false_wake_rate"]),
            "energy_mJ_per_detected_event": NOT_MEASURED if energy is None else energy,
            "utility": utility(gate_mJ_per_frame, descriptor_mJ_per_frame, wakes / frames),
            "frames_played": frames, "wakes_on_this_stream": wakes}
