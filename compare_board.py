"""Board run against its software dry run, frame by frame, after both are done.

Usage: python compare_board.py runs/v2/board_gardens_A runs/v2/dry_gardens_A

Reads frames.csv of both folders (same sequence, same model) and reports, for the raw score of every frame:
correlation, largest absolute difference, and how many frames get another keyframe or another wake decision.
Writes comparison.json to the first folder. Also works for two software runs (then the difference must be 0).
"""
import csv, json, sys
import numpy as np

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
a_dir, b_dir = sys.argv[1], sys.argv[2]
A, B = (list(csv.DictReader(open(f"{d}/frames.csv"))) for d in (a_dir, b_dir))
ra, rb = (json.load(open(f"{d}/results.json")) for d in (a_dir, b_dir))
if ra["protocol"] != rb["protocol"] or ra.get("model_sha256") != rb.get("model_sha256"):
    raise SystemExit(f"error: the two runs differ: {ra['protocol']} with {ra.get('model')} against {rb['protocol']} with {rb.get('model')}")
n = min(len(A), len(B))
if [r["name"] for r in A[:n]] != [r["name"] for r in B[:n]]:
    raise SystemExit("error: the two runs did not replay the same frames in the same order")
col = lambda R, k: np.array([float(r[k]) for r in R[:n]])
sa, sb = col(A, "score"), col(B, "score")
rep = {"first": {"folder": a_dir, "backend": ra["backend"]}, "second": {"folder": b_dir, "backend": rb["backend"]},
       "protocol": ra["protocol"], "frames_compared": n, "frames_first": len(A), "frames_second": len(B),
       "score_correlation": float(np.corrcoef(sa, sb)[0, 1]),
       "score_max_abs_difference": float(np.abs(sa - sb).max()),
       "score_mean_abs_difference": float(np.abs(sa - sb).mean()),
       "mean5_max_abs_difference": float(np.abs(col(A, "mean") - col(B, "mean")).max()),
       "frames_with_another_keyframe": int(sum(x["pred_keyframe"] != y["pred_keyframe"] for x, y in zip(A[:n], B[:n]))),
       "thresholds": [ra["threshold"], rb["threshold"]],
       "frames_with_another_wake_decision": int(sum(x["reason"] != y["reason"] for x, y in zip(A[:n], B[:n])))}
json.dump(rep, open(f"{a_dir}/comparison.json", "w"), indent=1)
print(f"{ra['protocol']}: {ra['backend']} ({a_dir}) against {rb['backend']} ({b_dir}), {n} frames")
print(f"  raw score: correlation {rep['score_correlation']:.6f}, largest absolute difference {rep['score_max_abs_difference']:.6g}, "
      f"mean absolute difference {rep['score_mean_abs_difference']:.6g}")
print(f"  frames with another keyframe: {rep['frames_with_another_keyframe']}, with another wake decision: "
      f"{rep['frames_with_another_wake_decision']} (thresholds {ra['threshold']} and {rb['threshold']})")
print("written:", f"{a_dir}/comparison.json")
