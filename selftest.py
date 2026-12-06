"""Checks that need no dataset and no board. Usage: python selftest.py"""
import json, os
import numpy as np
import evalproto as ev
import gatelib as gl

rng = np.random.default_rng(0)
draft = gl.draft_recipe()                      # the functions of gate.py, as they are in the file

# 1. evalproto gives the same numbers as gate.py's own metric functions
for trial in range(200):
    n = int(rng.integers(40, 400))
    known = rng.random(n) < rng.uniform(0.2, 0.8)
    known[:2] = [True, False]
    scores = rng.normal(0, 1, n) + known * rng.uniform(0, 2)
    assert np.allclose(ev.smooth(scores, 5), draft.smooth(scores, 5))
    for s in (scores, ev.smooth(scores, 5)):
        a, b = ev.gate_metrics(s, known.astype(int)), draft.gate_metrics(s, known)
        assert abs(a["auroc"] - b["auroc"]) < 1e-12 and abs(a["false_wake_rate"] - b["false_wake@90"]) < 1e-12
    pred, labels = rng.integers(0, 100, n), rng.integers(0, 100, n)
    assert abs(ev.recall_at_1(pred, labels, known, 2) - draft.recall(pred, known, labels)["recall1_tol2"]) < 1e-12
print("ok  evalproto matches gate.py's smooth, gate_metrics and recall on 200 random cases")

# 2. the streaming mean used by the host equals the batch mean
s = rng.normal(size=300); cm = gl.CausalMean(5)
assert np.allclose([cm(v) for v in s], ev.smooth(s, 5))
print("ok  the host's frame-by-frame 5-frame mean equals smooth()")

# 2b. a sequence in several pieces (St Lucia, several views): the mean starts again at each piece
for trial in range(50):
    n = int(rng.integers(1, 300))
    s, chunk = rng.normal(size=n), np.cumsum(rng.random(n) < 0.05)
    cm, stream = gl.CausalMean(5), []
    for i, v in enumerate(s):
        if i and chunk[i] != chunk[i - 1]:
            cm = gl.CausalMean(5)
        stream.append(cm(v))
    assert np.allclose(ev.smooth_pieces(s, 5, chunk), stream)
    assert np.allclose(ev.smooth_pieces(s, 5, chunk), np.concatenate([ev.smooth(s[chunk == c], 5) for c in np.unique(chunk)]))
assert np.allclose(ev.smooth_pieces(s, 5, None), ev.smooth(s, 5))
print("ok  with a sequence in pieces, the host's mean restarted at each piece equals smooth_pieces()")

# 3. energy per detected revisit and the utility criterion, on a hand-made case
assert ev.energy_per_detected_revisit(1.0, 100.0, frames=200, wakes=50, revisits_detected=40) == (200 + 5000) / 40
u = ev.utility(1.0, 100.0, 0.25); assert u["criterion_holds"] and u["bound_mJ"] == 75.0
assert ev.utility(80.0, 100.0, 0.25)["criterion_holds"] is False
assert ev.utility(None, 100.0, 0.25)["criterion_holds"] is None
r = ev.evaluate(scores, known.astype(int)); assert r["energy_mJ_per_detected_revisit"] == ev.NOT_MEASURED
print("ok  energy metric and utility criterion; they stay 'not measured' without energy inputs")

# 4. frames labelled -1 are not scored
lab = known.astype(int).copy(); lab[5:15] = -1
assert ev.gate_metrics(scores, lab)["frames"] == len(scores) - 10
print("ok  frames labelled -1 are left out of the metrics")

# 4b. mapped-facility framing: new-versus-known has the same AUROC as the draft's revisit framing
from sklearn.metrics import roc_auc_score
import triggers as tg
for trial in range(200):
    n = int(rng.integers(40, 400)); known = rng.random(n) < rng.uniform(0.2, 0.8); known[:2] = [True, False]
    sc = rng.normal(0, 1, n) + known * rng.uniform(0, 2)
    assert abs(ev.auroc_new(sc, known.astype(int)) - roc_auc_score(known, sc)) < 1e-12
    assert abs(ev.auroc_new(sc, known.astype(int)) - ev.gate_metrics(sc, known.astype(int))["auroc"]) < 1e-12
print("ok  AUROC of new-versus-known (fire on a low score) equals the draft's AUROC of known-versus-new, 200 cases")
lab = known.astype(int); thr = ev.fire_threshold(sc, lab, 0.9); fr = ev.fire_rates(sc, lab, thr)
assert abs(fr["detected"] - 0.9) < 2 / (lab == 0).sum() and ev.wake_fraction(0.9, 0.2, (0.1,))["0.1"] == 0.1 * 0.9 + 0.9 * 0.2
t = tg.DistanceTrigger(10); reasons = tg.replay([5, 5, 5, 1, 5, 5], 2.0, t, [4, 4, 4, 4, 4, 4])
assert reasons == [None, None, "relocalize", "new_or_changed", None, "relocalize"], reasons
print("ok  fire threshold, wake fraction and the two wake reasons on a hand-made stream")

# 5. the saved draft models load and have the documented shape
import akida
for f in ("A", "B"):
    m = akida.Model(os.path.join(gl.HERE, f"draft_reference/gate_{f}.fbz"))
    assert m.input_shape == [64, 96, 3] and m.output_shape == [1, 1, 100]
ref = json.load(open(os.path.join(gl.HERE, "draft_reference/results.json")))
assert ref["A"]["params"] == 26052
print("ok  gate_A.fbz and gate_B.fbz load: input 64x96x3, 100 outputs")
print("all checks passed")
