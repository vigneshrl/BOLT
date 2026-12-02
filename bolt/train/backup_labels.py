#!/usr/bin/env python
"""Relabels the branch outcomes with a one-step backup (Bellman-style): a command's label also reflects how well the
best follow-up command did from where it led. The current model (v7) is trained with these labels.

Details:
11-11: one-step lookahead ("Bellman backup") relabel of gen5b branch labels.

Problem: a branch holds its command to the end of the run, so "keep walking" at d = 2.0 m is labelled with walking INTO the
overhang (SONIC overhang A moments: stock success 0 % at every distance). The model therefore learns "switch now" everywhere.

Fix (labels only, no new data): if a branch's run carries LATER moments (b_run == m_run of a later moment, e.g. the stock
prefix of the A moments, or the low1 branch at d0.5 that is the prefix of the B:low1 moments), its label becomes the label of
the BEST branch at the next moment on that run (the robot may still switch there). Done from the last moment backwards, so
labels propagate along the chain. Best = max success, then min fell, then min t_goal.

Writes one sidecar per branch file:  <out>/<basename of br>.npz  with y_<key> arrays (same length as the branch arrays) and
y_backed (bool: label replaced). trainer --y-backup <out> reads these instead of the branch file's y_* arrays.

    python bolt/train/backup_labels.py --manifest data/gen_train/gen5b/manifest_g1s_v5.jsonl --out data/gen_train/gen5b/backup_v5
"""

import bolt  # noqa: F401  (puts every BOLT code folder on sys.path)
import argparse, json, os
import numpy as np

KEYS = ("success", "success_tilt", "fell", "fell_tilt", "contact", "stall", "progress", "t_goal")

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

brs = sorted({json.loads(l)["br"] for l in open(args.manifest)})
tot = dict(files=0, backed=0, raised=0, lowered=0)
for br in brs:
    z = np.load(br, allow_pickle=True)
    b_m, b_run = np.asarray(z["b_moment"]), np.asarray(z["b_run"])
    m_run, m_arc = np.asarray(z["m_run"]), np.asarray(z["m_arc"], float)
    Y = {k: np.asarray(z[f"y_{k}"], np.float64).copy() for k in KEYS}
    g1t = str(z["robot"]) == "g1" and str(z["base"]) != "g1s"
    sk, fk = ("success_tilt", "fell_tilt") if g1t else ("success", "fell")  # same label choice as trainer
    backed = np.zeros(len(b_m), bool)
    order = np.argsort(-m_arc)  # last moment first
    for i in order:  # each branch of moment i
        for b in np.where(b_m == i)[0]:
            r = b_run[b]
            later = [j for j in range(len(m_run)) if m_run[j] == r and m_arc[j] > m_arc[i] + 1e-6]
            if not later:
                continue
            j = min(later, key=lambda q: m_arc[q])
            opts = np.where(b_m == j)[0]
            if len(opts) == 0:
                continue

            def key(q):
                tg = Y["t_goal"][q]
                return (-np.nan_to_num(Y[sk][q]), np.nan_to_num(Y[fk][q], nan=1.0), tg if np.isfinite(tg) else 1e9)

            q = min(opts, key=key)
            old = Y[sk][b]
            for k in KEYS:
                Y[k][b] = Y[k][q]
            backed[b] = True
            tot["backed"] += 1
            tot["raised"] += int(Y[sk][b] > old + 0.5)
            tot["lowered"] += int(Y[sk][b] < old - 0.5)
    np.savez(os.path.join(args.out, os.path.basename(br)), y_backed=backed, **{f"y_{k}": Y[k] for k in KEYS})
    tot["files"] += 1
print(json.dumps(tot))
