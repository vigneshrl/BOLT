#!/usr/bin/env python3
"""
Is the real robot's input inside what the model was trained on? (lesson of 11-15: a camera / command-history input the model
never saw made it crawl everywhere - see memory crawl-everywhere-diagnosis). Run on a record_session.py recording BEFORE any
closed-loop test.

  --make-train-stats   (server, once) sample training moments (manifest v7, G1 SONIC) -> train_stats.json
  --session <dir>      compare a recording to train_stats.json: per quantity the real median vs the training p1 / p50 / p99,
                       flag = OUTSIDE when the real median is outside [p1, p99].

Quantities: image brightness / contrast / colour balance (RGB resized to the training 224x224), depth valid fraction and median,
floor pitch of the camera (deg, plane fit), camera field of view, body tilt and gyro magnitude (IMU).

    python3 check_inputs.py --session logs/standing_hall
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STATS = os.path.join(HERE, "train_stats.json")


def img_stats(rgb, depth):
    rgb = np.asarray(rgb, np.float32); g = rgb.mean(-1)
    d = np.asarray(depth, np.float32); ok = np.isfinite(d) & (d > 0.05) & (d < 20)
    return dict(brightness=float(g.mean()), contrast=float(g.std()), red_minus_blue=float(rgb[..., 0].mean() - rgb[..., 2].mean()),
                depth_valid=float(ok.mean()), depth_median=float(np.median(d[ok])) if ok.any() else float("nan"))


def to_train_format(rgb, depth, K):
    """centre-crop to a square and resize to 224 (the training image size). The FOV difference cannot be undone here; it is
    reported separately."""
    import cv2
    H, W = rgb.shape[:2]; s = min(H, W); y0, x0 = (H - s) // 2, (W - s) // 2
    r = cv2.resize(rgb[y0:y0 + s, x0:x0 + s], (224, 224), interpolation=cv2.INTER_AREA)
    d = cv2.resize(np.nan_to_num(depth[y0:y0 + s, x0:x0 + s].astype(np.float32), nan=0.0), (224, 224), interpolation=cv2.INTER_NEAREST)
    d[d <= 0] = np.nan
    return r, d


def make_train_stats(n=600):
    R = os.path.abspath(os.path.join(HERE, ".."))
    sys.path.insert(0, R); import bolt  # noqa: E401,F401  (puts every BOLT code folder on sys.path)
    import branch_dataset as DB
    from record_session import floor_pitch
    rows = [json.loads(l) for l in open(os.path.join(R, "data", "gen_train", "gen5b", "manifest_g1s_v7.jsonl"))]
    rows = [r for r in rows if r["base"] == "g1s" and r["group"] == "A"]
    rng = np.random.default_rng(0); rows = [rows[i] for i in rng.choice(len(rows), min(n, len(rows)), replace=False)]
    K = np.array([[12.0 / 20.955 * 224, 0, 112], [0, 12.0 / 20.955 * 224, 112], [0, 0, 1.0]])
    S = {}; cache = {}
    for r in rows:
        z = cache.get(r["br"])
        if z is None:
            z = cache[r["br"]] = np.load(r["br"], allow_pickle=True)
        o = DB.obs_at5b(z, r["moment"])
        st = img_stats(o["rgb"], o["depth"]); p = floor_pitch(np.asarray(o["depth"], np.float32), K)
        if p is not None:
            st["floor_pitch_deg"] = p
        pb = np.asarray(o["prop_base"], float)
        g = pb[:, 6:9]; st["tilt_deg"] = float(np.degrees(np.arccos(np.clip(-g[:, 2] / np.linalg.norm(g, axis=1).clip(1e-6), -1, 1))).mean())
        st["gyro_rms"] = float(np.sqrt((pb[:, 3:6] ** 2).sum(1).mean()))
        for k, v in st.items():
            S.setdefault(k, []).append(v)
        if len(cache) > 40:
            cache.clear()
    out = {k: dict(p1=float(np.nanpercentile(v, 1)), p50=float(np.nanpercentile(v, 50)), p99=float(np.nanpercentile(v, 99)), n=len(v))
           for k, v in S.items()}
    out["fov_deg"] = dict(p1=82.2, p50=82.2, p99=82.2, n=1)
    json.dump(out, open(STATS, "w"), indent=1)
    for k, v in out.items():
        print(f"{k:16s} p1 {v['p1']:8.3f}  p50 {v['p50']:8.3f}  p99 {v['p99']:8.3f}  (n {v['n']})")


def check_session(d):
    from record_session import floor_pitch
    T = json.load(open(STATS)); meta = json.load(open(os.path.join(d, "meta.json")))
    K = np.array(meta["K"]); S = {}
    for f in sorted(glob.glob(os.path.join(d, "frames_*.npz"))):
        z = np.load(f); rgb, dep = to_train_format(z["rgb"], z["depth"].astype(np.float32), K)
        st = img_stats(rgb, dep)
        p = floor_pitch(z["depth"].astype(np.float32), K)
        if p is not None:
            st["floor_pitch_deg"] = p
        if "quat" in z.files:
            w, x, y, zz = z["quat"]; gz = 1 - 2 * (x * x + y * y)
            st["tilt_deg"] = float(math.degrees(math.acos(max(-1.0, min(1.0, gz)))))
            st["gyro_rms"] = float(np.linalg.norm(z["w_b"]))
        for k, v in st.items():
            S.setdefault(k, []).append(v)
    S["fov_deg"] = [max(meta["fov_deg"])]
    print(f"session {d}: {len(glob.glob(os.path.join(d, 'frames_*.npz')))} frames, camera fov {meta['fov_deg'][0]:.1f} x {meta['fov_deg'][1]:.1f} deg")
    print(f"{'quantity':16s} {'real':>9s}   {'train p1':>9s} {'p50':>9s} {'p99':>9s}   verdict")
    bad = 0
    for k, t in T.items():
        if k not in S:
            print(f"{k:16s} {'-':>9s}   {t['p1']:9.3f} {t['p50']:9.3f} {t['p99']:9.3f}   not measured"); continue
        r = float(np.nanmedian(S[k])); ok = t["p1"] - 1e-6 <= r <= t["p99"] + 1e-6
        bad += not ok
        print(f"{k:16s} {r:9.3f}   {t['p1']:9.3f} {t['p50']:9.3f} {t['p99']:9.3f}   {'ok' if ok else 'OUTSIDE TRAINING RANGE'}")
    print(f"\n{bad} quantities outside the training range." + (" Fix these before any closed-loop run (PLAN.md)." if bad else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-train-stats", action="store_true"); ap.add_argument("--session", default="")
    a = ap.parse_args()
    if a.make_train_stats:
        make_train_stats()
    if a.session:
        check_session(a.session)
