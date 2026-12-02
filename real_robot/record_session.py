#!/usr/bin/env python3
"""
Real G1: record the head D435i (RGB + aligned depth) together with SONIC's state stream, for offline replay / shadow checks.
Nothing is commanded. Drive the robot with the gamepad / keyboard (or leave it standing) while this records.

Saves <out>/<name>/frames_XXXX.npz chunks (every --hz Hz): rgb (H,W,3 uint8), depth (H,W float32 metres, aligned to colour),
plus the latest SONIC state (base_quat, base_ang_vel, body_q, body_dq) and wall time; meta.json holds the camera intrinsics,
the depth scale and the measured camera pitch (from the IMU gravity + the floor plane, see below).

TRAINING CAMERA (what the model expects; scripts/common/camera_mount.py g1_head_php + gen/clearmap.intrinsics):
  torso_link (0.01, 0.01, 0.44), optical axis 27.0 deg below the torso's forward axis, square 224x224 pinhole,
  focal 12 mm / aperture 20.955 mm  ->  82.2 deg horizontal AND vertical field of view.
The stock G1 D435i mount (urdf d435_joint) is ~47.6 deg down, and the D435i colour FOV is ~69 x 42 deg (depth ~87 x 58 deg):
meta.json reports the measured pitch and the FOV so check_inputs.py can quantify the mismatch BEFORE any closed-loop run.

    python3 record_session.py --state-host localhost --seconds 60 --name standing_hall --hz 4
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TRAIN_CAM = dict(pitch_deg=27.0, fov_deg=2 * math.degrees(math.atan(0.5 * 20.955 / 12.0)), size=224,
                 mount="torso_link (0.01, 0.01, 0.44) m")


def floor_pitch(depth, K, max_pts=4000):
    """camera pitch below horizontal from a RANSAC plane fit of the lower image half (floor), degrees; None if no floor"""
    H, W = depth.shape
    v, u = np.mgrid[H // 2:H:4, 0:W:4]
    z = depth[H // 2::4, ::4]
    ok = np.isfinite(z) & (z > 0.3) & (z < 4.0)
    if ok.sum() < 200:
        return None
    x = (u[ok] - K[0, 2]) / K[0, 0] * z[ok]; y = (v[ok] - K[1, 2]) / K[1, 1] * z[ok]
    P = np.stack([x, y, z[ok]], 1)
    if len(P) > max_pts:
        P = P[np.random.default_rng(0).choice(len(P), max_pts, replace=False)]
    best = None; rng = np.random.default_rng(1)
    for _ in range(200):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        n /= nn; d = -n @ a
        inl = np.abs(P @ n + d) < 0.02
        if best is None or inl.sum() > best[0]:
            best = (inl.sum(), n, d)
    if best is None or best[0] < 0.3 * len(P):
        return None
    n = best[1] if best[1][1] < 0 else -best[1]          # camera frame: x right, y down, z forward; floor normal points "up" (-y)
    # angle between the optical axis (0,0,1) and the floor plane = pitch below horizontal
    return float(math.degrees(math.asin(abs(n[2]))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-host", default="localhost"); ap.add_argument("--state-port", type=int, default=5557)
    ap.add_argument("--no-state", action="store_true", help="camera only (deploy not running)")
    ap.add_argument("--seconds", type=float, default=60.0); ap.add_argument("--hz", type=float, default=4.0)
    ap.add_argument("--name", default=time.strftime("session_%Y%m%d_%H%M%S")); ap.add_argument("--out", default="logs")
    ap.add_argument("--width", type=int, default=848); ap.add_argument("--height", type=int, default=480)
    a = ap.parse_args()
    import pyrealsense2 as rs
    out = os.path.join(a.out, a.name); os.makedirs(out, exist_ok=True)
    pipe = rs.pipeline(); cfg = rs.config()
    cfg.enable_stream(rs.stream.depth, a.width, a.height, rs.format.z16, 30)
    cfg.enable_stream(rs.stream.color, a.width, a.height, rs.format.rgb8, 30)
    prof = pipe.start(cfg); align = rs.align(rs.stream.color)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    ci = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[ci.fx, 0, ci.ppx], [0, ci.fy, ci.ppy], [0, 0, 1.0]])
    fov = (2 * math.degrees(math.atan(ci.width / 2 / ci.fx)), 2 * math.degrees(math.atan(ci.height / 2 / ci.fy)))
    sub = None
    if not a.no_state:
        from state_sub import StateSubscriber
        sub = StateSubscriber(a.state_host, a.state_port, keep_raw=False)
    for _ in range(30):                                     # auto-exposure settle
        pipe.wait_for_frames()
    print(f"[record] colour {ci.width}x{ci.height} fov {fov[0]:.1f} x {fov[1]:.1f} deg (training {TRAIN_CAM['fov_deg']:.1f} square)")
    pitches = []; n = 0; t_end = time.time() + a.seconds; dt = 1.0 / a.hz; t_next = 0.0
    try:
        while time.time() < t_end:
            fr = align.process(pipe.wait_for_frames())
            t = time.time()
            if t < t_next:
                continue
            t_next = t + dt
            rgb = np.asanyarray(fr.get_color_frame().get_data()).copy()
            dep = np.asanyarray(fr.get_depth_frame().get_data()).astype(np.float32) * scale
            dep[dep <= 0] = np.nan
            p = floor_pitch(dep, K)
            if p is not None:
                pitches.append(p)
            st = sub.buf.latest() if sub else None
            np.savez_compressed(os.path.join(out, f"frames_{n:04d}.npz"), t=t, rgb=rgb, depth=dep.astype(np.float16),
                                **({} if st is None else dict(quat=st["quat"], w_b=st["w_b"], q=st["q"], dq=st["dq"])))
            n += 1
            if n % 8 == 0:
                print(f"[record] {n} frames  floor pitch {np.median(pitches) if pitches else float('nan'):.1f} deg "
                      f"(training 27.0)  state {'ok' if st is not None else 'MISSING'}")
    finally:
        pipe.stop()
        meta = dict(name=a.name, n=n, hz=a.hz, K=K.tolist(), width=ci.width, height=ci.height, fov_deg=fov, depth_scale=scale,
                    floor_pitch_deg_median=float(np.median(pitches)) if pitches else None, train_cam=TRAIN_CAM,
                    state=not a.no_state)
        json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
        print(f"[record] {n} frames -> {out}  measured pitch {meta['floor_pitch_deg_median']} deg vs training 27.0")
