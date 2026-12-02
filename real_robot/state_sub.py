#!/usr/bin/env python3
"""
Real G1: subscribe to GEAR-SONIC's state stream (gear_sonic_deploy `--output-type zmq`, default port 5557, topic "g1_debug").
Message = topic prefix + one msgpack map per control tick (zmq_output_handler.hpp pack_combined_state): base_quat (wxyz),
base_ang_vel, body_torso_quat, body_q / body_dq (29, MuJoCo order), hand q/dq, targets, ...

StateBuffer keeps the last 2 s at 50 Hz (the model's proprio window: 100 samples, xembody/robots.ProprioBuffer) and gives the
quantities the layer needs that the robot really measures:
  g_b  gravity in the base frame (from base_quat)            -> prop_base cols 6-8
  w_b  base angular velocity                                  -> prop_base cols 3-5
  q, dq (29)                                                  -> prop_joints channels 0-1 (q - q_default, dq)
NOT in this stream (must come from elsewhere; see PLAN.md):
  v_b  base linear velocity (prop_base cols 0-2, decision state g5_vx)  -> odometry / leg-kinematics estimator
  tau  joint torques (prop_joints channel 2)                  -> Unitree rt/lowstate tau_est (separate DDS subscriber)
  hands 7+7 (sim had 43 joints)                               -> left_hand_q / right_hand_q if Dex3 is fitted, else defaults

    python3 state_sub.py --host <robot-ip> --seconds 20 --out logs/state_gantry.npz     # record + print rates
"""
import argparse
import threading
import time
from collections import deque

import numpy as np

KEYS = ("base_quat", "base_ang_vel", "body_torso_quat", "body_q", "body_dq", "left_hand_q", "right_hand_q", "ros_timestamp", "index")


def quat_rotate_inv(q, v):
    """rotate world vector v into the body frame of quaternion q (w,x,y,z)"""
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R.T @ np.asarray(v, float)


def decode(raw, topic=b"g1_debug"):
    import msgpack
    if not raw.startswith(topic):
        return None
    m = msgpack.unpackb(raw[len(topic):], raw=False)
    return {k: (np.asarray(m[k], float) if isinstance(m.get(k), (list, tuple)) else m.get(k)) for k in KEYS if k in m}


class StateBuffer:
    def __init__(self, seconds=2.0, hz=50.0):
        self.n = int(round(seconds * hz)); self.dt = 1.0 / hz
        self.buf = deque(maxlen=self.n); self.t_last = 0.0; self.count = 0; self.lock = threading.Lock()

    def push(self, t, s):
        """downsample to `hz` (SONIC publishes every 20 ms control tick; keep one sample per dt)"""
        if t - self.t_last < self.dt * 0.9:
            return
        self.t_last = t
        q = s["base_quat"]; g_b = quat_rotate_inv(q, (0.0, 0.0, -1.0))
        rec = dict(t=t, quat=q, w_b=np.asarray(s.get("base_ang_vel", np.zeros(3)), float), g_b=g_b,
                   q=np.asarray(s["body_q"], float), dq=np.asarray(s["body_dq"], float))
        with self.lock:
            self.buf.append(rec); self.count += 1

    def full(self):
        return len(self.buf) >= self.n

    def latest(self):
        with self.lock:
            return self.buf[-1] if self.buf else None

    def arrays(self):
        with self.lock:
            B = list(self.buf)
        return dict(t=np.array([b["t"] for b in B]), quat=np.stack([b["quat"] for b in B]), w_b=np.stack([b["w_b"] for b in B]),
                    g_b=np.stack([b["g_b"] for b in B]), q=np.stack([b["q"] for b in B]), dq=np.stack([b["dq"] for b in B]))


class StateSubscriber:
    def __init__(self, host="localhost", port=5557, topic="g1_debug", buffer=None, keep_raw=False):
        import zmq
        self.ctx = zmq.Context(); self.sock = self.ctx.socket(zmq.SUB)
        self.sock.connect(f"tcp://{host}:{port}"); self.sock.setsockopt(zmq.SUBSCRIBE, topic.encode())
        self.sock.setsockopt(zmq.RCVTIMEO, 500)
        self.topic = topic.encode(); self.buf = buffer or StateBuffer(); self.keep_raw = keep_raw; self.raw = []
        self.n_msg = 0; self.t0 = None; self._run = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        import zmq
        while self._run:
            try:
                raw = self.sock.recv()
            except zmq.Again:
                continue
            s = decode(raw, self.topic)
            if s is None or "body_q" not in s or "base_quat" not in s:
                continue
            t = time.time(); self.t0 = self.t0 or t; self.n_msg += 1
            self.buf.push(t, s)
            if self.keep_raw:
                self.raw.append((t, s))

    def rate(self):
        return self.n_msg / max(time.time() - (self.t0 or time.time()), 1e-6)

    def close(self):
        self._run = False


def _selftest():
    """decode a synthetic message packed the way zmq_output_handler.hpp does"""
    import msgpack
    m = {"control_loop_type": "cpp", "index": 7, "ros_timestamp": 0.0, "base_quat": [1.0, 0, 0, 0], "base_ang_vel": [0, 0, 0.1],
         "body_torso_quat": [1.0, 0, 0, 0], "body_q": list(np.linspace(-0.1, 0.1, 29)), "body_dq": [0.0] * 29}
    s = decode(b"g1_debug" + msgpack.packb(m))
    b = StateBuffer(); b.push(time.time(), s)
    r = b.latest()
    assert np.allclose(r["g_b"], [0, 0, -1]) and r["q"].shape == (29,)
    print("[selftest] decode ok:", {k: (v.shape if hasattr(v, 'shape') else v) for k, v in s.items()}, "g_b", r["g_b"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost"); ap.add_argument("--port", type=int, default=5557)
    ap.add_argument("--seconds", type=float, default=10.0); ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest(); raise SystemExit(0)
    sub = StateSubscriber(a.host, a.port, keep_raw=bool(a.out))
    t_end = time.time() + a.seconds
    while time.time() < t_end:
        time.sleep(1.0)
        r = sub.buf.latest()
        if r is None:
            print("[state_sub] no message yet (is the deploy running with --output-type zmq, right host/port?)"); continue
        tilt = np.degrees(np.arccos(np.clip(-r["g_b"][2], -1, 1)))
        print(f"[state_sub] {sub.rate():5.1f} msg/s  buffer {len(sub.buf.buf)}/{sub.buf.n}  tilt {tilt:5.1f} deg  "
              f"gyro {np.round(r['w_b'], 2)}  |dq| {np.abs(r['dq']).max():.2f}")
    sub.close()
    if a.out:
        T = [t for t, _ in sub.raw]
        np.savez_compressed(a.out, t=np.array(T), **{k: np.stack([np.asarray(s[k], float) for _, s in sub.raw])
                                                       for k in ("base_quat", "base_ang_vel", "body_q", "body_dq") if sub.raw})
        print(f"[state_sub] saved {len(T)} messages -> {a.out}")
