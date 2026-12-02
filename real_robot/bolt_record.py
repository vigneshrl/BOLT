#!/usr/bin/env python3
"""
Record the head camera (colour + depth) together with BOLT's decision ("what the robot has to do to pass") and SONIC's
state. READ-ONLY: connects to cam_stream.py (Jetson), SONIC's state stream (SUB 5557) and the shadow runner's local
decision feed (SUB 5610). Sends nothing to SONIC or the robot.

Writes logs/rec/<name>/:
  video.mp4        colour | depth side by side, with a banner: the model's pick, its P(success), the measured overhead
                   clearance, and the next alternatives (what to do to pass the table)
  frames/          <i>_rgb.jpg (colour as received) and <i>_depth.png (16-bit millimetres, lossless)
  index.jsonl      per frame: time, frame files, the decision in force (full), SONIC base quaternion + joint angles
  decisions.jsonl  every decision received from the shadow runner

    .venv_viz/bin/python bolt_record.py --name table_walk1 [--seconds 60]
Ctrl-C to stop (the video is finalised on exit).
"""
import argparse
import json
import os
import socket
import struct
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COLOR = {"WALK": (80, 200, 80), "CROUCH": (0, 200, 255), "HAND": (0, 140, 255), "ELBOW": (0, 60, 255), "SIDESTEP": (255, 180, 0)}


def recv_exact(s, n):
    b = bytearray()
    while len(b) < n:
        c = s.recv(n - len(b))
        if not c:
            raise ConnectionError("camera stream closed")
        b += c
    return bytes(b)


class Feeds(threading.Thread):
    """latest decision (5610) and SONIC state (5557), both SUB-only"""

    def __init__(self, dec_addr, sonic_addr, dec_log):
        super().__init__(daemon=True)
        self.dec_addr, self.sonic_addr, self.dec_log = dec_addr, sonic_addr, dec_log
        self.dec, self.state, self.lock = None, None, threading.Lock()

    def run(self):
        import msgpack
        import zmq
        ctx = zmq.Context.instance()
        d = ctx.socket(zmq.SUB); d.setsockopt(zmq.SUBSCRIBE, b"dec"); d.connect(self.dec_addr)
        s = ctx.socket(zmq.SUB); s.setsockopt(zmq.SUBSCRIBE, b"g1_debug"); s.setsockopt(zmq.CONFLATE, 1); s.connect(self.sonic_addr)
        poll = zmq.Poller(); poll.register(d, zmq.POLLIN); poll.register(s, zmq.POLLIN)
        while True:
            ev = dict(poll.poll(500))
            if d in ev:
                rec = json.loads(d.recv()[3:])
                with self.lock:
                    self.dec = rec
                self.dec_log.write(json.dumps(rec) + "\n"); self.dec_log.flush()
            if s in ev:
                m = msgpack.unpackb(s.recv()[len(b"g1_debug"):], raw=False)
                with self.lock:
                    self.state = dict(t=time.time(), base_quat=m.get("base_quat"), body_q=m.get("body_q"), index=m.get("index"))

    def latest(self):
        with self.lock:
            return self.dec, self.state


def banner(width, dec, now):
    img = np.zeros((96, width, 3), np.uint8)
    if dec is None:
        lines, col = ["BOLT: no decision feed (is bolt_shadow.py running?)", ""], (160, 160, 160)
    elif "waiting" in dec:
        lines, col = [f"BOLT waiting: {dec['waiting']}", ""], (160, 160, 160)
    else:
        age = now - dec["t"]
        col = next((c for k, c in COLOR.items() if dec["label"].startswith(k)), (255, 255, 255))
        if age > 1.0:
            col = (120, 120, 120)
        alts = "   ".join(f"{r['label']} {r['p']:.2f}" for r in dec["table"][1:4])
        lines = [f"TO PASS: {dec['label']}   (P success {dec['p']:.2f})" + (f"   [stale {age:.1f} s]" if age > 1.0 else ""),
                 f"{dec['geometry']}   |   next: {alts}"]
    cv2.putText(img, lines[0], (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2, cv2.LINE_AA)
    cv2.putText(img, lines[1], (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=time.strftime("rec_%Y%m%d_%H%M%S"))
    ap.add_argument("--cam-host", default="192.168.123.164"); ap.add_argument("--cam-port", type=int, default=5600)
    ap.add_argument("--dec", default="tcp://127.0.0.1:5610"); ap.add_argument("--sonic", default="tcp://127.0.0.1:5557")
    ap.add_argument("--seconds", type=float, default=0.0)
    a = ap.parse_args()
    name, i = a.name, 2
    while os.path.exists(os.path.join(HERE, "logs", "rec", name)):           # never append to / overwrite an earlier recording
        name, i = f"{a.name}_{i}", i + 1
    if name != a.name:
        print(f"[record] logs/rec/{a.name} exists -> this recording is logs/rec/{name}", flush=True)
    out = os.path.join(HERE, "logs", "rec", name); os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    flog = open(os.path.join(out, "decisions.jsonl"), "a"); fidx = open(os.path.join(out, "index.jsonl"), "a")
    feeds = Feeds(a.dec, a.sonic, flog); feeds.start()
    vw, n, t0 = None, 0, time.time()
    t_end = t0 + a.seconds if a.seconds > 0 else float("inf")
    print(f"[record] -> {out}  (Ctrl-C to stop)", flush=True)
    try:
        while time.time() < t_end:
            try:
                s = socket.create_connection((a.cam_host, a.cam_port), timeout=3.0); s.settimeout(5.0)
            except OSError as e:
                print(f"[record] camera not available ({e}); retrying", flush=True); time.sleep(2.0); continue
            print(f"[record] camera connected", flush=True)
            try:
                while time.time() < t_end:
                    h = json.loads(recv_exact(s, struct.unpack(">I", recv_exact(s, 4))[0]))
                    jpg = recv_exact(s, h["n_rgb"]); png = recv_exact(s, h["n_depth"])
                    now = time.time()
                    dec, st = feeds.latest()
                    open(os.path.join(out, "frames", f"{n:06d}_rgb.jpg"), "wb").write(jpg)
                    open(os.path.join(out, "frames", f"{n:06d}_depth.png"), "wb").write(png)
                    fidx.write(json.dumps(dict(i=n, t=now, rgb=f"frames/{n:06d}_rgb.jpg", depth=f"frames/{n:06d}_depth.png",
                                               intr={k: h[k] for k in ("fx", "fy", "cx", "cy", "w", "h")},
                                               decision=dec, state=st)) + "\n")
                    bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    mm = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
                    dv = cv2.applyColorMap(np.clip(mm / 4000.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET); dv[mm == 0] = 0
                    frame = np.vstack([np.hstack([bgr, dv]), banner(bgr.shape[1] * 2, dec, now)])
                    if vw is None:
                        vw = cv2.VideoWriter(os.path.join(out, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0,
                                             (frame.shape[1], frame.shape[0]))
                    vw.write(frame)
                    n += 1
                    if n % 50 == 0:
                        lab = dec.get("label", dec.get("waiting", "?")) if dec else "no decision"
                        print(f"[record] {n} frames ({n / (time.time() - t0):.1f} Hz)  current: {lab}", flush=True)
            except (OSError, ConnectionError, ValueError) as e:
                print(f"[record] camera dropped ({e}); reconnecting", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if vw is not None:
            vw.release()
        flog.close(); fidx.close()
        print(f"[record] {n} frames -> {out}/video.mp4", flush=True)


if __name__ == "__main__":
    main()
