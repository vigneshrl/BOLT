#!/usr/bin/env python3
"""
READ-ONLY D435i streamer for the Jetson (robot head camera). Commands nothing on the robot.

Opens colour + depth (aligned to colour) and serves them to every connected TCP client (fox_viz.py, bolt_shadow.py, bolt_record.py on cral01):
  per frame: 4-byte big-endian header length | JSON header | JPEG colour bytes | PNG 16-bit depth bytes (millimetres)
The header carries the intrinsics (fx, fy, cx, cy, w, h) and byte counts. Clients may come and go at any time.

Needs only what is already on the Jetson: python3.8 + numpy + cv2, and pyrealsense2 from the isolated folder:
    cd ~/xfeas_cam && PYTHONPATH=~/xfeas_cam/rs_pkgs python3 cam_stream.py [--hz 10] [--bind 192.168.123.164] [--port 5600]
Colour must be free first (videohub_pc4 stopped; see g1 bring-up notes). Ctrl-C to stop.
"""
import argparse
import json
import socket
import struct
import threading
import time

import cv2
import numpy as np
import pyrealsense2 as rs

ap = argparse.ArgumentParser()
ap.add_argument("--bind", default="192.168.123.164", help="robot-network address only (not wifi)")
ap.add_argument("--port", type=int, default=5600)
ap.add_argument("--hz", type=float, default=10.0)
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--jpeg-quality", type=int, default=80)
a = ap.parse_args()

pipe, cfg = rs.pipeline(), rs.config()
cfg.enable_stream(rs.stream.depth, a.width, a.height, rs.format.z16, 30)
cfg.enable_stream(rs.stream.color, a.width, a.height, rs.format.bgr8, 30)
prof = pipe.start(cfg)
scale = prof.get_device().first_depth_sensor().get_depth_scale()
ci = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
align = rs.align(rs.stream.color)
intr = dict(fx=ci.fx, fy=ci.fy, cx=ci.ppx, cy=ci.ppy, w=ci.width, h=ci.height)
print(f"[cam_stream] colour+depth {ci.width}x{ci.height}, depth scale {scale}, serving on {a.bind}:{a.port} at {a.hz} Hz")

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind((a.bind, a.port)); srv.listen(4)
clients, lock = [], threading.Lock()


def accept_loop():
    while True:
        try:
            conn, peer = srv.accept()
        except OSError:
            return
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); conn.settimeout(1.0)
        with lock:
            clients.append((conn, peer))
        print(f"[cam_stream] client {peer[0]}:{peer[1]} connected ({len(clients)} total)", flush=True)


threading.Thread(target=accept_loop, daemon=True).start()
dt = 1.0 / a.hz
n, t0, t_next = 0, time.time(), 0.0
try:
    while True:
        fs = align.process(pipe.wait_for_frames(2000))     # always drain the pipeline
        now = time.time()
        with lock:
            have = bool(clients)
        if not have or now < t_next:
            continue
        t_next = now + dt
        c, d = fs.get_color_frame(), fs.get_depth_frame()
        if not c or not d:
            continue
        bgr = np.asanyarray(c.get_data())
        mm = (np.asanyarray(d.get_data()).astype(np.float32) * (scale * 1000.0)).clip(0, 65535).astype(np.uint16)
        ok1, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality])
        ok2, png = cv2.imencode(".png", mm, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not (ok1 and ok2):
            continue
        hdr = json.dumps(dict(intr, seq=n, n_rgb=len(jpg), n_depth=len(png))).encode()
        pkt = struct.pack(">I", len(hdr)) + hdr + jpg.tobytes() + png.tobytes()
        with lock:
            for conn, peer in list(clients):
                try:
                    conn.sendall(pkt)
                except OSError as e:
                    print(f"[cam_stream] client {peer[0]}:{peer[1]} gone ({type(e).__name__})", flush=True)
                    clients.remove((conn, peer)); conn.close()
        n += 1
        if n % 100 == 0:
            print(f"[cam_stream] {n} frames sent ({n / (time.time() - t0):.1f} Hz) to {len(clients)} client(s)", flush=True)
except KeyboardInterrupt:
    pass
finally:
    pipe.stop(); srv.close()
    print("[cam_stream] stopped")
