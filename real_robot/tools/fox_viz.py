#!/usr/bin/env python3
"""
READ-ONLY live view of the real G1 in Foxglove (run on cral01). Sends NOTHING to SONIC or the robot:
it only SUBscribes to SONIC's state stream (ZMQ, port 5557) and reads the head camera from cam_stream.py on the Jetson.

Publishes on a Foxglove WebSocket server (ws://localhost:8765):
  /tf                 G1 link frames from SONIC's joint angles + IMU orientation (URDF forward kinematics), camera frames
  /camera/color       head D435i colour (JPEG)          /camera/calibration  intrinsics (for image overlays / 3D frustum)
  /camera/depth       depth, colour-mapped 0-4 m        /camera/points       coloured point cloud in the camera frame
  /sonic/state        JSON: base roll/pitch/yaw, joint angles, motor temperatures (max winding/driver per joint), rate
  /robot/status       3D text above the head: hottest motor, state age
The robot model (URDF + meshes) is served to Foxglove as package://g1/g1_29dof.urdf (asset handler).

    .venv_viz/bin/python tools/fox_viz.py                      # SONIC on this PC + camera on the Jetson
    .venv_viz/bin/python tools/fox_viz.py --no-cam             # robot model only
    .venv_viz/bin/python tools/fox_viz.py --mcap logs/viz/run1.mcap   # also record everything for replay in Foxglove

Base position is NOT measured (no odometry): the pelvis is placed so the lower foot touches z = 0; heading drifts with the IMU.
"""
import argparse
import json
import math
import os
import socket
import struct
import threading
import time

import cv2
import numpy as np
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import foxglove
from foxglove.messages import (CameraCalibration, Color, CompressedImage, FrameTransform, FrameTransforms, PackedElementField,
                               PackedElementFieldNumericType, PointCloud, Pose, Quaternion, SceneEntity, SceneUpdate,
                               TextPrimitive, Timestamp, Vector3)

from g1_fk import (CAM_XYZ, JOINTS, SOLE_BELOW_ANKLE, URDF_DEFAULT, Urdf, quat_xyzw, rot_quat_wxyz, rot_rpy)


def stamp(ns):
    return Timestamp(sec=ns // 1_000_000_000, nsec=ns % 1_000_000_000)


def tf(ns, parent, child, R, p):
    x, y, z, w = quat_xyzw(R)
    return FrameTransform(timestamp=stamp(ns), parent_frame_id=parent, child_frame_id=child,
                          translation=Vector3(x=float(p[0]), y=float(p[1]), z=float(p[2])), rotation=Quaternion(x=x, y=y, z=z, w=w))


# ---------------------------------------------------------------- SONIC state (read-only SUB)
class SonicState(threading.Thread):
    def __init__(self, host, port, urdf, cam_pitch, tf_hz=30.0):
        super().__init__(daemon=True)
        self.host, self.port, self.urdf, self.cam_pitch, self.dt = host, port, urdf, cam_pitch, 1.0 / tf_hz
        self.last_rx = 0.0; self.count = 0; self.status = "no SONIC state yet"
        self.q = {}; self.R_base = np.eye(3); self.lock = threading.Lock()

    def run(self):
        import msgpack
        import zmq
        sock = zmq.Context.instance().socket(zmq.SUB)           # SUB only: this script never sends to SONIC
        sock.setsockopt(zmq.RCVTIMEO, 500); sock.setsockopt(zmq.RCVHWM, 10)
        sock.setsockopt(zmq.SUBSCRIBE, b"g1_debug"); sock.connect(f"tcp://{self.host}:{self.port}")
        t_pub, t_rate, n_rate, rate = 0.0, time.time(), 0, 0.0
        while True:
            try:
                raw = sock.recv()
            except zmq.Again:
                continue
            m = msgpack.unpackb(raw[len(b"g1_debug"):], raw=False)
            now = time.time(); self.last_rx = now; self.count += 1; n_rate += 1
            if now - t_rate > 1.0:
                rate, n_rate, t_rate = n_rate / (now - t_rate), 0, now
            if now - t_pub < self.dt:
                continue
            t_pub = now
            bq = m.get("body_q") or []
            q = {JOINTS[i] + "_joint": float(bq[i]) for i in range(min(29, len(bq)))}
            R_base = rot_quat_wxyz(m.get("base_quat") or (1, 0, 0, 0))
            with self.lock:
                self.q, self.R_base = q, R_base
            temps = m.get("motor_temperature") or []
            tj = {JOINTS[i]: max(temps[2 * i], temps[2 * i + 1]) for i in range(min(29, len(temps) // 2))}
            hot = max(tj.items(), key=lambda kv: kv[1]) if tj else ("-", float("nan"))
            Rb = R_base
            rpy = [math.degrees(math.atan2(Rb[2, 1], Rb[2, 2])), math.degrees(-math.asin(max(-1, min(1, Rb[2, 0])))),
                   math.degrees(math.atan2(Rb[1, 0], Rb[0, 0]))]
            foxglove.log("/sonic/state", dict(index=m.get("index"), rate_hz=round(rate, 1), base_rpy_deg=rpy,
                                              q={k[:-6]: v for k, v in q.items()}, temp=tj, temp_max=hot[1], temp_max_joint=hot[0]))
            self.status = f"SONIC {rate:.0f} Hz | hottest {hot[0]} {hot[1]:.0f} C"


class XfeasFeed(threading.Thread):
    """the shadow runner's LOCAL decision feed (SUB tcp://127.0.0.1:5610): /xfeas/decision, /xfeas/model_view"""

    def __init__(self, addr):
        super().__init__(daemon=True)
        self.addr = addr; self.text = ""; self.t = 0.0

    def run(self):
        import zmq
        s = zmq.Context.instance().socket(zmq.SUB)
        s.setsockopt(zmq.SUBSCRIBE, b"dec"); s.setsockopt(zmq.SUBSCRIBE, b"img"); s.connect(self.addr)
        while True:
            raw = s.recv(); ns = time.time_ns()
            if raw.startswith(b"img"):
                foxglove.log("/xfeas/model_view", CompressedImage(timestamp=stamp(ns), frame_id="xfeas_model_view", data=raw[3:], format="jpeg"))
                continue
            rec = json.loads(raw[3:])
            if "waiting" in rec:
                self.text = f"BOLT waiting: {rec['waiting']}"
            else:
                foxglove.log("/xfeas/decision", dict(pick=rec["pick"], label=rec["label"], how=rec["how"], p=rec["p"], U=rec["U"],
                                                     geometry=rec["geometry"], fd=rec["fd"], notes=rec["notes"], ms=rec["ms"],
                                                     table={r["label"]: dict(p=r["p"], U=r["U"], p_fall=r["p_fall"]) for r in rec["table"]}))
                self.text = f"TO PASS: {rec['label']}  (p {rec['p']:.2f}) | {rec['geometry']}"
            self.t = time.time()


def publish_tf(urdf, sonic, cam_pitch_deg, xf=None):
    ns = time.time_ns()
    with sonic.lock:
        q, R_base = dict(sonic.q), sonic.R_base.copy()
    local = urdf.local(q)
    W = urdf.world(local, R_base)
    feet = [W[l][1][2] for l in ("left_ankle_roll_link", "right_ankle_roll_link") if l in W]
    z = -(min(feet) - SOLE_BELOW_ANKLE) if feet else 0.78
    out = [tf(ns, "world", urdf.root, R_base, (0, 0, z))]
    out += [tf(ns, par, ch, R, p) for par, ch, R, p in local]
    out.append(tf(ns, "torso_link", "d435_link", rot_rpy(0, math.radians(cam_pitch_deg), 0), CAM_XYZ))
    # optical frame: z forward, x right, y down
    out.append(tf(ns, "d435_link", "camera_optical", np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float), (0, 0, 0)))
    foxglove.log("/tf", FrameTransforms(transforms=out))
    age = time.time() - sonic.last_rx if sonic.last_rx else float("inf")
    txt = sonic.status if age < 1.0 else f"NO SONIC STATE ({'never' if age == float('inf') else f'{age:.0f} s'})"
    foxglove.log("/robot/status", SceneUpdate(entities=[SceneEntity(
        timestamp=stamp(ns), frame_id="world", id="status", frame_locked=True,
        texts=[TextPrimitive(pose=Pose(position=Vector3(x=0, y=0, z=1.7), orientation=Quaternion(x=0, y=0, z=0, w=1)),
                             billboard=True, font_size=18, scale_invariant=True, text=txt,
                             color=Color(r=1, g=1 if age < 1.0 else 0.3, b=1 if age < 1.0 else 0.3, a=1))]
        + ([TextPrimitive(pose=Pose(position=Vector3(x=0, y=0, z=1.95), orientation=Quaternion(x=0, y=0, z=0, w=1)),
                          billboard=True, font_size=22, scale_invariant=True,
                          text=xf.text + ("" if time.time() - xf.t < 1.0 else "  [stale]"),
                          color=Color(r=1, g=0.85, b=0.2, a=1) if time.time() - xf.t < 1.0 else Color(r=0.5, g=0.5, b=0.5, a=1))]
           if xf is not None and xf.text else []))]))


# ---------------------------------------------------------------- camera (TCP client of cam_stream.py)
def recv_exact(s, n):
    b = bytearray()
    while len(b) < n:
        c = s.recv(n - len(b))
        if not c:
            raise ConnectionError("camera stream closed")
        b += c
    return bytes(b)


class Camera(threading.Thread):
    def __init__(self, host, port, cloud_step, max_range):
        super().__init__(daemon=True)
        self.host, self.port, self.step, self.max_range = host, port, cloud_step, max_range

    def run(self):
        fields = [PackedElementField(name=n, offset=o, type=t) for n, o, t in
                  [("x", 0, PackedElementFieldNumericType.Float32), ("y", 4, PackedElementFieldNumericType.Float32),
                   ("z", 8, PackedElementFieldNumericType.Float32), ("red", 12, PackedElementFieldNumericType.Uint8),
                   ("green", 13, PackedElementFieldNumericType.Uint8), ("blue", 14, PackedElementFieldNumericType.Uint8),
                   ("alpha", 15, PackedElementFieldNumericType.Uint8)]]
        dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("a", "u1")])
        while True:
            try:
                s = socket.create_connection((self.host, self.port), timeout=3.0); s.settimeout(5.0)
                print(f"[fox_viz] camera connected {self.host}:{self.port}")
                n, t0 = 0, time.time()
                while True:
                    hl = struct.unpack(">I", recv_exact(s, 4))[0]
                    h = json.loads(recv_exact(s, hl))
                    jpg = recv_exact(s, h["n_rgb"]); png = recv_exact(s, h["n_depth"])
                    ns = time.time_ns()            # cral01 receive time (the Jetson clock is off)
                    fx, fy, cx, cy, W, H = h["fx"], h["fy"], h["cx"], h["cy"], h["w"], h["h"]
                    foxglove.log("/camera/color", CompressedImage(timestamp=stamp(ns), frame_id="camera_optical", data=jpg, format="jpeg"))
                    foxglove.log("/camera/calibration", CameraCalibration(
                        timestamp=stamp(ns), frame_id="camera_optical", width=W, height=H, distortion_model="plumb_bob",
                        D=[0.0] * 5, K=[fx, 0, cx, 0, fy, cy, 0, 0, 1], R=[1, 0, 0, 0, 1, 0, 0, 0, 1], P=[fx, 0, cx, 0, 0, fy, cy, 0, 0, 0, 1, 0]))
                    mm = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
                    zf = mm.astype(np.float32) / 1000.0
                    vis = cv2.applyColorMap(np.clip(zf / 4.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET); vis[mm == 0] = 0
                    foxglove.log("/camera/depth", CompressedImage(timestamp=stamp(ns), frame_id="camera_optical",
                                                                  data=cv2.imencode(".jpg", vis)[1].tobytes(), format="jpeg"))
                    k = self.step
                    bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)[::k, ::k]
                    z = zf[::k, ::k]; v, u = np.mgrid[0:H:k, 0:W:k]
                    ok = (z > 0.15) & (z < self.max_range)
                    pts = np.zeros(int(ok.sum()), dtype)
                    pts["z"] = z[ok]; pts["x"] = (u[ok] - cx) * z[ok] / fx; pts["y"] = (v[ok] - cy) * z[ok] / fy
                    pts["r"], pts["g"], pts["b"], pts["a"] = bgr[..., 2][ok], bgr[..., 1][ok], bgr[..., 0][ok], 255
                    foxglove.log("/camera/points", PointCloud(
                        timestamp=stamp(ns), frame_id="camera_optical",
                        pose=Pose(position=Vector3(x=0, y=0, z=0), orientation=Quaternion(x=0, y=0, z=0, w=1)),
                        point_stride=16, fields=fields, data=pts.tobytes()))
                    n += 1
                    if n % 100 == 0:
                        print(f"[fox_viz] camera {n} frames ({n / (time.time() - t0):.1f} Hz)")
            except (OSError, ConnectionError, ValueError) as e:
                print(f"[fox_viz] camera not available ({e}); retrying in 2 s")
                time.sleep(2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", default=URDF_DEFAULT)
    ap.add_argument("--sonic-host", default="127.0.0.1"); ap.add_argument("--sonic-port", type=int, default=5557)
    ap.add_argument("--cam-host", default="192.168.123.164"); ap.add_argument("--cam-port", type=int, default=5600)
    ap.add_argument("--no-cam", action="store_true")
    ap.add_argument("--cam-pitch-deg", type=float, default=32.0, help="head camera pitch below the torso's forward axis")
    ap.add_argument("--cloud-step", type=int, default=4, help="use every Nth pixel for the point cloud")
    ap.add_argument("--max-range", type=float, default=5.0)
    ap.add_argument("--ws-host", default="127.0.0.1"); ap.add_argument("--ws-port", type=int, default=8765)
    ap.add_argument("--mcap", default="", help="also record everything to this .mcap file")
    ap.add_argument("--xfeas", default="tcp://127.0.0.1:5610", help="bolt_shadow.py local decision feed (SUB)")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after N s (0 = until Ctrl-C)")
    a = ap.parse_args()

    urdf = Urdf(a.urdf)
    writer = None
    if a.mcap:
        os.makedirs(os.path.dirname(os.path.abspath(a.mcap)), exist_ok=True)
        writer = foxglove.open_mcap(a.mcap)
    server = foxglove.start_server(name="xfeas-g1", host=a.ws_host, port=a.ws_port, asset_handler=urdf.asset)
    print(f"[fox_viz] Foxglove: open connection 'Foxglove WebSocket' ws://{a.ws_host}:{a.ws_port}\n"
          f"[fox_viz] 3D panel -> Custom layers -> URDF -> URL: package://g1/{os.path.basename(a.urdf)}   (display frame: world)")
    sonic = SonicState(a.sonic_host, a.sonic_port, urdf, a.cam_pitch_deg); sonic.start()
    if not a.no_cam:
        Camera(a.cam_host, a.cam_port, a.cloud_step, a.max_range).start()
    xf = XfeasFeed(a.xfeas); xf.start()
    t_end = time.time() + a.seconds if a.seconds > 0 else float("inf")
    try:
        while time.time() < t_end:
            publish_tf(urdf, sonic, a.cam_pitch_deg, xf)
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        if writer is not None:
            writer.close()
        print("[fox_viz] stopped")


if __name__ == "__main__":
    main()
