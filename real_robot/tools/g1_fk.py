#!/usr/bin/env python3
"""G1 forward kinematics shared by fox_viz.py and the BOLT real-robot runner: URDF parse, joint order of SONIC's state
stream (MuJoCo order == hardware order), head-camera mount, rotation helpers. Pure numpy; no I/O to the robot."""
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))  # the BOLT repo
URDF_DEFAULT = os.path.join(os.environ.get("BOLT_BASELINES") or os.path.join(REPO, "third_party"),
                            "php_parkour/thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof.urdf")  # the G1 URDF of the PHP release (third_party/setup.sh)
# SONIC body_q order (MuJoCo order == G1 hardware order), zmq_output_handler.hpp
JOINTS = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
          "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
          "waist_yaw", "waist_roll", "waist_pitch",
          "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
          "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
          "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
          "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw"]
# head D435i mount on torso_link (Unitree URDF d435_joint); the pitch is set from the measured value (--cam-pitch-deg)
CAM_XYZ = (0.0576235, 0.01753, 0.42987)
SOLE_BELOW_ANKLE = 0.035     # ankle_roll_link origin -> sole, approx.


# ---------------------------------------------------------------- small rigid-body helpers (4x4 matrices)
def rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rot_axis(axis, q):
    a = np.asarray(axis, float); a = a / (np.linalg.norm(a) or 1.0)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * K @ K


def rot_quat_wxyz(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0; w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_xyzw(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2; w = 0.25 * s
        x, y, z = (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
        else:
            s = math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return x, y, z, w


# ---------------------------------------------------------------- URDF
class Urdf:
    def __init__(self, path):
        self.path, self.dir = path, os.path.dirname(os.path.abspath(path))
        root = ET.parse(path).getroot()
        self.joints = []
        for j in root.findall("joint"):
            o = j.find("origin"); ax = j.find("axis")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            self.joints.append(dict(name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"),
                                    child=j.find("child").get("link"), xyz=np.array(xyz), R0=rot_rpy(*rpy),
                                    axis=[float(v) for v in ax.get("xyz").split()] if ax is not None else [0, 0, 1]))
        children = {j["child"] for j in self.joints}
        self.root = next(j["parent"] for j in self.joints if j["parent"] not in children)
        names = {j["name"] for j in self.joints}
        missing = [n for n in JOINTS if n + "_joint" not in names]
        assert not missing, f"URDF lacks joints {missing}"

    def local(self, q_by_name):
        """per joint: (parent, child, R, p) of the child frame in the parent frame"""
        out = []
        for j in self.joints:
            R = j["R0"]
            if j["type"] in ("revolute", "continuous"):
                R = R @ rot_axis(j["axis"], q_by_name.get(j["name"], 0.0))
            out.append((j["parent"], j["child"], R, j["xyz"]))
        return out

    def world(self, local, R_base):
        """link -> (R, p) relative to a frame at the pelvis origin with the base orientation applied"""
        W = {self.root: (R_base, np.zeros(3))}
        pending = list(local)
        while pending:
            rest = []
            for par, ch, R, p in pending:
                if par in W:
                    Rp, pp = W[par]; W[ch] = (Rp @ R, pp + Rp @ p)
                else:
                    rest.append((par, ch, R, p))
            if len(rest) == len(pending):
                break
            pending = rest
        return W

    def visual_points(self, n_max=400, seed=0):
        """link -> (N, 3) sub-sample (<= n_max) of its visual mesh vertices in the LINK frame (binary STL), as the
        simulator's link_extents (gensim3._links_init: <= 400 visual points per body)"""
        import struct
        root = ET.parse(self.path).getroot()
        rng = np.random.default_rng(seed)
        out = {}
        for ln in root.findall("link"):
            pts = []
            for v in ln.findall("visual"):
                g = v.find("geometry"); m = g.find("mesh") if g is not None else None
                if m is None:
                    continue
                f = os.path.realpath(os.path.join(self.dir, m.get("filename")))
                if not f.startswith(self.dir + os.sep) or not os.path.isfile(f):
                    continue
                b = open(f, "rb").read()
                nt = struct.unpack("<I", b[80:84])[0]
                if len(b) < 84 + 50 * nt:
                    continue
                tri = np.frombuffer(b[84:84 + 50 * nt], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
                V = np.unique(tri["v"].reshape(-1, 3).astype(np.float64), axis=0)
                o = v.find("origin")
                xyz = np.array([float(x) for x in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
                rpy = [float(x) for x in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
                pts.append(V @ rot_rpy(*rpy).T + xyz)
            if pts:
                P = np.concatenate(pts, 0)
                if len(P) > n_max:
                    P = P[rng.choice(len(P), n_max, replace=False)]
                out[ln.get("name")] = P
        return out

    def asset(self, uri):
        """package://g1/<rel> -> file bytes from the URDF folder (meshes); refuses paths outside it"""
        if not uri.startswith("package://"):
            return None
        rel = uri[len("package://"):].split("/", 1)
        rel = rel[1] if len(rel) == 2 else rel[0]
        path = os.path.realpath(os.path.join(self.dir, rel))
        if not path.startswith(self.dir + os.sep) or not os.path.isfile(path):
            print(f"[fox_viz] asset not found: {uri}")
            return None
        with open(path, "rb") as f:
            return f.read()
