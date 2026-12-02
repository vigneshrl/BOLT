#!/usr/bin/env python3
"""
Real G1 -> BOLT v7 model input (the gen5b request dict that bolt_method._decide5 builds in the simulator). Pure numpy /
cv2; commands nothing.

What is built, and how faithful it is (shown in every decision record under "input_notes"):
  rgb / depth (224 x 224)   the real D435i frame RE-PROJECTED into the training camera: same eye point, the training pitch
                            (27 deg below the torso axis, --train-pitch) and the training pinhole (82.2 deg square). The
                            real camera (70 x 43 deg) covers only the centre band; pixels it does not see are black / no depth.
  cam_mount_M / base / camh camera->world of that virtual camera from SONIC's joint angles + IMU (URDF forward kinematics),
                            robot root at x = y = 0 of a per-decision local frame, floor at z = 0 (feet on the floor).
  feas (16)                 feas_mem.mem_points + feas_from_points (rules v04) on the 4-frame memory below with self_x 0,
                            exactly gen4_methods._feas4 (--no-mem: the current frame only, self_x 0.6).
  prop_base (100 x 13)      [v_b, w_b, g_b, cmd]: w_b gyro and g_b gravity from SONIC's IMU; v_b from stance-foot
                            kinematics (estimate); cmd zeroed (the v7 checkpoint drops it: cfg drop_cmd).
  prop_joints (100 x 43 x 7) [q - q0, dq, tau, in_range, dq/vmax, tau/tmax, 0] in the simulator's joint order with its exact
                            range / scale constants (fitted from the simulator's own requests in samples/). tau = 0 (not in
                            SONIC's state stream). The 14 Dex3 hand joints (the real robot has none) = the simulator's mean.
  position                  x / y = the commanded forward speed (dry / live) integrated along the IMU heading; no odometry
                            estimator. Shadow: fixed (memory frames then picked by time). Floor = the lowest visual-mesh point of the body (== the simulator's support
                            floor; checked against its own records: pelvis height / body top within 3 cm, crawl included).
  h(t) history (60 x 10 Hz) hist_t / valid / cmd / env / ach / q / dq exactly as virtual.VRob._record + pack_records:
                            cmd = the planner command actually in force (dry / live) or inferred from posture (shadow),
                            env = the stock intent (0.3, 9.9, 9.9, 0), ach = [vx_b, vy_b, wz, z_base, top, roll, pitch,
                            yaw_rel, tilt, s, e, foot_dz] with the lane = the start pose, q / dq absolute (hands = sim mean).
  4-frame memory            rgb_hist / depth_hist (128 px) / t_hist / cam_hist / K128 picked by the collector's distance rule
                            (gen4_methods._pick_hist, v_nom 0.3) from a 4 s ring of decision frames (--no-hist / --no-mem
                            switch either off).
"""
import glob
import json
import math
import os
import sys
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, ROOT)
import bolt  # noqa: E402,F401  (puts every BOLT code folder on sys.path)
from g1_fk import CAM_XYZ, JOINTS, SOLE_BELOW_ANKLE, Urdf, rot_quat_wxyz, rot_rpy   # noqa: E402

TRAIN_PITCH_DEG = 27.0
IMG = 224
F_TRAIN = IMG * 12.0 / 20.955           # 82.2 deg square pinhole (clearmap / cmap convention)
PROP_N, PROP_HZ = 100, 50.0
OPT_FROM_LINK = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)   # optical (x right, y down, z fwd) in d435_link axes
USD_FROM_OPT = np.diag([1.0, -1.0, -1.0])                               # USD camera: x right, y up, z back
HIST_N, HIST_DT = 60, 0.1                       # virtual.HIST_N / HIST_DT (10 Hz, 6 s)
ACH_KEYS = ("vx_b", "vy_b", "wz", "z_base", "top", "roll", "pitch", "yaw_rel", "tilt", "s", "e", "foot_dz")
ENV_STOCK = (0.3, 9.9, 9.9, 0.0)                # env intent held at the stock value in both sim arms
T_HIST_V2, V_EST, T_FALLBACK = (-1.5, -1.0, -0.5), 0.85, (-2.0, -1.33, -0.67)   # gen4_methods (distance rule)
V_NOM, RING_S = 0.3, 4.0                        # g1s stock speed; ring age
SPEC_MODES = ["idle", "slowWalk", "walk", "run", "squat", "kneelTwoLeg", "kneelOneLeg", "lyingFacedown", "handCrawling",
              "idleBoxing", "walkBoxing", "leftJab", "rightJab", "randomPunches", "elbowCrawling", "leftHook", "rightHook",
              "happy", "stealth", "injured", "careful", "objectCarrying", "crouch", "happyDance", "zombie", "point",
              "scared"]   # g1s.json order (== the planner mode ids)
PLANNER_TO_SPEC = {"idle": "idle", "slow_walk": "slowWalk", "walk": "walk", "hand_crawl": "handCrawling",
                   "elbow_crawl": "elbowCrawling", "kneel_two_legs": "kneelTwoLeg",
                   "crouch_walk": "crouch"}


class JointCodec:
    """the simulator's proprio joint token, constants fitted from its own requests (exact linear relations)"""

    def __init__(self, samples_dir=os.path.join(HERE, "samples")):
        import sonic_ref as SR
        fs = sorted(glob.glob(os.path.join(samples_dir, "*.npz")))
        assert fs, f"no simulator samples in {samples_dir}"
        P, HQ, HD = [], [], []
        for f in fs:
            z = np.load(f)
            P.append(np.asarray(z["prop_joints"], np.float64).reshape(-1, 43, 7))
            self.names = json.loads(str(z["joint_names"]))
            if "hist_q" in z.files:
                v = np.asarray(z["hist_valid"]).astype(bool)
                HQ.append(np.asarray(z["hist_q"], np.float64)[v]); HD.append(np.asarray(z["hist_dq"], np.float64)[v])
        P = np.concatenate(P)
        n = len(self.names)
        self.a, self.b = np.zeros(n), np.zeros(n)            # in_range = a (q - q0) + b
        self.rv, self.rt = np.zeros(n), np.zeros(n)          # dq / vmax = rv dq ; tau / tmax = rt tau
        for j in range(n):
            c0, c1, c2, c3, c4, c5 = (P[:, j, k] for k in range(6))
            if np.ptp(c0) > 1e-4:
                self.a[j], self.b[j] = np.polyfit(c0, c3, 1)
            else:
                self.b[j] = float(c3.mean())
            m = np.abs(c1) > 1e-3; self.rv[j] = np.median(c4[m] / c1[m]) if m.any() else 0.0
            m = np.abs(c2) > 1e-3; self.rt[j] = np.median(c5[m] / c2[m]) if m.any() else 0.0
        self.hand = np.array(["hand" in nm for nm in self.names])
        self.hand_rows = P[:, self.hand].mean(0).astype(np.float32)          # (14, 7) simulator mean
        HQ = np.concatenate(HQ) if HQ else np.zeros((1, n)); HD = np.concatenate(HD) if HD else np.zeros((1, n))
        self.hand_q, self.hand_dq = HQ[:, self.hand].mean(0), HD[:, self.hand].mean(0)   # h(t) q / dq of the Dex3 hands
        # SONIC body_q (MuJoCo order, absolute) -> simulator order; q0 = SONIC default angles (hands 0)
        mj = [nm + "_joint" for nm in SR.MJ_JOINT_NAMES]
        assert [j + "_joint" for j in JOINTS] == mj, "SONIC joint order changed"
        self.mj_to_sim = np.array([self.names.index(nm) for nm in mj])
        self.q0_mj = np.asarray(SR.DEFAULT_ANGLES, np.float64)

    def encode(self, q_mj, dq_mj, tau_mj=None):
        n = len(self.names)
        J = np.zeros((n, 7), np.float32)
        qr = np.asarray(q_mj, np.float64) - self.q0_mj
        dq = np.asarray(dq_mj, np.float64)
        tau = np.zeros(29) if tau_mj is None else np.asarray(tau_mj, np.float64)
        i = self.mj_to_sim
        J[i, 0] = qr; J[i, 1] = dq; J[i, 2] = tau
        J[i, 3] = self.a[i] * qr + self.b[i]; J[i, 4] = self.rv[i] * dq; J[i, 5] = self.rt[i] * tau
        J[self.hand] = self.hand_rows
        return J

    def sim_q(self, q_mj, dq_mj):
        """absolute q / dq in the simulator's 43-joint order (h(t) hist_q / hist_dq); hands = simulator mean"""
        n = len(self.names)
        q, dq = np.zeros(n, np.float32), np.zeros(n, np.float32)
        q[self.mj_to_sim] = q_mj; dq[self.mj_to_sim] = dq_mj
        q[self.hand] = self.hand_q; dq[self.hand] = self.hand_dq
        return q, dq


class Reprojector:
    """real colour-aligned frame -> the training camera (same eye, training pitch, 224 px 82.2 deg pinhole)"""

    def __init__(self, K_real, size_real, real_pitch_deg, train_pitch_deg=TRAIN_PITCH_DEG):
        import cv2
        self.cv2 = cv2
        fx, fy, cx, cy = K_real
        W, H = size_real
        # both cameras hang off d435_link frames that differ only by the pitch about the link's y axis
        R_lr = rot_rpy(0, math.radians(real_pitch_deg), 0) @ OPT_FROM_LINK       # real optical -> torso
        R_lv = rot_rpy(0, math.radians(train_pitch_deg), 0) @ OPT_FROM_LINK      # virtual optical -> torso
        R = R_lr.T @ R_lv                                                         # virtual optical -> real optical
        u = (np.arange(IMG) + 0.5 - IMG / 2) / F_TRAIN
        dv = np.stack(np.meshgrid(u, u), -1)                                      # (224, 224, 2): x/z, y/z
        dv = np.concatenate([dv, np.ones((IMG, IMG, 1))], -1)
        dr = dv @ R.T
        zr = dr[..., 2]
        ok = zr > 1e-6
        self.map_x = np.where(ok, fx * dr[..., 0] / np.where(ok, zr, 1) + cx - 0.5, -1).astype(np.float32)
        self.map_y = np.where(ok, fy * dr[..., 1] / np.where(ok, zr, 1) + cy - 0.5, -1).astype(np.float32)
        inside = ok & (self.map_x >= 0) & (self.map_x <= W - 1) & (self.map_y >= 0) & (self.map_y <= H - 1)
        self.inside = inside
        self.zscale = np.where(ok, 1.0 / np.where(ok, zr, 1), 0).astype(np.float32)    # z_virtual = z_real / dr_z
        self.coverage = float(inside.mean())

    def __call__(self, rgb, depth_m):
        cv2 = self.cv2
        r = cv2.remap(rgb, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        d = cv2.remap(np.nan_to_num(depth_m.astype(np.float32), nan=0.0), self.map_x, self.map_y, cv2.INTER_NEAREST,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        d = d * self.zscale
        r[~self.inside] = 0
        d[(~self.inside) | (d <= 0.05)] = np.nan
        return r.astype(np.uint8), d.astype(np.float32)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class RealObs:
    """keeps the 2 s / 50 Hz proprio window, the 6 s / 10 Hz h(t) history, odometry and a 4 s ring of decision frames
    from SONIC's state stream + the camera, and builds a decision request on demand"""

    def __init__(self, real_pitch_deg, train_pitch_deg=TRAIN_PITCH_DEG, urdf=None, use_hist=True, use_mem=True):
        self.urdf = urdf or Urdf(os.path.join(bolt.paths.BASELINES, "php_parkour/thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof.urdf"))
        self.jc = JointCodec()
        self.real_pitch, self.train_pitch = float(real_pitch_deg), float(train_pitch_deg)
        self.use_hist, self.use_mem = bool(use_hist), bool(use_mem)
        self.base, self.joints = deque(maxlen=PROP_N), deque(maxlen=PROP_N)
        self.t_last = None; self.last = None
        self._foot = None; self.v_w = np.zeros(3)
        self.reproj = None
        VP = self.urdf.visual_points()
        self._vp = [(ln, P) for ln, P in VP.items()]
        # odometry + h(t)
        self.pos = np.zeros(2); self._t_odo = None; self.lane = None
        self.hist = deque(maxlen=HIST_N); self._t_hnext = 0.0
        self.cmd = None                     # (spec mode name, lin_vel_x) set by the runner; None = infer from posture
        self.ring = []                      # (t, rgb224, depth224, M, base)

    # ------------------------------------------------------------------ body geometry
    def extent(self, W):
        """(floor z, top z) of the body in the pelvis-origin world frame: min / max of the visual-mesh points"""
        lo, hi = 1e9, -1e9
        for ln, P in self._vp:
            if ln in W:
                z = P @ W[ln][0][2] + W[ln][1][2]
                lo = min(lo, float(z.min())); hi = max(hi, float(z.max()))
        return lo, hi

    def set_cmd(self, planner_mode, lin_vel_x, face=0.0):
        """the command in force (dry / live): planner mode name (sonic_cmd) + forward speed + facing offset (deg; sidestep
        = body turned +-90 deg while travelling along the lane, so the travel direction is heading - face)"""
        self.cmd = (PLANNER_TO_SPEC.get(planner_mode, "idle"), float(lin_vel_x or 0.0))
        self.face = math.radians(float(face or 0.0))

    def _cmd8(self, top):
        if self.cmd is not None:
            mode, vx = self.cmd
        else:                               # shadow: the gamepad's mode is not visible -> from posture and motion
            low = top < 0.95
            mode = "handCrawling" if low else "slowWalk"
            vx = (0.4 if low else V_NOM) if self.vx() > 0.05 else 0.0
        # HIST_ROLES lin_vel_x, lin_vel_y, yaw_rate, pelvis_height, torso_pitch, torso_roll, mode, speed (g1s constants
        # as in every simulator record: pelvis_height -1, torso n/a, speed -1)
        return np.array([vx, 0.0, 0.0, -1.0, np.nan, np.nan, float(SPEC_MODES.index(mode)), -1.0], np.float32)

    # ------------------------------------------------------------------ proprio (call for every SONIC state message)
    def push_state(self, t, m):
        q = np.asarray(m["body_q"], float); dq = np.asarray(m["body_dq"], float)
        R = rot_quat_wxyz(m["base_quat"])
        W = self.urdf.world(self.urdf.local({JOINTS[i] + "_joint": q[i] for i in range(29)}), R)
        feet = {l: W[l][1] for l in ("left_ankle_roll_link", "right_ankle_roll_link")}
        st = min(feet, key=lambda l: feet[l][2])                       # stance = the lower foot
        if self._foot is not None and self._foot[0] == st and 0 < t - self._foot[2] < 0.1:
            v = -(feet[st] - self._foot[1]) / (t - self._foot[2])     # stance foot fixed in the world -> base velocity
            v[2] = 0.0
            self.v_w = 0.85 * self.v_w + 0.15 * np.clip(v, -2, 2)
        self._foot = (st, feet[st].copy(), t)
        yaw = math.atan2(R[1, 0], R[0, 0])
        if self._t_odo is not None and 0 < t - self._t_odo < 0.2 and self.cmd is not None:
            # position = the COMMANDED forward speed along the IMU heading (no odometry estimator). Shadow mode (no
            # command known): the position stays put and the memory frames are picked by time.
            tr = yaw - getattr(self, "face", 0.0)                       # travel direction (sidestep: heading - face)
            self.pos += self.cmd[1] * (t - self._t_odo) * np.array([math.cos(tr), math.sin(tr)])
        self._t_odo = t
        if self.lane is None:
            self.lane = (self.pos.copy(), yaw)
        self.last = dict(t=t, q=q, dq=dq, R=R, W=W, m=m, yaw=yaw)
        w_b = np.asarray(m.get("base_ang_vel") or [0, 0, 0], float); g_b = R.T @ np.array([0, 0, -1.0])
        if t >= self._t_hnext:                                          # h(t) record, 10 Hz (virtual.VRob._record)
            self._t_hnext = t + HIST_DT - 1e-3
            fl, top = self.extent(W)
            v_b = R.T @ self.v_w
            P0, y0 = self.lane
            d = self.pos - P0
            ach = np.array([v_b[0], v_b[1], w_b[2], -fl, top - fl, math.atan2(R[2, 1], R[2, 2]), math.asin(float(np.clip(-R[2, 0], -1, 1))),
                            wrap(yaw - y0), math.acos(float(np.clip(-g_b[2], -1, 1))), d @ [math.cos(y0), math.sin(y0)],
                            d @ [-math.sin(y0), math.cos(y0)], abs(feet["left_ankle_roll_link"][2] - feet["right_ankle_roll_link"][2])],
                           np.float32)
            qs, dqs = self.jc.sim_q(q, dq)
            self.hist.append((t, self._cmd8(top - fl), np.array(ENV_STOCK, np.float32), ach, qs, dqs))
        if self.t_last is not None and t - self.t_last < 0.9 / PROP_HZ:
            return
        self.t_last = t
        v_b = R.T @ self.v_w
        self.base.append(np.concatenate([v_b, w_b, g_b, np.zeros(4)]).astype(np.float32))
        self.joints.append(self.jc.encode(q, dq))

    def ready(self):
        return len(self.base) >= 10 and self.last is not None

    def vx(self):
        return float((self.last["R"].T @ self.v_w)[0]) if self.last else 0.0

    def hist_arrays(self, t_ref):
        """== virtual.pack_records(geo=None): (60, .) arrays oldest first, zero-padded with valid 0"""
        R = list(self.hist)[-HIST_N:]
        n, off = HIST_N, HIST_N - len(R)
        t = np.zeros(n, np.float32); valid = np.zeros(n, np.uint8)
        cm = np.full((n, 8), np.nan, np.float32); ev = np.zeros((n, 4), np.float32); ach = np.zeros((n, 12), np.float32)
        J = len(self.jc.names); q = np.zeros((n, J), np.float32); dq = np.zeros((n, J), np.float32)
        for i, (tt, c, e, a, qq, dd) in enumerate(R):
            j = off + i
            t[j] = tt - t_ref; valid[j] = 1; cm[j] = c; ev[j] = e; ach[j] = a; q[j] = qq; dq[j] = dd
        return dict(hist_t=t, hist_valid=valid, hist_cmd=cm, hist_env=ev, hist_ach=ach, hist_q=q, hist_dq=dq,
                    ach_keys=json.dumps(list(ACH_KEYS)))

    # ------------------------------------------------------------------ camera geometry from the latest state
    def virtual_cam(self):
        """camera->world (USD row-vector 4x4) of the training-pitch camera in the odometry frame (floor z = 0), root base
        (x, y, yaw), camera height above the support floor"""
        L = self.last
        W = L["W"]
        fl, _ = self.extent(W)                                           # support floor (lowest body point)
        Rt, pt = W["torso_link"]
        R_link = Rt @ rot_rpy(0, math.radians(self.train_pitch), 0)
        eye = pt + Rt @ np.array(CAM_XYZ)
        R_usd = R_link @ OPT_FROM_LINK @ USD_FROM_OPT                    # columns: USD cam axes in the world
        M = np.eye(4); M[:3, :3] = R_usd.T
        M[3, :3] = [eye[0] + self.pos[0], eye[1] + self.pos[1], eye[2] - fl]
        camh = float(eye[2] - fl)
        return M, np.array([self.pos[0], self.pos[1], L["yaw"]]), camh

    # ------------------------------------------------------------------ the collector's 4-frame memory
    def _pick_hist(self, t, x, y):
        """gen4_methods._pick_hist: ring frames for the 3 history slots (distance rule, time fallback), oldest first"""
        ring = self.ring
        if not ring:
            return []
        dist = [math.hypot(x - f[4][0], y - f[4][1]) for f in ring]
        sel = []
        moved = max(dist + [0.0])
        for th, tf in zip(T_HIST_V2, T_FALLBACK):
            d_tgt = V_EST * V_NOM * abs(th)
            best = None
            if moved >= d_tgt - 0.05:
                c = [(abs(d - d_tgt), i) for i, d in enumerate(dist) if all(ring[i] is not s_ for s_ in sel)]
                if c:
                    e, i = min(c)
                    if e <= 0.08:
                        best = ring[i]
            if best is None:
                c = [(abs(f[0] - (t + tf)), i) for i, f in enumerate(ring) if all(f is not s_ for s_ in sel)]
                if c:
                    e, i = min(c)
                    if e <= 0.3:
                        best = ring[i]
            if best is not None:
                sel.append(best)
        sel.sort(key=lambda f: f[0])
        return sel

    # ------------------------------------------------------------------ one decision request
    def request(self, rgb_real, depth_real_m, K_real, probe, t_now=None):
        import clearmap as CLM
        import cv2
        import feas_mem as FM
        t_now = time.time() if t_now is None else float(t_now)
        if self.reproj is None:
            self.reproj = Reprojector(K_real, (rgb_real.shape[1], rgb_real.shape[0]), self.real_pitch, self.train_pitch)
        rgb, dep = self.reproj(rgb_real, depth_real_m)
        M, base, camh = self.virtual_cam()
        pb = np.stack(self.base); pj = np.stack(self.joints)
        if len(pb) < PROP_N:                                               # pad oldest (== build_context's own padding)
            pad = PROP_N - len(pb)
            pb = np.concatenate([np.repeat(pb[:1], pad, 0), pb]); pj = np.concatenate([np.repeat(pj[:1], pad, 0), pj])
        d128 = lambda d: CLM.min_pool_depth(np.clip(np.nan_to_num(d, nan=20.0), 0, 20.0), 128).astype(np.float32)
        obs = dict(rgb=rgb, depth=dep, prop_base=pb, prop_joints=pj, fmt="gen_v3", joint_names=json.dumps(self.jc.names),
                   cam_mount_M=M, cam_mount_base=base, cam_mount_camh=np.float64(camh))
        if self.use_hist:
            obs.update(self.hist_arrays(t_now))
        sel = []
        if self.use_mem:
            self.ring = [f for f in self.ring if t_now - f[0] <= RING_S]
            sel = self._pick_hist(t_now, base[0], base[1])
            cur = (t_now, rgb, dep, M, tuple(base))
            self.ring.append(cur)
            sel = sel + [cur]
            dh = [d128(f[2]) for f in sel]
            Pm = FM.mem_points([(dh[k], sel[k][3], sel[k][4]) for k in range(len(sel))], tuple(base), 0.0, self_x=0.0)
            if len(sel) > 1:
                obs.update(rgb_hist=np.stack([cv2.resize(f[1], (128, 128), interpolation=cv2.INTER_AREA) for f in sel]).astype(np.uint8),
                           depth_hist=np.stack(dh).astype(np.float16), t_hist=np.array([f[0] - t_now for f in sel], np.float32),
                           cam_hist=np.stack([f[3] for f in sel]).astype(np.float64), K128=CLM.intrinsics(128))
        else:
            Pm = FM.mem_points([(d128(dep), M, tuple(base))], tuple(base), 0.0, self_x=FM.SELF_X)
        fv, fd, _ = FM.feas_from_points(Pm, probe["fp"], probe["caps"], rules="v04")
        obs["feas"] = np.asarray(fv, np.float32)
        nh = int(sum(1 for _ in self.hist)) if self.use_hist else 0
        notes = dict(coverage=round(self.reproj.coverage, 3), real_pitch=self.real_pitch, train_pitch=self.train_pitch,
                     camh=round(camh, 3), vx_est=round(self.vx(), 3), tau="zero",
                     odo=[round(float(base[0]), 2), round(float(base[1]), 2), round(math.degrees(float(base[2])), 1)],
                     memory=(f"{len(sel)} frames " + str([round(f[0] - t_now, 2) for f in sel])) if self.use_mem else "off (current frame only)",
                     history=f"{min(nh, HIST_N)}/60 records" if self.use_hist else "off",
                     cmd=("inferred from posture" if self.cmd is None else f"{self.cmd[0]} {self.cmd[1]:.1f}"))
        return obs, dict(fd={k: (round(float(v), 3) if isinstance(v, (int, float, np.floating)) and np.isfinite(v) else None)
                             for k, v in fd.items()}, notes=notes, rgb=rgb, depth=dep)
