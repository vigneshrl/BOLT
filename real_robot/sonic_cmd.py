#!/usr/bin/env python3
"""
Real G1: send the feasibility layer's commands to GEAR-SONIC (gear_sonic_deploy, `--input-type zmq_manager`).

Wire format = gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/tests/test_zmq_manager.py (topic + 1280-byte JSON header + packed
little-endian data). Topics: "command" (start / stop / planner on) and "planner" (mode, movement, facing, speed, height).

Command mapping = the simulator's (scripts/sonic/g1_sonic.py + sonic_ref.set_command, used for all training data):
  layer command dict {mode, lin_vel_x, lin_vel_y, face (deg), pelvis_height/body_height, speed}
  -> planner mode id (sonic_ref.MODES), movement = path direction (+x of SONIC's planner frame = the lane, straight-lane tests),
     facing = path direction rotated by `face` (side-walk: body turned +-90 deg, still travelling along the lane),
     speed = |v| clamped to the mode's keyboard range, height = only for squat / kneel / crawl modes (0.2 - 0.8 m).

SAFETY (all on by default):
  * mode whitelist (ALLOWED): only the modes the layer can pick; anything else -> REJECTED (sends idle).
  * speed caps (MAX_SPEED, per mode) below the training range maxima; |v| > cap is clamped, never raised.
  * heartbeat: the last command is re-sent at 20 Hz; if the caller stops calling send() for > WATCHDOG_S the publisher sends
    IDLE (zero speed). stop() / Ctrl-C -> IDLE then the "stop" command.
  * dry: --dry prints the packed messages and binds nothing (use it first).

    python3 sonic_cmd.py --dry --demo           # print what would be sent
    python3 sonic_cmd.py --host 127.0.0.1 --port 5556 --demo   # robot on the gantry, deploy started with --input-type zmq_manager
"""
import argparse
import json
import math
import struct
import threading
import time

HEADER_SIZE = 1280          # == ZMQPackedMessageSubscriber::HEADER_SIZE (test_zmq_manager.py)

# planner LocomotionMode ids (localmotion_kplanner.hpp:78; == scripts/sonic/sonic_ref.MODES, used in training)
MODES = {"idle": 0, "slow_walk": 1, "walk": 2, "run": 3, "squat": 4, "kneel_two_legs": 5, "kneel_one_leg": 6,
         "lying_face_down": 7, "hand_crawl": 8, "elbow_crawl": 14, "stealth": 18, "injured": 19, "careful": 20,
         "crouch_walk": 22}
# layer / role-command names -> planner names (scripts/sonic/g1_sonic.ALIASES)
ALIASES = {"slowwalk": "slow_walk", "handcrawling": "hand_crawl", "handcrawl": "hand_crawl", "elbowcrawling": "elbow_crawl",
           "elbowcrawl": "elbow_crawl", "crouchwalk": "crouch_walk", "crouch": "crouch_walk", "idle": "idle",
           "walk": "walk", "stealth": "stealth", "careful": "careful", "squat": "squat"}
STATIC = {0, 4, 5, 6, 7}
STANDING = {0, 1, 2, 3, 18, 19, 20, 22}
# the layer's menu for g1s (model_server classes): stock/slow slowWalk, fast walk, low1/slowP handCrawling, low2 crouch,
# ground elbowCrawling, careful, stealth, latL/latR walk + face. Nothing else may reach the robot.
ALLOWED = {"idle", "slow_walk", "walk", "hand_crawl", "elbow_crawl", "crouch_walk", "careful", "stealth",
           "kneel_two_legs"}     # kneel_two_legs: ONLY the 2 s staging step into / out of a crawl (== gamepad_manager.hpp)
ALIASES["kneeltwolegs"] = "kneel_two_legs"
# keyboard speed ranges of the release (g1_sonic.py docstring) and our real-robot caps (first tests: well below training max)
SPEED_RANGE = {"slow_walk": (0.2, 0.8), "walk": (0.8, 2.5), "hand_crawl": (0.4, 1.0), "elbow_crawl": (0.7, 1.0)}
MAX_SPEED = {"slow_walk": 0.4, "walk": 1.0, "hand_crawl": 0.6, "elbow_crawl": 0.8, "crouch_walk": 0.4, "careful": 0.3,
             "stealth": 0.4}
HEIGHT_RANGE = (0.2, 0.8)
WATCHDOG_S = 1.0


def mode_name(m):
    if isinstance(m, int):
        inv = {v: k for k, v in MODES.items()}
        return inv.get(m, f"id{m}")
    k = str(m)
    return ALIASES.get(k.lower().replace("_", ""), k.lower())


def to_planner(cmd):
    """layer command dict -> (mode_id, movement[3], facing[3], speed, height, note).  Raises ValueError on a forbidden mode."""
    cmd = dict(cmd or {})
    name = mode_name(cmd.get("mode", "slow_walk"))
    if name not in ALLOWED:
        raise ValueError(f"mode {cmd.get('mode')!r} -> {name!r} is not in the allowed set {sorted(ALLOWED)}")
    mid = MODES[name]
    vx = float(cmd.get("lin_vel_x", 0.0) or 0.0); vy = float(cmd.get("lin_vel_y", 0.0) or 0.0)
    face = math.radians(float(cmd.get("face", 0.0) or 0.0))
    v = math.hypot(vx, vy); note = []
    facing = (math.cos(face), math.sin(face), 0.0)
    if v > 1e-6 and mid not in STATIC:
        # travel along the lane (+x); a lateral command moves sideways in the lane frame
        movement = (vx / v, vy / v, 0.0)
        spd = float(cmd["speed"]) if cmd.get("speed") is not None else v
        lo, hi = SPEED_RANGE.get(name, (0.0, 10.0))
        if spd < lo:
            note.append(f"speed {spd:.2f}->{lo:.2f} (mode min)"); spd = lo
        cap = MAX_SPEED.get(name, hi)
        if spd > cap:
            note.append(f"speed {spd:.2f}->{cap:.2f} (real-robot cap)"); spd = cap
    else:
        movement = (0.0, 0.0, 0.0); spd = -1.0 if mid in STATIC else 0.0
    h = cmd.get("pelvis_height", cmd.get("body_height", cmd.get("height", -1.0)))
    if h is None or mid in STANDING or float(h) < 0:            # -1 = the mode's default height (as in training)
        h = -1.0
    else:
        h = min(max(float(h), HEIGHT_RANGE[0]), HEIGHT_RANGE[1])
    return mid, movement, facing, float(spd), float(h), "; ".join(note)


def _pack(topic, fields, data):
    header = {"v": 1, "endian": "le", "count": 1, "fields": fields}
    hj = json.dumps(header).encode("utf-8")
    assert len(hj) < HEADER_SIZE
    return topic + hj + b"\x00" * (HEADER_SIZE - len(hj)) + data


def pack_command(start, stop, planner, delta_heading=None):
    f = [{"name": "start", "dtype": "u8", "shape": [1]}, {"name": "stop", "dtype": "u8", "shape": [1]},
         {"name": "planner", "dtype": "u8", "shape": [1]}]
    d = struct.pack("BBB", int(bool(start)), int(bool(stop)), int(bool(planner)))
    if delta_heading is not None:
        f.append({"name": "delta_heading", "dtype": "f32", "shape": [1]}); d += struct.pack("<f", float(delta_heading))
    return _pack(b"command", f, d)


def pack_planner(mode, movement, facing, speed=-1.0, height=-1.0):
    f = [{"name": "mode", "dtype": "i32", "shape": [1]}, {"name": "movement", "dtype": "f32", "shape": [3]},
         {"name": "facing", "dtype": "f32", "shape": [3]}, {"name": "speed", "dtype": "f32", "shape": [1]},
         {"name": "height", "dtype": "f32", "shape": [1]}]
    d = struct.pack("<i", int(mode)) + struct.pack("<fff", *movement) + struct.pack("<fff", *facing)
    d += struct.pack("<f", float(speed)) + struct.pack("<f", float(height))
    return _pack(b"planner", f, d)


class SonicCommander:
    """Publishes planner commands with a 20 Hz heartbeat and a send() watchdog. Use as a context manager."""

    def __init__(self, host="127.0.0.1", port=5556, dry=False, log=print):
        self.dry, self.log = dry, log
        self._lock = threading.Lock(); self._msg = None; self._t_send = 0.0; self._run = False
        self.last = None
        if not dry:
            import zmq
            self.ctx = zmq.Context(); self.sock = self.ctx.socket(zmq.PUB); self.sock.bind(f"tcp://{host}:{port}")
            time.sleep(0.5)                                   # let the deploy's subscriber connect
            log(f"[sonic_cmd] bound tcp://{host}:{port}")

    def _pub(self, raw):
        if self.dry:
            return
        self.sock.send(raw)

    def start(self):
        self._pub(pack_command(True, False, True)); self.log("[sonic_cmd] command start=1 planner=1")
        self.send({"mode": "idle"})
        self._run = True; threading.Thread(target=self._beat, daemon=True).start()

    def send(self, cmd):
        """layer command dict -> planner message (validated, clamped). Returns the planner tuple that was sent."""
        try:
            p = to_planner(cmd)
        except ValueError as e:
            self.log(f"[sonic_cmd] REJECTED {e} -> idle"); p = to_planner({"mode": "idle"})
        raw = pack_planner(*p[:5])
        with self._lock:
            self._msg, self._t_send = raw, time.time()
        self._pub(raw)
        if p != self.last:
            self.log(f"[sonic_cmd] {mode_name(p[0]):12s} move {tuple(round(x, 2) for x in p[1])} face {tuple(round(x, 2) for x in p[2])} "
                     f"speed {p[3]:.2f} height {p[4]:.2f} {p[5]}")
        self.last = p
        return p

    def _beat(self):
        idle = pack_planner(*to_planner({"mode": "idle"})[:5])
        while self._run:
            with self._lock:
                stale = time.time() - self._t_send > WATCHDOG_S
                raw = idle if stale else self._msg
            if stale and self._msg is not idle:
                self.log(f"[sonic_cmd] WATCHDOG: no command for > {WATCHDOG_S}s -> idle")
                with self._lock:
                    self._msg = idle
            self._pub(raw)
            time.sleep(0.05)

    def stop(self):
        self._run = False
        try:
            self._pub(pack_planner(*to_planner({"mode": "idle"})[:5])); time.sleep(0.1)
            self._pub(pack_command(False, True, True))
        finally:
            self.log("[sonic_cmd] idle + stop sent")

    def __enter__(self):
        self.start(); return self

    def __exit__(self, *a):
        self.stop()


def _selftest():
    """byte-for-byte check against the release's own test publisher (no zmq needed)"""
    import importlib.util, os
    ref = (os.environ.get("BOLT_BASELINES") or "third_party") + "/GR00T-WholeBodyControl/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/tests/test_zmq_manager.py"
    if not os.path.exists(ref):
        print("[selftest] reference test_zmq_manager.py not found; skipped"); return
    import sys, types
    sys.modules.setdefault("zmq", types.ModuleType("zmq"))
    spec = importlib.util.spec_from_file_location("tzm", ref); tzm = importlib.util.module_from_spec(spec); spec.loader.exec_module(tzm)
    sent = []
    pub = tzm.ZMQPublisher.__new__(tzm.ZMQPublisher); pub.verbose = False
    pub.publisher = types.SimpleNamespace(send=lambda m: sent.append(m))
    pub.send_planner(8, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.5, 0.4)
    pub.send_command(True, False, True)
    assert sent[0] == pack_planner(8, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.5, 0.4), "planner bytes differ"
    assert sent[1] == pack_command(True, False, True), "command bytes differ"
    print("[selftest] planner + command messages are byte-identical to the release's test publisher")


DEMO = [  # (seconds, command) - gantry/flat floor demo of the mapping; robot should barely move at these speeds
    (3, {"mode": "idle"}), (4, {"mode": "slowWalk", "lin_vel_x": 0.2}), (3, {"mode": "idle"}),
    (4, {"mode": "slowWalk", "lin_vel_x": 0.2, "face": 90.0}), (3, {"mode": "idle"}),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--demo", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        for c in ({"mode": "slowWalk", "lin_vel_x": 0.3}, {"mode": "handCrawling", "lin_vel_x": 0.8},
                  {"mode": "walk", "lin_vel_x": 1.0, "face": -90.0}, {"mode": "crouch", "lin_vel_x": 0.2, "pelvis_height": 0.55},
                  {"mode": "idle"}):
            print(c, "->", to_planner(c))
        try:
            to_planner({"mode": "forward_jump"})
        except ValueError as e:
            print("forbidden mode rejected:", e)
    if a.demo:
        with SonicCommander(a.host, a.port, dry=a.dry) as sc:
            for dur, c in DEMO:
                t0 = time.time()
                while time.time() - t0 < dur:
                    sc.send(c); time.sleep(0.1)
