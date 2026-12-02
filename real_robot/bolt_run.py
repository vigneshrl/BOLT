#!/usr/bin/env python3
"""
BOLT on the real G1 (run on cral01). One program, three modes:

  --mode shadow  the model decides every 0.25 s; NOTHING is sent. Drive with the gamepad (SONIC --input-type gamepad_manager).
  --mode dry     shadow + the full execution logic (operator throttle, commit / hold rules, staged crawl transitions,
                 speed caps): prints and logs the EXACT planner messages it would send. Still sends NOTHING.
  --mode live    the same messages ARE sent to SONIC (SONIC started with --input-type zmq_manager). The model picks the MODE;
                 the operator sets the forward SPEED from this terminal. Requires typing LIVE at start.

Operator keys (dry / live, in this terminal):  w = faster (0.2 / 0.3 / 0.4)   s = slower (then 0)   SPACE = speed 0 (hold the current posture)
  u = stand up (staged) and pause the model until p     p = pause / resume the model (hold the mode in force)
  q = quit (only when upright: idle + stop -> SONIC damps; in a crawl press u first)
  The Unitree remote's L2+B e-stop stays active in every mode.

Execution rules (live / dry), all from the gamepad's own behaviour or the simulator layer:
  * a new mode must win COMMIT_N = 3 decisions in a row (0.75 s) and the previous one must have been held >= MIN_HOLD 2 s;
    no mode changes while the operator speed is 0 (the robot only changes posture while it is being driven forward)
  * crawl entry / exit is staged exactly like gamepad_manager.hpp: upright -> kneel_two_legs 2 s -> hand crawl (-> elbow);
    hand crawl -> kneel_two_legs 2 s -> upright; elbow -> hand crawl 2 s -> kneel 2 s -> upright
  * modes the model may switch to (--allow, default: walk / slow walk / hand crawl, the ones tested with the gamepad;
    --sidestep adds latL / latR, --crouch adds low2);
    a pick outside the set is replaced by the best allowed candidate (logged as "restricted")
  * speed: upright modes use the operator speed (<= --max-speed, hard cap 0.4 m/s); crawls move at 0.4 m/s while the operator
    speed is > 0; speed 0 = idle when upright, hold the posture (zero speed) in a crawl
  * stale camera or SONIC state (> 0.5 s): operator speed forced to 0 (posture held); press w again to continue
  * sidestep (latL / latR, --sidestep): as in training (candidates 'mode_face'): the body turns +-90 deg and keeps travelling
    along the lane, i.e. steps sideways through a narrow gap. Real robot: slow_walk at the operator speed capped to
    SIDESTEP_MAX_SPEED (training used walk 1.0 m/s); speed 0 = idle while keeping the turned facing; the opposite side is
    never taken directly (no 180 deg turn): the side in force is kept until the model picks a non-sidestep class
  * crouch (low2, --crouch): planner crouch_walk (id 22, == the simulator's 'crouch'), a standing-type mode: entered and left
    directly from upright (no kneel), from a crawl via kneel -> upright first; operator speed capped to CROUCH_MAX_SPEED;
    speed 0 = crouch_walk at zero speed (stays crouched, never 'idle', which would stand up)
  * heartbeat 20 Hz; if this loop stalls > 1 s the heartbeat holds the CURRENT mode at zero speed (never "idle" from a crawl)

    .venv_bolt/bin/python bolt_run.py --mode shadow --name table_s1
    .venv_bolt/bin/python bolt_run.py --mode dry    --name table_d1
    .venv_bolt/bin/python bolt_run.py --mode live   --name table_l1 --max-speed 0.3
"""
import argparse
import json
import os
import select
import socket
import struct
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))  # the BOLT repo
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import bolt  # noqa: E402,F401  (puts every BOLT code folder on sys.path)

CKPT = os.path.join(ROOT, "checkpoints", "bolt_v7.pt")
CTRL = "g1s"
PERIOD = 0.25
COMMIT_N, MIN_HOLD, STAGE_S = 3, 2.0, 2.0
HARD_MAX_SPEED, CRAWL_SPEED = 0.4, 0.4
ACTION = {
    "stock": ("WALK upright", "keep walking (standing set, slow walk)"),
    "slow": ("WALK slowly", "keep walking, slower"),
    "fast": ("WALK fast", "walk (faster)"),
    "careful": ("WALK carefully", "careful walk"),
    "stealth": ("WALK stealth", "stealth walk"),
    "low2": ("CROUCH", "crouch walk"),
    "low1": ("HAND CRAWL", "D-Down, X x3 (crawl), then forward taps"),
    "slowP_low1": ("HAND CRAWL slowly", "D-Down, X x3 (crawl), then short forward taps"),
    "ground": ("ELBOW CRAWL", "crawl, X once more (elbow crawl), then forward taps"),
    "latL": ("SIDESTEP left", "body turned left 90 deg, stepping sideways along the lane"),
    "latR": ("SIDESTEP right", "body turned right 90 deg, stepping sideways along the lane"),
}
# posture level of each class: 0 upright, 1 hand crawl, 2 elbow crawl
LEVEL = {"low1": 1, "slowP_low1": 1, "ground": 2}
PLANNER = {0: "slow_walk", 1: "hand_crawl", 2: "elbow_crawl"}
DEFAULT_ALLOW = "stock,slow,low1,slowP_low1"
FACE = {"latL": 90.0, "latR": -90.0}      # sidestep = facing offset (deg) while travelling along the lane (training's cmd face)
SIDESTEP_MAX_SPEED = 0.3
CROUCH = {"low2"}                         # crouch walk (planner crouch_walk = id 22; training cmd {"mode": "crouch", vx 0.2})
CROUCH_MAX_SPEED = 0.3
UPRIGHT = {"stock", "slow", "fast", "careful", "stealth", "latL", "latR"}   # walking classes (posture level 0)


def recv_exact(s, n):
    b = bytearray()
    while len(b) < n:
        c = s.recv(n - len(b))
        if not c:
            raise ConnectionError("camera stream closed")
        b += c
    return bytes(b)


class CamClient(threading.Thread):
    def __init__(self, host, port):
        super().__init__(daemon=True)
        self.host, self.port = host, port
        self.lock = threading.Lock(); self.frame = None

    def run(self):
        import cv2
        while True:
            try:
                s = socket.create_connection((self.host, self.port), timeout=3.0); s.settimeout(5.0)
                print(f"[xfeas] camera connected {self.host}:{self.port}", flush=True)
                while True:
                    h = json.loads(recv_exact(s, struct.unpack(">I", recv_exact(s, 4))[0]))
                    jpg = recv_exact(s, h["n_rgb"]); png = recv_exact(s, h["n_depth"])
                    bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    mm = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
                    with self.lock:
                        self.frame = (time.time(), bgr[..., ::-1].copy(), mm.astype(np.float32) / 1000.0, (h["fx"], h["fy"], h["cx"], h["cy"]))
            except (OSError, ConnectionError, ValueError) as e:
                print(f"[xfeas] camera not available ({e}); retrying in 2 s", flush=True)
                time.sleep(2.0)

    def latest(self):
        with self.lock:
            return self.frame


class StateClient(threading.Thread):
    def __init__(self, host, port, robs):
        super().__init__(daemon=True)
        self.host, self.port, self.robs = host, port, robs
        self.lock = threading.Lock(); self.t_rx = 0.0

    def run(self):
        import msgpack
        import zmq
        sock = zmq.Context.instance().socket(zmq.SUB)               # SUB only
        sock.setsockopt(zmq.RCVTIMEO, 500); sock.setsockopt(zmq.SUBSCRIBE, b"g1_debug")
        sock.connect(f"tcp://{self.host}:{self.port}")
        while True:
            try:
                raw = sock.recv()
            except zmq.Again:
                continue
            m = msgpack.unpackb(raw[len(b"g1_debug"):], raw=False)
            if not m.get("body_q") or len(m["body_q"]) != 29:
                continue
            with self.lock:
                self.robs.push_state(time.time(), m)
                self.t_rx = time.time()


class Keys(threading.Thread):
    """single-key operator input from this terminal (cbreak mode); restored on exit"""

    def __init__(self):
        super().__init__(daemon=True)
        self.q, self.lock, self.ok = [], threading.Lock(), sys.stdin.isatty()
        self.old = None

    def run(self):
        if not self.ok:
            return
        import termios
        import tty
        fd = sys.stdin.fileno(); self.old = termios.tcgetattr(fd); tty.setcbreak(fd)
        while True:
            r, _, _ = select.select([sys.stdin], [], [], 0.1)
            if r:
                c = sys.stdin.read(1)
                with self.lock:
                    self.q.append(c)

    def pop(self):
        with self.lock:
            q, self.q = self.q, []
        return q

    def restore(self):
        if self.old is not None:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.old)


class Executor:
    """model class picks + operator speed -> SONIC planner commands (live) / printed messages (dry)"""

    def __init__(self, cls_cmd, allow, max_speed, commander, log):
        self.cls_cmd, self.allow, self.max_speed, self.sc, self.log = cls_cmd, allow, max_speed, commander, log
        self.cur, self.t_switch, self.any_switch = "stock", time.time(), False
        self.pending, self.n_pending = None, 0
        self.stages = []                  # [(planner mode name, seconds)] still to run before `cur` takes effect
        self.t_stage = 0.0
        self.speed, self.paused_until, self.paused = 0.0, 0.0, False
        self.last_msg = None

    def level(self, cls=None):
        return LEVEL.get(cls or self.cur, 0)

    def plan_stages(self, a, b):
        if a == b:
            return []
        if a == 0 and b == 1:
            return [("kneel_two_legs", STAGE_S)]
        if a == 0 and b == 2:
            return [("kneel_two_legs", STAGE_S), ("hand_crawl", STAGE_S)]
        if a == 1 and b == 0:
            return [("kneel_two_legs", STAGE_S)]
        if a == 2 and b == 0:
            return [("hand_crawl", STAGE_S), ("kneel_two_legs", STAGE_S)]
        return []                          # hand <-> elbow: direct (after the hold time, == the gamepad's 2 s)

    def switch(self, new, why):
        a, b = self.level(), self.level(new)
        self.stages = self.plan_stages(a, b); self.t_stage = time.time()
        self.log(f"[exec] SWITCH {self.cur} -> {new} ({why})" + (f", staged via {[s for s, _ in self.stages]}" if self.stages else ""))
        self.cur, self.t_switch, self.any_switch = new, time.time(), True
        self.pending, self.n_pending = None, 0

    def on_decision(self, table):
        """table sorted by U (best first). Returns (class executed now, restricted flag)."""
        now = time.time()
        best = table[0]["cls"]
        if best in self.allow:
            pick = best
        elif best in UPRIGHT:        # a walking move that is not allowed (walk fast, sidestep, ...) -> the best allowed WALK
            pick = next((r["cls"] for r in table if r["cls"] in self.allow and r["cls"] in UPRIGHT), "stock")
        else:                        # crouch / elbow crawl not allowed -> the best allowed class
            pick = next((r["cls"] for r in table if r["cls"] in self.allow), self.cur)
        if pick in FACE and self.cur in FACE and pick != self.cur:
            pick = self.cur                                   # never swap sides directly (a 180 deg turn)
        elif self.cur in FACE and (LEVEL.get(pick, 0) > 0 or pick in CROUCH):
            pick = "stock"                                    # sidestep -> crawl / crouch: first turn back to face the lane
        elif self.level() > 0 and pick in CROUCH:
            pick = "stock"                                    # crawl -> crouch: first stand up (kneel -> upright)
        elif self.cur in CROUCH and (LEVEL.get(pick, 0) > 0 or pick in FACE):
            pick = "stock"                                    # crouch -> crawl / sidestep: first stand up straight
        restricted = pick != best
        if self.paused or now < self.paused_until or self.stages or self.speed <= 0:
            self.pending, self.n_pending = None, 0      # no mode changes while the operator holds (speed 0)
            return pick, restricted
        if pick == self.cur:
            self.pending, self.n_pending = None, 0
        else:
            self.n_pending = self.n_pending + 1 if pick == self.pending else 1
            self.pending = pick
            if self.n_pending >= COMMIT_N and now - self.t_switch >= MIN_HOLD:
                self.switch(pick, f"model, {COMMIT_N} decisions in a row")
        return pick, restricted

    def stand_up(self):
        if self.level() > 0 or self.cur in FACE or self.cur in CROUCH:   # crawl: staged; sidestep: face the lane; crouch: up
            self.switch("stock", "operator u")
        self.paused = True                       # stays upright until the operator resumes the model with p

    def command(self):
        """the planner command for this 50 ms tick"""
        now = time.time()
        while self.stages and now - self.t_stage >= self.stages[0][1]:
            self.stages.pop(0); self.t_stage = now
        if self.stages:
            return {"mode": self.stages[0][0]}, f"stage {self.stages[0][0]} ({self.stages[0][1] - (now - self.t_stage):.1f} s left)"
        lv = self.level()
        if lv == 0 and self.cur in CROUCH:
            if self.speed <= 0:
                return {"mode": "crouch_walk", "lin_vel_x": 0.0}, "crouch, speed 0 (held crouched)"
            v = min(self.speed, CROUCH_MAX_SPEED)
            return {"mode": "crouch_walk", "lin_vel_x": v}, f"crouch {v:.1f} m/s"
        if lv == 0 and self.cur in FACE:
            face = FACE[self.cur]
            if self.speed <= 0:
                return {"mode": "idle", "face": face}, f"sidestep, facing {face:+.0f} deg, speed 0"
            v = min(self.speed, SIDESTEP_MAX_SPEED)
            return {"mode": "slow_walk", "lin_vel_x": v, "face": face}, f"sidestep, facing {face:+.0f} deg, {v:.1f} m/s"
        if lv == 0:
            if self.speed <= 0:
                return {"mode": "idle"}, "upright, speed 0"
            return {"mode": "slow_walk", "lin_vel_x": self.speed}, f"upright {self.speed:.1f} m/s"
        mode = PLANNER[lv]
        if self.speed <= 0:
            return {"mode": mode, "lin_vel_x": 0.0}, f"{mode} hold"
        return {"mode": mode, "lin_vel_x": CRAWL_SPEED, "speed": CRAWL_SPEED}, f"{mode} {CRAWL_SPEED:.1f} m/s"

    def tick(self):
        cmd, desc = self.command()
        self.sc.send(cmd)
        self.last_msg = (cmd, desc)
        return cmd, desc


def make_commander(live, log, port=5556):
    from sonic_cmd import SonicCommander, pack_planner, to_planner

    class HoldCommander(SonicCommander):
        """watchdog holds the CURRENT mode at zero speed (an 'idle' out of a crawl would try to stand up abruptly)"""

        def _beat(self):
            while self._run:
                with self._lock:
                    stale = time.time() - self._t_send > 1.0
                    raw = self._msg
                if stale and self.last is not None:
                    m, _, f, _, h, _ = self.last
                    raw = pack_planner(m, (0.0, 0.0, 0.0), f, -1.0 if m in (0, 4, 5, 6, 7) else 0.0, h)
                    if not getattr(self, "_warned", False):
                        self.log("[sonic_cmd] WATCHDOG: no command for > 1 s -> holding the current mode at zero speed"); self._warned = True
                else:
                    self._warned = False
                if raw is not None:
                    self._pub(raw)
                time.sleep(0.05)

    return HoldCommander("127.0.0.1", port, dry=not live, log=log)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("shadow", "dry", "live"), default="shadow")
    ap.add_argument("--name", default=None)
    ap.add_argument("--cam-host", default="192.168.123.164"); ap.add_argument("--cam-port", type=int, default=5600)
    ap.add_argument("--sonic-host", default="127.0.0.1"); ap.add_argument("--sonic-port", type=int, default=5557)
    ap.add_argument("--cam-pitch-deg", type=float, default=32.0, help="REAL head camera pitch below the torso axis (measured)")
    ap.add_argument("--allow", default=DEFAULT_ALLOW, help="classes the model may switch to in dry / live")
    ap.add_argument("--sidestep", action="store_true", help="also allow the sidestep classes latL / latR (dry / live)")
    ap.add_argument("--crouch", action="store_true", help="also allow the crouch walk class low2 (dry / live)")
    ap.add_argument("--max-speed", type=float, default=0.3, help=f"operator speed cap, m/s (hard cap {HARD_MAX_SPEED})")
    ap.add_argument("--max-seconds", type=float, default=180.0, help="dry / live: operator speed forced to 0 after this")
    ap.add_argument("--ckpt", default=CKPT); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--pub", default="tcp://127.0.0.1:5610", help="local decision feed for fox_viz / bolt_record")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after N s (0 = until q / Ctrl-C)")
    ap.add_argument("--no-hist", action="store_true", help="do not send the 6 s h(t) history (as before 2026-11-22)")
    ap.add_argument("--as-run", action="store_true",
                    help="plain v7 exactly as run on the robot in Nov 2026: no mode mapping, no fix 1, no fix 2")
    ap.add_argument("--no-mem", action="store_true", help="do not send the 4-frame memory; feas from the current frame only")
    ap.add_argument("--yes-live", action="store_true", help=argparse.SUPPRESS)       # tests only: skip the typed confirmation
    ap.add_argument("--sonic-cmd-port", type=int, default=5556, help=argparse.SUPPRESS)  # tests only (loopback fake SONIC)
    ap.add_argument("--key-script", default="", help=argparse.SUPPRESS)  # tests only: "sec:key,..." injected keys ("sp" = SPACE)
    a = ap.parse_args()
    assert ":5556" not in a.pub, "5556 is SONIC's command port"
    a.max_speed = min(a.max_speed, HARD_MAX_SPEED)
    allow = {c.strip() for c in a.allow.split(",") if c.strip()} | {"stock"} | ({"latL", "latR"} if a.sidestep else set()) | (CROUCH if a.crouch else set())
    name = a.name or time.strftime(f"{a.mode}_%Y%m%d_%H%M%S")
    base_name, i = name, 2
    while os.path.exists(os.path.join(HERE, "logs", a.mode, name)):          # never append to / overwrite an earlier run
        name, i = f"{base_name}_{i}", i + 1
    if name != base_name:
        print(f"[xfeas] logs/{a.mode}/{base_name} exists -> this run is logs/{a.mode}/{name}", flush=True)

    if a.mode in ("dry", "live") and not sys.stdin.isatty() and not a.key_script:
        print("[xfeas] ERROR: no terminal for the keys (w/s/SPACE/u/p/q). Run it in an interactive shell: a normal SSH "
              "login, tmux or screen -- not 'ssh host cmd' without -t, nohup or '&'.", flush=True)
        return
    if a.mode == "live":
        print("=" * 78 + "\nXFEAS LIVE: the model will SWITCH THE ROBOT'S MODE (walk / crawl) through SONIC.\n"
              "Before you continue: SONIC runs with --input-type zmq_manager, robot on the harness / gantry rope, mat ahead,\n"
              "nobody in front, operator holding the Unitree remote (L2+B = damping).\n"
              f"Allowed modes: {sorted(allow)}.  Max speed {a.max_speed} m/s (crawls 0.4).\n" + "=" * 78, flush=True)
        if not a.yes_live and input("Type LIVE to continue: ").strip() != "LIVE":
            print("not confirmed; exiting"); return

    import cv2
    import zmq
    if not a.as_run:  # BOLT defaults = the bolt arm in simulation: mode mapping + fix 1 (gap) + fix 2 (side-step state)
        for k in ("XF_G5_CUR_MAP", "BOLT_GAP_FIX", "BOLT_SIDESTEP_STATE"):
            os.environ.setdefault(k, "1")
    import model_server as SG
    if os.environ.get("BOLT_GAP_FIX") == "1":  # fix 1: corrected gap measurement in the perception
        import feas as _FE
        import gap_measure as _GAP

        _FE.gap_from_points = _GAP.gap_from_points
    print(f"[bolt] settings: mode mapping {os.environ.get('XF_G5_CUR_MAP', '0')}, fix 1 {os.environ.get('BOLT_GAP_FIX', '0')}, "
          f"fix 2 {os.environ.get('BOLT_SIDESTEP_STATE', '0')}" + (" (--as-run)" if a.as_run else ""), flush=True)
    from bolt_real import RealObs

    out = os.path.join(HERE, "logs", a.mode, name); os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    print(f"[xfeas] loading {a.ckpt} ...", flush=True)
    sel = SG.Selector5(ckpt=a.ckpt, device=a.device)
    g = sel.g5b_ctrl(CTRL); C, cl = g["C"], g["cl"]
    cls_cmd = {k: C[i]["cmd"] for k, i in cl.items()}
    robs = RealObs(a.cam_pitch_deg, use_hist=not a.no_hist, use_mem=not a.no_mem)
    print(f"[xfeas] model inputs: history {'OFF' if a.no_hist else 'on (6 s, 10 Hz)'}, memory frames "
          f"{'OFF' if a.no_mem else 'on (4 frames, distance rule)'}", flush=True)
    pub = zmq.Context.instance().socket(zmq.PUB); pub.bind(a.pub)
    cam = CamClient(a.cam_host, a.cam_port); cam.start()
    st = StateClient(a.sonic_host, a.sonic_port, robs); st.start()
    flog = open(os.path.join(out, "decisions.jsonl"), "a")
    log = lambda s: (print(s, flush=True), flog.write(json.dumps(dict(t=time.time(), event=s)) + "\n"), flog.flush())
    json.dump(dict(name=name, mode=a.mode, ckpt=a.ckpt, ctrl=CTRL, cam_pitch_deg=a.cam_pitch_deg, allow=sorted(allow),
                   history=not a.no_hist, memory=not a.no_mem,
                   max_speed=a.max_speed, src=sel.src, started=time.strftime("%Y-%m-%d %H:%M:%S")),
              open(os.path.join(out, "meta.json"), "w"), indent=1)

    ex, keys = None, None
    if a.mode in ("dry", "live"):
        sc = make_commander(a.mode == "live", log, a.sonic_cmd_port)
        ex = Executor(cls_cmd, allow, a.max_speed, sc, log)
        # wait for fresh inputs before anything starts. SONIC publishes its state only AFTER start (zmq_manager: from us;
        # gamepad_manager: the operator's Start), so live waits for the camera, sends start, then waits for the state.
        def _fresh_state():
            with st.lock:
                return robs.ready() and time.time() - st.t_rx < 0.5
        def _fresh_cam():
            fr = cam.latest()
            return fr is not None and time.time() - fr[0] < 0.5
        t_w = time.time()
        while not (_fresh_cam() and (a.mode == "live" or _fresh_state())):
            if time.time() - t_w > 2:
                print("[xfeas] waiting for " + ("the camera" if a.mode == "live" else
                      "SONIC state (press Start on the gamepad) + camera") + " before starting ...", flush=True); t_w = time.time()
            time.sleep(0.1)
        if a.mode == "live":
            print("[xfeas] camera OK -> sending start to SONIC: the robot stands (idle, speed 0)", flush=True)
        sc.start()                                    # live: start + planner on, idle; dry: printed only
        t_w, t_s = time.time(), time.time()
        while not _fresh_state():
            if time.time() - t_w > 2:
                print(f"[xfeas] waiting for SONIC state ({time.time() - t_s:.0f} s) ... SONIC running with --output-type zmq?", flush=True)
                t_w = time.time()
            time.sleep(0.1)
        print("[xfeas] SONIC state OK", flush=True)
        keys = Keys(); keys.start()
        if a.key_script:
            t_ks = time.time()
            def _inject():
                for item in a.key_script.split(","):
                    sec, key = item.split(":")
                    time.sleep(max(0.0, t_ks + float(sec) - time.time()))
                    with keys.lock:
                        keys.q.append(" " if key == "sp" else key)
            threading.Thread(target=_inject, daemon=True).start()
        print("[xfeas] keys: w/s speed up/down (0, 0.2, 0.3, 0.4)   SPACE speed 0   u stand up   p pause model   q quit", flush=True)
    print(f"[xfeas] mode {a.mode.upper()}: " + {"shadow": "nothing is sent to SONIC", "dry": "messages are PRINTED, nothing is sent",
                                                "live": "commands ARE sent to SONIC"}[a.mode] + f"  -> {out}", flush=True)

    k, t0 = 0, time.time()
    t_end = t0 + a.seconds if a.seconds > 0 else float("inf")
    t_next, last_wait, stale_noted = 0.0, 0.0, False
    quit_req = False
    try:
        while time.time() < t_end and not quit_req:
            now = time.time()
            fr = cam.latest()
            with st.lock:
                ok_state = robs.ready() and now - st.t_rx < 0.5
            ok_cam = fr is not None and now - fr[0] < 0.5
            # ---------------- operator + execution tick (dry / live), 20 Hz
            if ex is not None:
                for c in keys.pop():
                    if c == "w":
                        ex.speed = round(min(a.max_speed, max(0.2, ex.speed + 0.1)), 2); log(f"[op] speed {ex.speed:.1f}")
                    elif c == "s":
                        ex.speed = round(ex.speed - 0.1, 2) if ex.speed > 0.2 else 0.0; log(f"[op] speed {ex.speed:.1f}")
                    elif c == " ":
                        ex.speed = 0.0; log("[op] speed 0 (hold)")
                    elif c == "u":
                        ex.stand_up(); log("[op] stand up (staged); model PAUSED until you press p")
                    elif c == "p":
                        ex.paused = not ex.paused; log(f"[op] model {'PAUSED (holding ' + ex.cur + ')' if ex.paused else 'resumed'}")
                    elif c == "q":
                        if ex.level() > 0 or ex.stages:
                            log("[op] q ignored: in a crawl / transition. Press u (stand up) first, or L2+B on the remote")
                        else:
                            quit_req = True
                if not (ok_state and ok_cam) and ex.speed > 0:
                    ex.speed = 0.0; log("[safety] stale camera / SONIC state -> speed 0 (press w to continue)")
                if now - t0 > a.max_seconds and ex.speed > 0:
                    ex.speed = 0.0; log(f"[safety] max {a.max_seconds:.0f} s reached -> speed 0")
                pc, _ = ex.tick()
                with st.lock:                                  # the command in force -> the h(t) history
                    robs.set_cmd(pc.get("mode", "idle"), pc.get("lin_vel_x", 0.0), pc.get("face", 0.0))
            if now < t_next:
                time.sleep(0.05 if ex is not None else 0.01); continue
            t_next = now + PERIOD
            # ---------------- decision, 4 Hz
            if not (ok_state and ok_cam):
                if now - last_wait > 2.0:
                    last_wait = now
                    why = ("no SONIC state (SONIC running with --output-type zmq?)" if not ok_state else "") + \
                          (" no camera frames (cam_stream.py on the Jetson?)" if not ok_cam else "")
                    print(f"[xfeas] waiting: {why.strip()}", flush=True)
                    pub.send(b"dec" + json.dumps(dict(t=now, waiting=why.strip())).encode())
                continue
            t_cam, rgb, dep, K = fr
            t_dec = time.time()
            cur = ex.cur if ex is not None else "stock"
            with st.lock:
                obs, dbg = robs.request(rgb, dep, K, g["P"], t_now=now)
                vx = robs.vx()
            ch = sel.choose_g5b(obs, CTRL, "g1", cls_cmd[cur], (time.time() - ex.t_switch) if ex else 5.0,
                                ex.any_switch if ex else False, vx)
            dt_ms = (time.time() - t_dec) * 1e3
            tab = sorted(ch["table"], key=lambda r: -r["U"])
            label, how = ACTION.get(ch["cls"], (ch["cls"], ""))
            fd = dbg["fd"]; hf, xf = fd.get("h_free_min"), fd.get("x_at_h_free")
            geo = (f"overhead clearance {hf:.2f} m at {xf:.1f} m ahead" if hf is not None and hf < 9 and xf is not None
                   else "no overhead obstacle seen")
            exe = None
            if ex is not None:
                pick, restricted = ex.on_decision(tab)
                cmd, desc = ex.last_msg or (None, "")
                exe = dict(in_force=ex.cur, label_in_force=ACTION.get(ex.cur, (ex.cur,))[0], pick_allowed=pick, restricted=restricted,
                           pending=ex.pending, n_pending=ex.n_pending, stages=[s for s, _ in ex.stages], speed=ex.speed,
                           paused=ex.paused, planner=cmd, planner_desc=desc, sent=(a.mode == "live"))
            rec = dict(k=k, t=now, mode=a.mode, cam_age=round(now - t_cam, 3), ms=round(dt_ms, 1), pick=ch["cls"], label=label, how=how,
                       p=round(ch["p"], 3), U=round(ch["U"], 3), p_stock=round(ch["p_stock"], 3), cmd=ch["cmd"], geometry=geo,
                       fd=fd, feas=ch["feas_raw"], notes=dbg["notes"], exec=exe,
                       table=[dict(cls=r["cls"], label=ACTION.get(r["cls"], (r["cls"],))[0], U=r["U"], p=r["p"], p_fall=r["p_fall"],
                                   p_contact=r["p_contact"], progress=r["progress"]) for r in tab])
            flog.write(json.dumps(rec) + "\n"); flog.flush()
            vis = np.concatenate([dbg["rgb"][..., ::-1], cv2.applyColorMap(
                np.clip(np.nan_to_num(dbg["depth"], nan=0.0) / 4.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)], 1)
            _, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if k % 4 == 0:
                np.savez_compressed(os.path.join(out, "frames", f"dec_{k:05d}.npz"), rgb=dbg["rgb"], depth=dbg["depth"].astype(np.float16),
                                    real_rgb=rgb, real_depth=dep.astype(np.float16), cam_mount_M=obs["cam_mount_M"], feas=obs["feas"],
                                    **{kk: obs[kk] for kk in obs if kk.startswith("hist_") or kk in ("t_hist", "cam_hist", "cam_mount_base")})
            pub.send(b"dec" + json.dumps(rec).encode()); pub.send(b"img" + jpg.tobytes())
            top = "  ".join(f"{r['label']} {r['p']:.2f}" for r in rec["table"][:3])
            ex_s = (f" | IN FORCE {exe['label_in_force']}" + (f" [{exe['planner_desc']}]") +
                    (" (restricted)" if exe["restricted"] else "")) if exe else ""
            print(f"[xfeas] #{k:4d} model: {label:17s} p={ch['p']:.2f}{ex_s} | {geo} | {dt_ms:.0f} ms | {top}", flush=True)
            k += 1
    except KeyboardInterrupt:
        if ex is not None and ex.level() > 0:
            ex.speed = 0.0
            log("[op] Ctrl-C in a crawl: holding the posture at speed 0. Stand up (u) is NOT automatic. Use the remote, or "
                "restart the runner and press u.")
            ex.tick(); time.sleep(0.2)
    finally:
        if ex is not None:
            if ex.level() == 0 and not ex.stages:
                ex.sc.stop()                          # idle + stop -> SONIC damps (live)
            else:
                log("[xfeas] DANGER: exiting while crawling. SONIC switches to IDLE (= tries to stand up) 1 s after the "
                    "last planner message. Press L2+B on the remote NOW if the robot is not already lying safely.")
            keys.restore()
        flog.close()
        print(f"[xfeas] stopped after {k} decisions -> {out}", flush=True)


if __name__ == "__main__":
    main()
