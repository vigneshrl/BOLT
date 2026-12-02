#!/usr/bin/env python3
"""
Real G1 bring-up: step through EVERY command the layer can pick, one at a time, operator-confirmed, logging the robot state.
A move the model may choose on the real robot must have passed here first (PLAN.md, phase 2).

Each step: the operator presses Enter to run it (or s = skip, q = stop everything). After the step the robot is sent IDLE and
the operator types the verdict (y = clean, n = problem + a note). Everything goes to <out>/mode_check_<time>.jsonl and the
state samples of each step to <out>/step_<k>.npz.

Phases (choose with --phase):
  gantry  robot hanging, feet just touching: idle, slow walk in place, the facing turn of side-walk. No locomotion modes that
          need the ground.
  floor   harness on, slack rope, flat floor, 3 m clear: slow walk, stealth, careful, crouch walk, walk (slow), side-walk.
  low     harness on, gym mat: hand crawl / elbow crawl from standing, short crawl, then the STAGED STAND-UP exactly as the
          layer runs it (stop low 3 s, idle until upright or 5 s, then slow walk) - the move the model was trained on.

    python3 mode_check.py --phase gantry --cmd-host 127.0.0.1 --state-host 127.0.0.1
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sonic_cmd import SonicCommander  # noqa: E402
from state_sub import StateSubscriber  # noqa: E402

STAGE = dict(stop=3.0, stand_min=1.0, stand_max=5.0, tilt_up=0.2)   # == bolt_method.STAGE_UP5 (pelvis z not measured here)

PHASES = {
    "gantry": [
        ("idle", [(4, {"mode": "idle"})]),
        ("slow walk 0.2 in place (gantry)", [(4, {"mode": "slowWalk", "lin_vel_x": 0.2})]),
        ("facing turn +90 (side-walk posture, no travel)", [(4, {"mode": "idle", "face": 90.0})]),
        ("facing back to 0", [(4, {"mode": "idle", "face": 0.0})]),
    ],
    "floor": [
        ("slow walk 0.3 m/s (nominal 'stock')", [(5, {"mode": "slowWalk", "lin_vel_x": 0.3})]),
        ("slow walk 0.2 m/s ('slow')", [(5, {"mode": "slowWalk", "lin_vel_x": 0.2})]),
        ("stealth 0.2", [(5, {"mode": "stealth", "lin_vel_x": 0.2})]),
        ("careful 0.2", [(5, {"mode": "careful", "lin_vel_x": 0.2})]),
        ("crouch walk 0.2 ('low2')", [(5, {"mode": "crouch", "lin_vel_x": 0.2})]),
        ("walk 0.8 ('fast', capped 1.0)", [(4, {"mode": "walk", "lin_vel_x": 0.8})]),
        ("side-walk right: face -90, travel 0.3 ('latR')", [(2, {"mode": "idle", "face": -90.0}),
                                                            (5, {"mode": "walk", "lin_vel_x": 0.3, "face": -90.0}),
                                                            (3, {"mode": "idle", "face": 0.0})]),
        ("side-walk left: face +90, travel 0.3 ('latL')", [(2, {"mode": "idle", "face": 90.0}),
                                                           (5, {"mode": "walk", "lin_vel_x": 0.3, "face": 90.0}),
                                                           (3, {"mode": "idle", "face": 0.0})]),
    ],
    "low": [
        ("hand crawl: go down (speed 0)", [(5, {"mode": "handCrawling", "lin_vel_x": 0.0})]),
        ("hand crawl 0.4 m/s ('slowP_low1')", [(5, {"mode": "handCrawling", "lin_vel_x": 0.4})]),
        ("STAGED STAND-UP from hand crawl", "staged:handCrawling"),
        ("elbow crawl: go down (speed 0)", [(5, {"mode": "elbowCrawling", "lin_vel_x": 0.0})]),
        ("elbow crawl 0.7 m/s ('ground')", [(5, {"mode": "elbowCrawling", "lin_vel_x": 0.7})]),
        ("STAGED STAND-UP from elbow crawl", "staged:elbowCrawling"),
    ],
}


def tilt_of(r):
    return float(np.arccos(np.clip(-r["g_b"][2], -1, 1)))


def run_seq(sc, sub, seq, rec):
    for dur, cmd in seq:
        t0 = time.time()
        while time.time() - t0 < dur:
            sc.send(cmd); r = sub.buf.latest()
            if r is not None:
                rec.append(dict(t=time.time(), cmd=cmd, tilt=tilt_of(r), w=r["w_b"].tolist(), q=r["q"].tolist()))
            time.sleep(0.05)


def staged_standup(sc, sub, low_mode, rec):
    """the layer's staged stand-up (bolt_method._g5_tick): stop low, idle until upright, then the chosen upright move"""
    t0 = time.time(); ph = 0; t1 = None; upright = None
    while True:
        t = time.time(); r = sub.buf.latest()
        if ph == 0:
            sc.send({"mode": low_mode, "lin_vel_x": 0.0})
            if t - t0 >= STAGE["stop"]:
                ph, t1 = 1, t
        elif ph == 1:
            sc.send({"mode": "idle"})
            up = r is not None and tilt_of(r) < STAGE["tilt_up"]
            if (up and t - t1 >= STAGE["stand_min"]) or t - t1 > STAGE["stand_max"]:
                upright = bool(up); print(f"   stand-up phase done after {t - t1:.1f} s, upright={upright}"); break
        if r is not None:
            rec.append(dict(t=t, cmd={"phase": ph}, tilt=tilt_of(r), w=r["w_b"].tolist(), q=r["q"].tolist()))
        time.sleep(0.05)
    run_seq(sc, sub, [(4, {"mode": "slowWalk", "lin_vel_x": 0.2}), (2, {"mode": "idle"})], rec)
    return upright


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=sorted(PHASES), required=True)
    ap.add_argument("--cmd-host", default="127.0.0.1"); ap.add_argument("--cmd-port", type=int, default=5556)
    ap.add_argument("--state-host", default="localhost"); ap.add_argument("--state-port", type=int, default=5557)
    ap.add_argument("--out", default="logs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); stamp = time.strftime("%Y%m%d_%H%M%S")
    J = open(os.path.join(a.out, f"mode_check_{a.phase}_{stamp}.jsonl"), "a")
    sub = StateSubscriber(a.state_host, a.state_port)
    print("waiting for robot state ..."); t0 = time.time()
    while sub.buf.latest() is None:
        if time.time() - t0 > 10:
            sys.exit("no state from the deploy (check --output-type zmq and --state-host)")
        time.sleep(0.2)
    print(f"state ok ({sub.rate():.0f} msg/s). Phase '{a.phase}'. E-STOP in hand? Harness/gantry checked?")
    with SonicCommander(a.cmd_host, a.cmd_port) as sc:
        for k, (name, seq) in enumerate(PHASES[a.phase]):
            key = input(f"\n[{k}] {name}  -- Enter = run, s = skip, q = quit: ").strip().lower()
            if key == "q":
                break
            if key == "s":
                J.write(json.dumps(dict(step=k, name=name, skipped=True)) + "\n"); continue
            rec = []; extra = {}
            try:
                if isinstance(seq, str) and seq.startswith("staged:"):
                    extra["upright"] = staged_standup(sc, sub, seq.split(":", 1)[1], rec)
                else:
                    run_seq(sc, sub, seq, rec)
            finally:
                sc.send({"mode": "idle"})
            v = input("   verdict y = clean / n = problem: ").strip().lower(); note = "" if v == "y" else input("   note: ")
            tilts = [x["tilt"] for x in rec]
            J.write(json.dumps(dict(step=k, name=name, ok=v == "y", note=note, max_tilt_deg=round(float(np.degrees(max(tilts))), 1) if tilts else None,
                                    n=len(rec), **extra)) + "\n"); J.flush()
            if rec:
                np.savez_compressed(os.path.join(a.out, f"step_{a.phase}_{stamp}_{k}.npz"), t=np.array([x["t"] for x in rec]),
                                    tilt=np.array(tilts), w=np.array([x["w"] for x in rec]), q=np.array([x["q"] for x in rec]),
                                    cmd=np.array([json.dumps(x["cmd"]) for x in rec]))
    sub.close(); print("done ->", J.name)
