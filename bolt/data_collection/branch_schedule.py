#!/usr/bin/env python
"""Decides which commands are tried from which moments: switching at several distances from the obstacle, holding
vs standing up once crouched, and scenes with nothing to avoid. Deterministic, no random switching.

Details:
gen5b BRANCH SCHEDULE (pure python, deterministic)..

No random switching: every run starts from a saved moment (or the spawn) with ONE command that is then held to the end of
the run (goal / fall / stall / t_max). Steering always stays with the stock path follower. What is tried is chosen from the
controller's OWN candidate menu (candidates) by the MEASURED effect (descriptors e_top / e_vx / e_vy / e_fell), never by name.

command classes (pick_classes):
  stock   the NOMINAL candidate
  slow    upright (no crouch / pitch / lateral, measured top within 6 cm of stock), e_vx closest to 0.5 x stock e_vx
  fast    upright, the highest e_vx >= 1.15 x stock e_vx
  low1    the lowest measured top among MOVING (e_vx >= 0.03, not fallen in the probe, no lateral) candidates with
          top >= 5 cm below stock; ties (1 cm) -> e_vx closest to stock e_vx
  low2    the next lowest moving top in ANOTHER transition class, >= 3 cm above low1
  latL / latR  the largest measured +/- e_vy (upright height), preferring e_vx >= 0.3 x stock
  stop    only when the menu has no slow / fast / posture (PHP-like menus)
  slowP   (per posture P) same class as P, e_vx closest to 0.5 x e_vx(P), moving
Schedules (plan, with the 10-27 time cut: A distances {2.0, 1.5, 1.0, 0.5}, B points {-0.5, mid, end, +0.5, +1.5}):
  A  stock prefix; moments at d before the hazard start; options = every class (stock = the prefix run itself)
  B  (low-obstacle families) prefix = stock, then P in {low1, low2} from d = 1.5; moments relative to the hazard;
     options keep P (= the B prefix run) / stock (stand up) / the other posture / slowP
  C  (null) 2 moments; options stock (prefix run) / slow / low1 / fast
"""

import bolt  # noqa: F401  (puts every BOLT code folder on sys.path)
import numpy as np
import descriptors as DS

KI = DS.KI
A_D = (2.0, 1.5, 1.0, 0.5)
B_PTS = (
    ("pre0.5", "front", -0.5),
    ("mid", "mid", 0.0),
    ("end", "end", 0.0),
    ("post0.5", "end", 0.5),
    ("post1.5", "end", 1.5),
)
B_FROM_D = 1.5
LOW_FAMS = ("crawl", "overhang", "env_overhang")
# Per-controller EXTRA classes (2026-10-30, user: SONIC trained with its own skills). Picked from the controller's own menu by
# MODE name (the user named the skills; the measured-effect picker would drop elbowCrawling, which fell in SONIC's probe):
#   ground  = elbowCrawling (forced in although e_fell = 1, so the data shows when it is unsafe)
#   careful / stealth = styled upright gaits
#   latL / latR = the sidestep with the NOMINAL gait (slowWalk + lateral), replacing the e_vy picker's 'run' lateral;
#                 since 10-31 the facing-offset candidate (face +-90, slowWalk 0.5 along the lane)
EXTRA = {
    "g1s": dict(
        modes=dict(ground="elbowCrawling", careful="careful", stealth="stealth"),
        lat_mode="slowWalk",
        # 10-31: more stand-up moments after the overhang (SONIC suites have >= 3 m run-out, make_env_suites --runout)
        b_extra=(("post1.0", "end", 1.0), ("post2.5", "end", 2.5)),
        # 11-01: staged stand-up option stockS = stop in P at zero speed -> idle until upright -> stock
        # (flat-floor check sonic_seq_test.py; the direct switch 'stock' fell ~50 % in the s3 data)
        staged_up=True,
    )
}
SIDE_FAMS = ("slot", "env_lowclutter", "lowclutter", "clutter", "env_gap")
# 11-11 (user go): XF_C5_SIDEB=1 -> gap families also get SIDESTEP B moments: prefix = latL / latR from d = B_FROM_D (the robot
# is mid-sidestep at every moment). Points: time-based mid-turn moments (label, None, dt after the switch) + positions relative
# to the gap. Options: keep (driver) / stock (leave the sidestep: turn back + walk) / other (the other side) / low1 (crawl).
import os as _os

SIDE_B = _os.environ.get("XF_C5_SIDEB", "0") == "1"
SIDE_B_FAMS = ("env_gap", "slot", "gap")
# 11-15 (user go, crawl-everywhere fix): XF_C5_STANDB=1 -> terrain / clutter families also get B (stand-up) moments with the
# robot crawling (low1 from d = B_FROM_D); options = XF_C5_BOPTS (default: stock = the direct stand-up the selector offers).
# Default off: every existing collection is unchanged.
STAND_B = _os.environ.get("XF_C5_STANDB", "0") == "1"
STAND_B_FAMS = ("terrain", "env_clutter", "env_lowclutter", "clutter", "lowclutter")
STAND_B_OPTS = tuple(_os.environ.get("XF_C5_BOPTS", "stock").split(","))
SIDE_B_PTS_T = (("turn0.75", 0.75), ("turn1.5", 1.5), ("turn3.0", 3.0))
SIDE_B_PTS = (
    ("pre0.5", "front", -0.5),
    ("mid", "mid", 0.0),
    ("end", "end", 0.0),
    ("post0.5", "end", 0.5),
    ("post1.0", "end", 1.0),
)


def pick_classes(C, X, lateral=True):
    """-> {class: candidate index}"""
    N = len(C)
    xn = X[1]
    top_s = float(xn[KI["e_top"]]) if xn[KI["e_top"]] > 0 else 9.0
    v_n = max(float(xn[KI["e_vx"]]), 0.05)
    ok = np.array(
        [
            C[i]["kind"] not in ("KEEP", "NOMINAL") and X[i, KI["e_fell"]] < 0.5 and X[i, KI["e_missing"]] < 0.5
            for i in range(N)
        ]
    )
    top = np.where(X[:, KI["e_top"]] > 0, X[:, KI["e_top"]], 9.0)
    ev = X[:, KI["e_vx"]]
    ey = X[:, KI["e_vy"]]
    lat = np.abs(X[:, KI["c_vy"]]) > 1e-3
    static = X[:, KI["c_mode_static"]] > 0.5
    upright = (X[:, KI["c_h"]] > -1e-3) & (np.abs(X[:, KI["c_p"]]) < 1e-3) & ~lat & (top >= top_s - 0.06) & ~static
    out = {"stock": 1}
    m = ok & upright & (ev >= 0.03) & (ev <= 0.8 * v_n)
    if m.any():
        i = np.where(m)[0]
        out["slow"] = int(i[np.argmin(np.abs(ev[i] - 0.5 * v_n))])
    m = ok & upright & (ev >= 1.15 * v_n)
    if m.any():
        i = np.where(m)[0]
        out["fast"] = int(i[np.argmax(ev[i])])
    mv = ok & (ev >= 0.03) & ~lat & ~static & (top <= top_s - 0.05)
    if mv.any():
        i = np.where(mv)[0]
        o = sorted(i, key=lambda k: (round(float(top[k]), 2), abs(float(ev[k]) - v_n)))
        out["low1"] = int(o[0])
        c1, t1 = C[o[0]]["cls"], float(top[o[0]])
        o2 = [k for k in o if C[k]["cls"] != c1 and float(top[k]) >= t1 + 0.03]
        if o2:
            out["low2"] = int(o2[0])
    if lateral:
        for nm, sg in (("latL", 1.0), ("latR", -1.0)):
            m = ok & lat & (sg * ey >= 0.05) & (X[:, KI["c_h"]] > -1e-3)
            if m.any():
                i = np.where(m)[0]
                sc = sg * ey[i] - np.where(ev[i] >= 0.3 * v_n, 0.0, 10.0)
                out[nm] = int(i[np.argmax(sc)])
    if not any(k in out for k in ("slow", "fast", "low1")):
        m = np.array([C[i]["kind"] not in ("KEEP", "NOMINAL") for i in range(N)]) & (np.abs(ev) < 0.03)
        if m.any():
            out["stop"] = int(np.where(m)[0][0])
    return out


def extra_classes(base, C, X):
    """-> {class: candidate index} for EXTRA[base]; per mode the non-lateral candidate whose measured e_vx is closest to the
    nominal's; latL / latR = the lat_mode candidate with +/- lin_vel_y"""
    ex = EXTRA.get(base)
    if not ex:
        return {}
    v_n = max(float(X[1][KI["e_vx"]]), 0.05)
    out = {}
    for nm, mode in ex["modes"].items():
        idx = [i for i, c in enumerate(C) if c["kind"] == "mode" and (c.get("cmd") or {}).get("mode") == mode]
        if idx:
            out[nm] = int(min(idx, key=lambda i: abs(float(X[i, KI["e_vx"]]) - v_n)))
    for nm, sg in (("latL", 1.0), ("latR", -1.0)):
        # 2026-10-31: the sidestep is the facing-offset candidate (body turned +-90 deg travelling along the lane,
        # candidates 'mode_face'); the old mode_lateral pick (vx 0.5 + vy 0.8 = a diagonal walk into the wall) only if absent
        idx = [
            i
            for i, c in enumerate(C)
            if c["kind"] == "mode_face" and sg * float((c.get("cmd") or {}).get("face") or 0.0) > 0
        ]
        idx = idx or [
            i
            for i, c in enumerate(C)
            if c["kind"] == "mode_lateral"
            and (c.get("cmd") or {}).get("mode") == ex["lat_mode"]
            and sg * float((c.get("cmd") or {}).get("lin_vel_y") or 0.0) > 0
        ]
        if idx:
            out[nm] = int(idx[0])
    return out


def slow_in(C, X, p):
    ev = X[:, KI["e_vx"]]
    m = (
        np.array([C[i]["cls"] == C[p]["cls"] and i != p and X[i, KI["e_fell"]] < 0.5 for i in range(len(C))])
        & (ev >= 0.02)
        & (ev <= 0.8 * ev[p])
    )
    if not m.any():
        return None
    i = np.where(m)[0]
    return int(i[np.argmin(np.abs(ev[i] - 0.5 * ev[p]))])


def plan(family5, C, X, robot, hazards, arc_goal, front_reach=0.0, base=None, a_extra=(), opts_only=()):
    """-> dict(classes, A=[(label, arc)], B={P: [(label, arc)]}, opts); arcs are BASE path arclengths. d (A) and pre0.5 (B) are
    measured from the body FRONT (base + front_reach: G1 0.25 m, Spot 0.90 m incl. the stowed arm, gensim5.COMMIT_REACH);
    mid / end / post points are base positions relative to the hazard (the body is under it / its rear clears it)."""
    lateral = family5 in SIDE_FAMS
    cl = pick_classes(C, X, lateral=lateral)
    ex = extra_classes(base, C, X)
    for k, v in ex.items():
        if k.startswith("lat") and not lateral:
            continue
        cl[k] = v
    out = dict(classes=cl, A=[], B={}, opts_A=[], opts_B={}, null=family5 == "null")
    if family5 == "null" or not hazards:
        g = float(arc_goal)
        out["A"] = [("null_a", g - 3.0), ("null_b", g - 1.5)]
        out["opts_A"] = [k for k in ("slow", "low1", "fast") if k in cl]
        return out
    h = min(hazards, key=lambda z: z["arc0"])
    a0, a1 = float(h["arc0"]), float(h["arc1"])
    out["A"] = [(f"d{d:.1f}", a0 - front_reach - d) for d in A_D]
    # 11-04 terrain / clutter suites (sit['a_extra'] = [[label, offset from the hazard START (base arclength)], ..]): moments ON
    # the tile as well (the test asks the model while it walks on the terrain); kept only >= 1.0 m before the goal
    for lab, off in a_extra or ():
        if a0 + float(off) < float(arc_goal) - 1.0:
            out["A"].append((str(lab), a0 + float(off)))
    out["opts_A"] = [k for k in cl if k != "stock"]
    if opts_only:  # 11-04 sit['opts_only']: branch classes tried at A moments (walk gaits + crouch)
        out["opts_A"] = [k for k in out["opts_A"] if k in set(opts_only)]
    if (family5 in LOW_FAMS or (STAND_B and family5 in STAND_B_FAMS)) and robot in ("g1", "spot"):
        for P in ("low1", "low2"):
            if P not in cl or (STAND_B and family5 not in LOW_FAMS and P != "low1"):
                continue
            other = "low2" if P == "low1" else "low1"
            pts = []
            for lab, ref, off in sorted(
                B_PTS + tuple(EXTRA.get(base, {}).get("b_extra", ())),
                key=lambda q: (q[1] != "front", q[1] != "mid", q[2]),
            ):
                r = a0 - front_reach if ref == "front" else a1 if ref == "end" else 0.5 * (a0 + a1)
                pts.append((lab, r + off))
            if (
                STAND_B and family5 == "terrain"
            ):  # 11-15b: terrain hazard end lies past the goal -> stand up ON the tile instead
                pts = [("pre0.5", a0 - front_reach - 0.5)] + [(f"on{d:.1f}", a0 + d) for d in (1.0, 2.0, 3.5, 5.0)]
            out["B"][P] = [
                p for p in pts if p[1] > a0 - front_reach - B_FROM_D + 0.05 and p[1] < float(arc_goal) - 0.05
            ]
            if (
                STAND_B and family5 not in LOW_FAMS and _os.environ.get("XF_C5_STANDB_T", "0") == "1"
            ):  # 11-16: stand up soon
                out["B"][P] = [(lab, None, dt) for lab, dt in (("tc0.5", 0.5), ("tc1.0", 1.0), ("tc2.0", 2.0))] + out[
                    "B"
                ][P]  # after the crawl starts
            o = {"stock": cl["stock"]}
            if other in cl:
                o["other"] = cl[other]
            sp = slow_in(C, X, cl[P])
            if sp is not None:
                o["slowP"] = sp
            if EXTRA.get(base, {}).get("staged_up"):
                o["stockS"] = cl["stock"]
            if "ground" in cl and cl["ground"] != cl[P]:
                o["ground"] = cl["ground"]
            if STAND_B and family5 not in LOW_FAMS:  # 11-15 stand-up data: only the options the selector offers
                o = {k: v for k, v in o.items() if k in STAND_B_OPTS}
            out["opts_B"][P] = o
    if SIDE_B and family5 in SIDE_B_FAMS and robot == "g1":
        for P, Q in (("latR", "latL"), ("latL", "latR")):
            if P not in cl:
                continue
            pts = [(lab, None, dt) for lab, dt in SIDE_B_PTS_T]
            for lab, ref, off in SIDE_B_PTS:
                r = a0 - front_reach if ref == "front" else a1 if ref == "end" else 0.5 * (a0 + a1)
                if r + off > a0 - front_reach - B_FROM_D + 0.05 and r + off < float(arc_goal) - 0.05:
                    pts.append((lab, r + off))
            out["B"][P] = pts
            o = {"stock": cl["stock"]}
            if Q in cl:
                o["other"] = cl[Q]
            if "low1" in cl:
                o["low1"] = cl["low1"]
            out["opts_B"][P] = o
    return out
