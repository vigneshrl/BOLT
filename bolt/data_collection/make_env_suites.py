#!/usr/bin/env python
"""Writes the extra suites for the overhang scenes in the other environments and for the scenes with nothing to avoid.

Details:
gen5b env_overhang / null suites. Runs bolt/_support/data_collection/make_suite5.py UNCHANGED in logic (exec of its source, same
lanes, builders, lighting top-up to night >= 0.62, controller pools) with three gen5b changes:
  * output data/gen_v5b/suites/<env>_<base>_<tag>.json (not data/gen_v5/suites), seed offset --seed-off (new sids);
  * env_overhang underside drawn per ASSIGNED controller like crawl v2: with p = --p-crawl, u = t_lo(ctrl) + U(-0.12, +0.18)
    clipped to [0.40, stand_top - 0.06] (t_lo = lowest MOVING probe top; so most need a crouch, ~half fit the lowest posture);
    otherwise the gen5 env_overhang draw (50 % p1 crawl band U(0.50, 1.00) G1 / U(0.45, 0.80) Spot, else the gen_v4 band);
    every such situation stores params.crawl_v2 = {ctrl, t_lo, stand, rel, passable_est} (Spot: below its standing top);
  * --crawl-pool restricts the controller pool to crawl-capable controllers (stand - t_lo >= 0.15), as crawl v2.
Why: every school training lane is within 3 m of the school-course test SC2A (see make_suites.py), so school crawl v2
situations cannot be used; the low-obstacle data comes from office / warehouse_shelves / full_warehouse.
    python3 bolt/data_collection/make_env_suites.py --env office --base g1c --families env_overhang,null --weights 0.8,0.2 --n 40         --seed-off 70000 --tag b1 --crawl-pool
"""

import bolt  # noqa: F401  (puts every BOLT code folder on sys.path)
import os, sys

THIS = os.path.dirname(os.path.abspath(__file__))
ROOT = bolt.paths.ROOT
argv = list(sys.argv[1:])
p_crawl = 0.7
if "--p-crawl" in argv:
    i = argv.index("--p-crawl")
    p_crawl = float(argv[i + 1])
    del argv[i : i + 2]
# 2026-10-31 (SONIC stand-up data): --d-range lo,hi = first-decision distance D before the hazard front (default 3,5 as
# make_suite5); --runout R = goal at least R m past the hazard end (sit['goal_runout'], gensim5._path_geo; capped by the lane)
d_range = (3.0, 5.0)
runout = 0.0
if "--d-range" in argv:
    i = argv.index("--d-range")
    d_range = tuple(float(v) for v in argv[i + 1].split(","))
    del argv[i : i + 2]
if "--runout" in argv:
    i = argv.index("--runout")
    runout = float(argv[i + 1])
    del argv[i : i + 2]
# 2026-11-04 (SONIC terrain / clutter suites): --terrain-types a,b,.. = the tile types of a terrain field (tile k = type k, nt = len);
# --opts-only a,b,.. = sit['opts_only'] (A-moment branch classes); --t-cap-b S = sit['t_cap_b'] (branch horizon, s);
# --a-extra lab:off,.. = sit['a_extra'] (extra A moments at hazard start + off, e.g. on the tile)
tt5b = None
opts5b = None
tcap5b = None
aex5b = None
if "--terrain-types" in argv:
    i = argv.index("--terrain-types")
    tt5b = argv[i + 1].split(",")
    del argv[i : i + 2]
if "--opts-only" in argv:
    i = argv.index("--opts-only")
    opts5b = argv[i + 1].split(",")
    del argv[i : i + 2]
if "--t-cap-b" in argv:
    i = argv.index("--t-cap-b")
    tcap5b = float(argv[i + 1])
    del argv[i : i + 2]
if "--a-extra" in argv:
    i = argv.index("--a-extra")
    aex5b = [[q.split(":")[0], float(q.split(":")[1])] for q in argv[i + 1].split(",")]
    del argv[i : i + 2]
# 11-11 (sidestep data): --gap-w lo,hi = env_gap widths re-drawn U(lo, hi) per situation (seeded by the situation seed)
gapw5b = None
if "--gap-w" in argv:
    i = argv.index("--gap-w")
    gapw5b = tuple(float(v) for v in argv[i + 1].split(","))
    del argv[i : i + 2]
SRC = os.path.join(ROOT, "bolt", "_support", "data_collection", "make_suite5.py")
src = open(SRC).read()
rep = [
    ('OUTD = os.path.join(D5, "suites")', 'OUTD = os.path.join(ROOT, "data", "gen_v5b", "suites")'),
    (
        '        if x["family5"] == "crawl" and not a.crawl_legacy:\n            lo, st = ctrl_low_top(c[0])',
        '        _eo = x["family5"] == "env_overhang" and np.random.default_rng([int(x["seed"]), 13, 4]).random() < P_CRAWL5B\n'
        '        if (x["family5"] == "crawl" or _eo) and not a.crawl_legacy:\n            lo, st = ctrl_low_top(c[0])',
    ),
    (
        '            x["params"]["obj"]["u"] = r3(u)',
        '            (x["params"]["obj"] if "obj" in x["params"] else x["params"])["u"] = r3(u)\n'
        '            if _eo:\n                x["params"]["crawl"] = True; x["aggr"] = True',
    ),
]
# 2026-10-30: SONIC (g1s) is a training base (seed block 950_000, nominal slowWalk 0.3 m/s, probe steady speed 0.31 m/s)
rep += [
    (
        'BOFF = dict(g1c=0, g1g=250_000, g1l=500_000, g1u=750_000, g1p=850_000, spotp=900_000)',
        'BOFF = dict(g1c=0, g1g=250_000, g1l=500_000, g1u=750_000, g1p=850_000, spotp=900_000, g1s=950_000)',
    ),
    (
        'V_NOM = dict(g1c=0.3, g1g=0.3, g1l=0.3, g1u=0.3, g1p=0.73, spotp=0.6)[a.base]',
        'V_NOM = dict(g1c=0.3, g1g=0.3, g1l=0.3, g1u=0.3, g1p=0.73, spotp=0.6, g1s=0.3)[a.base]',
    ),
    (
        'V_MEAS = dict(g1c=0.2, g1g=0.25, g1l=0.25, g1u=0.25, g1p=0.7, spotp=0.55)[a.base]',
        'V_MEAS = dict(g1c=0.2, g1g=0.25, g1l=0.25, g1u=0.25, g1p=0.7, spotp=0.55, g1s=0.3)[a.base]',
    ),
]
rep += [
    ('    D = float(rng.uniform(3.0, 5.0))', '    D = float(rng.uniform(*D_RANGE5B))'),
    (
        '        D = lim - s_sp - WARM\n        if D < 3.0:\n            s_sp = 0.2; D = lim - s_sp - WARM\n            if D < 3.0:',
        '        D = lim - s_sp - WARM\n        if D < D_RANGE5B[0]:\n            s_sp = 0.2; D = lim - s_sp - WARM\n            if D < D_RANGE5B[0]:',
    ),
    (
        '    name = f"{a.env}_{a.base}" + (f"_{a.tag}" if a.tag else "")',
        '    if RUNOUT5B > 0:\n        for x in S:\n            x["goal_runout"] = RUNOUT5B\n    name = f"{a.env}_{a.base}" + (f"_{a.tag}" if a.tag else "")',
    ),
]
rep += [
    ('            nt = 14; k = i % nt; field = ', '            nt = len(TT5B) if TT5B else 14; k = i % nt; field = '),
    (
        '            x = EV.make_terrain_v2(sd, RK, k, field)',
        '            EV.EF.TERRAIN_TYPES = TT5B\n            x = EV.make_terrain_v2(sd, RK, k, field)',
    ),
    (
        '    if RUNOUT5B > 0:\n',
        '    for x in S:\n        if GAPW5B and x.get("family5") == "env_gap":\n'
        '            x["params"]["w"] = round(float(np.random.default_rng([int(x["seed"]), 77]).uniform(*GAPW5B)), 3)\n'
        '        if OPTS5B:\n            x["opts_only"] = list(OPTS5B)\n'
        '        if TCAP5B:\n            x["t_cap_b"] = TCAP5B\n        if AEX5B:\n            x["a_extra"] = AEX5B\n'
        '    if RUNOUT5B > 0:\n',
    ),
]
for a_, b_ in rep:
    assert src.count(a_) == 1, a_
    src = src.replace(a_, b_)
sys.argv = [SRC] + argv
g = dict(
    __name__="__main__",
    __file__=SRC,
    P_CRAWL5B=p_crawl,
    D_RANGE5B=d_range,
    RUNOUT5B=runout,
    TT5B=tt5b,
    OPTS5B=opts5b,
    TCAP5B=tcap5b,
    AEX5B=aex5b,
    GAPW5B=gapw5b,
)
exec(compile(src, SRC + " (gen5b)", "exec"), g)
