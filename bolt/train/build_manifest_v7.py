#!/usr/bin/env python
"""Builds the training manifest of the current model (v7) from a raw branch-dataset manifest
(`python bolt/train/branch_dataset.py build --out RAW`) and runs its data-quality gate. Exit code 1 = the data failed the gate:
do not train. Used by bolt/train/run_v7_training.sh.

    python bolt/train/build_manifest_v7.py RAW OUT

Details:
gen5b manifest v6 (2026-11-15, crawl-everywhere fix; copy of manifest_g1s_v5.py). Changes vs v5:
  * the 11-15 stand-up batch (suites terrain_g1s_sb / office_g1s_sbc, sids _591dddddd / _541dddddd, XF_C5_STANDB, XF_C5_BOPTS=stockS):
    its B moments try the STAGED stand-up stockS, renamed stock by the unchanged v4 filter (the direct stand-up fell in 1-2 s);
  * the terrain-type table also reads terrain_g1s_sb.json; every v5 key must be present; extra gate on the new batch
    (A rows with low1 on terrain >= MIN_SBA, B:low1 rows with keep + stock >= MIN_SBB).
v5 header:
gen5b manifest v5 (2026-11-04, SONIC terrain / ground-clutter retrain all_g1s_v5). Input: a raw `dataset5b.py build` manifest.
Output: the v5 manifest + a data-QA report (OUT.qa.json); exit 1 when the QA gate fails (the overnight chain then does not train).
Rows = the v4 rows + the new SONIC terrain / clutter rows (suites terrain_g1s_t*, <env>_g1s_t*c), with the SAME filters as
manifest_g1s_v4.py (copied, unchanged):
  1. SONIC s1 situations (sid _(5303|5423)dddd__) lose latL / latR (old pure-lateral sidestep)
  2. SONIC B moments: stockS -> stock (staged stand-up), direct-switch stock dropped; rows with < 2 branches go
QA gate:
  v4  the v4 gate (stockS >= 100; staged success past the obstacle >= 0.8 and above the direct switch) and every key of the v4
      manifest (data/gen_train/gen5b/manifest_g1s_v4.jsonl) is in v5
  new terrain rows (moments) >= MIN_TER, every one of the 9 tile types >= 8 rows; clutter rows >= MIN_CLU;
      on ice / oil_spill / rubble_rocky (train + val) the fast fall rate is above the slow and careful fall rates
      (labels read from the branch npz files); no row from a held-out test tile seed (field seed 0, difficulty 0.6)
"""

import bolt  # noqa: F401  (puts every BOLT code folder on sys.path)
import glob, json, os, re, sys
from collections import Counter, defaultdict
import numpy as np

ROOT = bolt.paths.ROOT
S1 = re.compile(r"_(5303|5423)\d{4}__")
SB = re.compile(r"_(591\d{5}|592\d{5}|593\d{5}|541\d{5}|62\d{6})__")  # 11-15 stand-up batch + 11-16 daylight batch
DAY = re.compile(r"_(593\d{5}|62\d{6})__")
MIN_DAY = int(os.environ.get("XF_V7_MIN_DAY", "150"))
MIN_SBA, MIN_SBB = int(os.environ.get("XF_V6_MIN_SBA", "40")), int(os.environ.get("XF_V6_MIN_SBB", "40"))
V5 = os.path.join(ROOT, "data", "gen_train", "gen5b", "manifest_g1s_v5.jsonl")
NEW = re.compile(r"^(te5_terrain_g1s_|\w\w5_env_(low)?clutter_g1s_)")
NINE = (
    "sand_dunes",
    "rubble_rocky",
    "grass_tufts",
    "roots_leaves",
    "ice",
    "oil_spill",
    "wet_tile",
    "mud_wet",
    "sticky_clay",
)
KEY_T = ("ice", "oil_spill", "rubble_rocky")
MIN_TER, MIN_CLU = int(os.environ.get("XF_V5_MIN_TER", "200")), int(os.environ.get("XF_V5_MIN_CLU", "40"))
V4 = os.path.join(ROOT, "data", "gen_train", "gen5b", "manifest_g1s_v4.jsonl")


def test_seeds():
    import catalog as CT

    return {t["seed"] for t in CT.field_spec(0, None, 0.6)["tiles"]}


def main(raw, out):
    rows = [json.loads(l) for l in open(raw) if l.strip()]
    kept, n_drop, c = [], Counter(), Counter()
    for r in rows:  # ---- the v4 filters (manifest_g1s_v4.py, unchanged)
        keep = list(range(len(r["cls"])))
        if r["base"] == "g1s" and S1.search(r["sid"]):
            keep = [j for j in keep if r["cls"][j] not in ("latL", "latR")]
        if r["base"] == "g1s" and r["group"].startswith("B:"):
            lab_ok = r["label"] == "end" or r["label"].startswith("post")
            for j in keep:
                if r["cls"][j] in ("stock", "stockS"):
                    c[(r["cls"][j], lab_ok, r["y_success"][j] > 0.5)] += 1
            if "stockS" in [r["cls"][j] for j in keep]:
                keep = [j for j in keep if r["cls"][j] != "stock"]
                n_drop["direct_stock_replaced"] += 1
            else:
                n_drop["direct_stock_dropped"] += sum(r["cls"][j] == "stock" for j in keep)
                keep = [j for j in keep if r["cls"][j] != "stock"]
        if len(keep) < 2:
            n_drop["lt2_branches"] += 1
            continue
        r = dict(
            r,
            branches=[r["branches"][j] for j in keep],
            y_success=[r["y_success"][j] for j in keep],
            cls=["stock" if r["cls"][j] == "stockS" else r["cls"][j] for j in keep],
        )
        kept.append(r)
    with open(out, "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    rate = lambda k, ok: c[(k, ok, True)] / max(1, c[(k, ok, True)] + c[(k, ok, False)])
    n_s = sum(v for (k, _, _), v in c.items() if k == "stockS")
    rep = dict(
        rows_in=len(rows),
        rows_out=len(kept),
        branches_out=sum(len(r["branches"]) for r in kept),
        drops=dict(n_drop),
        stockS_n=n_s,
        stockS_succ_clear=round(rate("stockS", True), 3),
        stock_direct_succ_clear=round(rate("stock", True), 3),
        stockS_succ_under=round(rate("stockS", False), 3),
        stock_direct_succ_under=round(rate("stock", False), 3),
        g1s_rows=sum(r["base"] == "g1s" for r in kept),
        bases=dict(Counter(r["base"] for r in kept)),
    )
    fails = []
    if n_s < 100:
        fails.append(f"stockS branches {n_s} < 100")
    if rep["stockS_succ_clear"] < 0.8:
        fails.append(f"staged success past the obstacle {rep['stockS_succ_clear']} < 0.8")
    if rep["stockS_succ_clear"] <= rep["stock_direct_succ_clear"]:
        fails.append("staged not above the direct switch past the obstacle")
    # ---- v4 rows all present
    k4 = {json.loads(l)["key"] for l in open(V4) if l.strip()}
    k5 = {r["key"] for r in kept}
    rep["v4_rows"] = len(k4)
    rep["v4_rows_missing"] = len(k4 - k5)
    if k4 - k5:
        fails.append(f"{len(k4 - k5)} v4 rows missing from v5")
    # ---- new SONIC terrain / clutter rows
    TT = {}
    for fs in (
        glob.glob(os.path.join(ROOT, "data", "gen_v5b", "suites", "terrain_g1s_t*.json"))
        + glob.glob(os.path.join(ROOT, "data", "gen_v5b", "suites", "terrain_g1s_sb*.json"))
        + glob.glob(os.path.join(ROOT, "data", "gen_v5b", "suites", "terrain_g1s_day.json"))
    ):
        for x in json.load(open(fs)):
            TT[x["sid"]] = (x["params"]["type"], int(x["params"]["tile"]["seed"]), float(x["params"]["difficulty"]))
    new = [r for r in kept if r["base"] == "g1s" and NEW.search(r["sid"])]
    ter = [r for r in new if r["family5"] == "terrain"]
    clu = [r for r in new if r["family5"] != "terrain"]
    typ = lambda r: TT[r["sid"].split("__")[0]][0]
    tc = Counter(typ(r) for r in ter)
    ts = test_seeds()
    bad_seed = sorted({r["sid"] for r in ter if TT[r["sid"].split("__")[0]][1] in ts})
    rep.update(
        new_rows=len(new),
        new_branches=sum(len(r["branches"]) for r in new),
        terrain_rows=len(ter),
        clutter_rows=len(clu),
        terrain_rows_by_type=dict(sorted(tc.items())),
        terrain_val_rows=sum(r["split"] == "val" for r in ter),
        clutter_val_rows=sum(r["split"] == "val" for r in clu),
        clutter_by_env=dict(Counter(r["env"] for r in clu)),
        new_night=round(float(np.mean([r["light"].startswith("night") for r in new])), 3) if new else None,
        test_seed_rows=bad_seed,
    )
    if bad_seed:
        fails.append(f"rows on held-out test tile seeds: {bad_seed[:5]}")
    if len(ter) < MIN_TER:
        fails.append(f"terrain rows {len(ter)} < {MIN_TER}")
    if len(clu) < MIN_CLU:
        fails.append(f"clutter rows {len(clu)} < {MIN_CLU}")
    for t in NINE:
        if tc[t] < 8:
            fails.append(f"tile type {t}: {tc[t]} rows < 8")
    fell = defaultdict(Counter)
    zc = {}
    for r in ter:
        if typ(r) not in KEY_T:
            continue
        z = zc.get(r["br"]) or zc.setdefault(
            r["br"], {k: v for k, v in np.load(r["br"]).items() if k in ("y_fell", "b_cls")}
        )
        for k in r["branches"]:
            fell[str(z["b_cls"][k])][int(z["y_fell"][k] > 0.5)] += 1
    fr = {cl: round(v[1] / max(1, sum(v.values())), 3) for cl, v in sorted(fell.items())}
    rep["key_tiles_fell_rate"] = fr
    rep["key_tiles_n"] = {cl: sum(v.values()) for cl, v in sorted(fell.items())}
    if "fast" not in fr or fr["fast"] <= max(fr.get("slow", 0.0), fr.get("careful", 0.0)):
        fails.append(f"fast does not fall more than slow / careful on {KEY_T}: {fr}")
    # ---- v6: every v5 row present + the stand-up batch
    k5o = {json.loads(l)["key"] for l in open(V5) if l.strip()}
    rep["v5_rows"] = len(k5o)
    rep["v5_rows_missing"] = len(k5o - k5)
    if k5o - k5:
        fails.append(f"{len(k5o - k5)} v5 rows missing from v6")
    sb = [r for r in kept if r["base"] == "g1s" and SB.search(r["sid"])]
    sba = [r for r in sb if r["group"][:1] == "A" and "low1" in r["cls"]]
    sbb = [r for r in sb if r["group"].startswith("B:") and "keep" in r["cls"] and "stock" in r["cls"]]
    ys = lambda rs, c: round(float(np.mean([r["y_success"][r["cls"].index(c)] > 0.5 for r in rs])), 3) if rs else None
    rep.update(
        sb_rows=len(sb),
        sb_A_low1_rows=len(sba),
        sb_B_rows=len(sbb),
        sb_by_family=dict(Counter(r["family5"] for r in sb)),
        sb_A_succ=dict(stock=ys(sba, "stock"), low1=ys(sba, "low1")),
        sb_B_succ=dict(keep=ys(sbb, "keep"), stock=ys(sbb, "stock")),
        sb_B_by_label=dict(Counter(r["label"] for r in sbb)),
    )
    day = [r for r in kept if r["base"] == "g1s" and DAY.search(r["sid"])]
    rep["day_rows"] = len(day)
    rep["day_by_family_group"] = dict(Counter(f"{r['family5']}|{r['group']}" for r in day))
    rep["day_B_by_label"] = dict(Counter(r["label"] for r in day if r["group"].startswith("B")))
    if len(day) < MIN_DAY:
        fails.append(f"daylight batch rows {len(day)} < {MIN_DAY}")
    if len(sba) < MIN_SBA:
        fails.append(f"stand-up batch A rows with low1 {len(sba)} < {MIN_SBA}")
    if len(sbb) < MIN_SBB:
        fails.append(f"stand-up batch B rows (keep + stock) {len(sbb)} < {MIN_SBB}")
    rep["qa"] = "PASS" if not fails else "FAIL: " + "; ".join(fails)
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(out + ".qa.json", "w"), indent=1)
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
