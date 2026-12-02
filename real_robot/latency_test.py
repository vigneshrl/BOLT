#!/usr/bin/env python3
"""
Can this machine run the layer's model fast enough? The layer decides every 0.25 s (bolt_method PERIOD), so one decision
(request -> model_server.Selector5.choose_g5b: context build + DINOv3 backbone + ensemble heads) must take well under 250 ms,
with SONIC's own TensorRT policy running on the same Jetson.

Uses saved decision requests from the simulator (samples/*.npz, written by model_server XF_G5_DUMP_REQ), so it needs no robot.

    python3 latency_test.py --ckpt <path>/all_g1s_v7/model.pt --n 50
Prints the median / p90 / max time per decision and the picks (sanity: the same as in the simulator run).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT); import bolt  # noqa: E401,F401  (puts every BOLT code folder on sys.path)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "data", "gen_train", "gen5b", "runs", "all_g1s_v7", "model.pt"))
    ap.add_argument("--samples", default=os.path.join(HERE, "samples")); ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    import torch
    import model_server as SG
    t0 = time.time(); sel = SG.Selector5(ckpt=a.ckpt, device=a.device); t_load = time.time() - t0
    files = sorted(glob.glob(os.path.join(a.samples, "*.npz")))
    assert files, f"no samples in {a.samples}"
    reqs = [SG.decode_request(open(f, "rb").read()) for f in files]
    T = []; picks = []
    for k in range(a.n + 3):
        obs, meta = reqs[k % len(reqs)]
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t = time.time()
        ch = sel.choose_g5b(dict(obs), meta["ctrl_id"], meta["robot"], json.loads(str(meta["g5_cur_cmd"])) if str(meta["g5_cur_cmd"]) else None,
                            float(meta["g5_t_since"]), bool(meta["g5_any_switch"]), float(meta["g5_vx"]))
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        if k >= 3:                                       # skip warm-up (cuDNN autotune, first allocations)
            T.append((time.time() - t) * 1e3); picks.append((os.path.basename(files[k % len(files)]), ch["cls"], round(ch["p"], 2)))
    T = np.array(T)
    print(f"[latency] device {a.device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}), model load {t_load:.1f} s")
    print(f"[latency] per decision: median {np.median(T):.0f} ms  p90 {np.percentile(T, 90):.0f} ms  max {T.max():.0f} ms  "
          f"(budget 250 ms; target < 150 ms with SONIC running)")
    if torch.cuda.is_available():
        print(f"[latency] GPU memory peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    for p in picks[:len(files)]:
        print("   ", p)
