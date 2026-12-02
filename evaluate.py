"""Evaluate BOLT in closed loop (Isaac Sim, GPU 0), or check a trained model offline.

    python evaluate.py school  <job id> <amo|spot|sonic> <arm> <trials> [SC2A|SC2A_O1|SC2A_O1L|SC2A_O1N|D1g|HW1|GC2F]
                               arm: bolt (BOLT v7, the method) | stock | earlier versions: g5sm g5sr g5sr0 g5s g5b g5bho ...
    python evaluate.py gym     <job id> <amo|sonic> <GC2F|CC1F> <trials>                 # BOLT v7
    python evaluate.py terrain <spot|amo> <tile> <trial index> <out dir>               # BOLT v7
    python evaluate.py model   --ckpt checkpoints/bolt_v7.pt --device cpu    # offline, no simulator

school / gym results: data/gen5_closed/ and data/gen5_gym/ (runs_<robot>.jsonl per job, videos, decision logs).
"""

import os
import runpy
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
LAUNCHERS = {
    "school": "run_school_cell.sh",
    "gym": "run_gym_cell.sh",
    "terrain": "run_terrain_trial.sh",
}

if len(sys.argv) < 2 or sys.argv[1] not in (*LAUNCHERS, "model"):
    sys.exit(__doc__)
what, args = sys.argv[1], sys.argv[2:]
if what == "model":
    import bolt  # noqa: F401  (puts every BOLT code folder on sys.path)

    sys.argv = ["model_server.py", "--selftest", *args]
    runpy.run_module("model_server", run_name="__main__", alter_sys=True)
else:
    os.execvp("bash", ["bash", os.path.join(ROOT, "bolt", "closed_loop", LAUNCHERS[what]), *args])
