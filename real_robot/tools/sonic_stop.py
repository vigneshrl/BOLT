#!/usr/bin/env python3
"""Stop a running SONIC (--input-type zmq_manager) the clean way: sends ONLY the 'stop' command on its command port, the
same message bolt_run.py sends on q (SONIC: operator stop -> damping, like A / Select on the gamepad). Sends no start,
no planner / motion command. Use when SONIC's own terminal is lost. Robot on the gantry first.

  .venv_bolt/bin/python tools/sonic_stop.py            # asks for confirmation
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sonic_cmd import pack_command  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--port", type=int, default=5556)
ap.add_argument("--yes", action="store_true", help=argparse.SUPPRESS)
a = ap.parse_args()
if not a.yes and input("Robot on the gantry? Type STOP to send SONIC's stop command (damping): ").strip() != "STOP":
    sys.exit("not confirmed; nothing sent")
import zmq  # noqa: E402
s = zmq.Context.instance().socket(zmq.PUB)
try:
    s.bind(f"tcp://127.0.0.1:{a.port}")
except zmq.ZMQError as e:
    sys.exit(f"port {a.port} busy ({e}): is bolt_run.py still running? Quit it with q instead.")
time.sleep(1.0)                                              # let SONIC's subscriber connect
msg = pack_command(False, True, True)                        # start=0 stop=1 planner=1
for _ in range(10):
    s.send(msg); time.sleep(0.1)
print("[sonic_stop] stop sent 10x. SONIC should print its stop / damping message and exit; check: pgrep -af g1_deploy")
