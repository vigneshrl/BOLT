#!/usr/bin/env python3
"""
Step A (real G1, gantry): hand control to the SONIC policy while it is told to STAND STILL, then stop.

  start=1 planner=1  ->  planner mode "idle" (zero speed) re-sent at 20 Hz for SECONDS  ->  idle + stop=1

Nothing but "idle" is ever sent: no movement, no speed, no other mode. The final stop makes SONIC write damping
(kp=0, kd=8; xfeas estop patch) and exit. Ctrl-C at any time -> idle + stop immediately.
Uses sonic_cmd.SonicCommander (byte-identical to NVIDIA's test publisher; see sonic_cmd.py --selftest).

    python3 step_a_idle.py [SECONDS=30] [--dry]      (run from the folder that holds sonic_cmd.py)
"""
import sys
import time

from sonic_cmd import SonicCommander

seconds = float(next((a for a in sys.argv[1:] if not a.startswith("-")), 30))
dry = "--dry" in sys.argv
assert 1 <= seconds <= 120, "SECONDS must be 1..120"

print(f"[step_a] policy start, IDLE only, for {seconds:.0f} s, then idle + stop{'  (DRY: nothing is sent)' if dry else ''}")
with SonicCommander("127.0.0.1", 5556, dry=dry) as sc:     # __enter__: start=1 planner=1, idle; __exit__: idle + stop
    t0 = time.time()
    try:
        while time.time() - t0 < seconds:
            sc.send({"mode": "idle"})
            time.sleep(0.1)
            if int(time.time() - t0) % 5 == 0 and (time.time() - t0) % 5 < 0.1:
                print(f"[step_a] {time.time() - t0:5.1f} s  idle")
    except KeyboardInterrupt:
        print("[step_a] Ctrl-C -> idle + stop")
print("[step_a] done")
