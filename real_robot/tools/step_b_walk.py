#!/usr/bin/env python3
"""
Step B (real G1, mobile gantry / harness): the shortest possible walk under the SONIC policy.

  start  ->  idle 5 s  ->  slow_walk FORWARD at 0.2 m/s for WALK_S (default 2 s, max 4 s)  ->  idle 5 s  ->  idle + stop

0.2 m/s is the slowest slow_walk speed in the training range (sonic_cmd.SPEED_RANGE); 2 s at 0.2 m/s ~ 0.4 m of travel.
Only "idle" and "slow_walk" straight ahead are ever sent (no turning, no side steps, no other mode).
Ctrl-C at any time -> idle + stop immediately. SONIC's stop writes damping (xfeas estop patch) and exits.

    python3 step_b_walk.py [WALK_S=2] [--dry]      (run from the folder that holds sonic_cmd.py)
"""
import sys
import time

from sonic_cmd import SonicCommander

walk_s = float(next((a for a in sys.argv[1:] if not a.startswith("-")), 2))
dry = "--dry" in sys.argv
assert 0.5 <= walk_s <= 4, "WALK_S must be 0.5..4 s for step B"

PLAN = [("idle", 5.0, {"mode": "idle"}),
        ("WALK", walk_s, {"mode": "slow_walk", "lin_vel_x": 0.2, "speed": 0.2}),
        ("idle", 5.0, {"mode": "idle"})]

print(f"[step_b] idle 5 s -> slow_walk 0.2 m/s for {walk_s:.1f} s -> idle 5 s -> stop"
      f"{'  (DRY: nothing is sent)' if dry else ''}")
with SonicCommander("127.0.0.1", 5556, dry=dry) as sc:     # __enter__: start + idle; __exit__: idle + stop
    try:
        for name, dur, cmd in PLAN:
            print(f"[step_b] >>> {name} for {dur:.1f} s")
            t0 = time.time()
            while time.time() - t0 < dur:
                sc.send(cmd)
                time.sleep(0.05)
    except KeyboardInterrupt:
        print("[step_b] Ctrl-C -> idle + stop")
print("[step_b] done")
