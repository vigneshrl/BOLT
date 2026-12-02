# Real G1 + GEAR-SONIC + BOLT: lab runbook (cral01)

Safety first: harness / gantry rope, mat, nobody in front, one operator always holding the Unitree remote.
**L2+B = latched damping (e-stop), works in every mode.** Never Ctrl-C SONIC (kills it without damping): stop it with
A / Select (gamepad mode) or O (keyboard).

Machines: cral01 `eno1` 192.168.123.222 · robot motion PC .161 · Jetson (camera) .164 (`ssh unitree@192.168.123.164`).
Folder on cral01: `$BOLT_ROOT/real_robot`. Run `export RG=$BOLT_ROOT/real_robot` in each new
shell so `$RG` below works (or type the full path).

---

## 1. SONIC controller

```bash
cd $BOLT_ROOT/real_robot/docker
./sonic_robot.sh shell                 # container xfeas-sonic-atk9sb, workspace /workspace/g1_deploy
source scripts/setup_env.sh >/dev/null 2>&1; export HAS_ROS2=0
```

**Gamepad driving / shadow / dry run** (`gamepad_manager`):
```bash
just run g1_deploy_onnx_ref eno1 policy/release/model_decoder.onnx reference/example/ --obs-config policy/release/observation_config.yaml --encoder-file policy/release/model_encoder.onnx --planner-file planner/target_vel/V2/planner_sonic.onnx --input-type gamepad_manager --output-type zmq --enable-csv-logs
```
Wait for `Init Done` (3 s ramp to the default pose), then **Start**.

**BOLT live run** (`zmq_manager`): the same command with `--input-type zmq_manager`. Do NOT press Start: after `Init Done`
the robot only holds the default pose (keep it on the gantry). The runner sends start once the camera is up -> the robot stands
at idle, speed 0, and stays there until you press `w`. (SONIC publishes its state only after start.)

Gamepad (gamepad_manager): Start = control · Select / A = stop (damping) · left stick = direction · L1/R1 facing ±45° ·
D-Up standing set · D-Down squat set · in the squat set X steps squat → kneel → crawl → elbow crawl, B steps back out
(about 4 s, hands off). **Never press Y, X in the standing set, D-Left or D-Right.**

## 2. Head camera (Jetson)

After every robot reboot, free the colour stream first (Unitree's videohub holds it):
```bash
ssh -t unitree@192.168.123.164 'sudo systemctl stop master_service; sudo /unitree/sbin/start-stop-daemon --stop --pidfile=/unitree/var/run/videohub_pc4.pid --exec /unitree/module/video_hub_pc4/videohub_pc4; sleep 5; pgrep -a videohub'
```
You should see only `videohub_pc4_chest`. To undo: reboot, or `sudo systemctl start master_service`.

Check (5 s, read-only), then stream:
```bash
ssh -t unitree@192.168.123.164 'cd ~/xfeas_cam && PYTHONPATH=~/xfeas_cam/rs_pkgs python3 cam_check.py 5'      # expect RESULT: OK
ssh -t unitree@192.168.123.164 'cd ~/xfeas_cam && PYTHONPATH=~/xfeas_cam/rs_pkgs python3 cam_stream.py --hz 10'
```
After editing `tools/cam_stream.py` on cral01: `scp $RG/tools/cam_stream.py unitree@192.168.123.164:~/xfeas_cam/`.
pyrealsense2 lives only in `~/xfeas_cam/rs_pkgs` (remove with `rm -rf ~/xfeas_cam/rs_pkgs`).

## 3. Visualisation (Foxglove)

```bash
cd $RG && .venv_viz/bin/python tools/fox_viz.py --cam-pitch-deg 32 [--mcap logs/viz/run1.mcap]
```
In Foxglove: open connection → Foxglove WebSocket → `ws://localhost:8765`.
- 3D panel: frame `world`, URDF layer `package://g1/g1_29dof.urdf`, topics `/camera/points` and `/robot/status`.
- Image panels: `/camera/color`, `/camera/depth`, `/xfeas/model_view`.
- Raw Messages panel: `/xfeas/decision`.
- Plot panel: `/sonic/state.temp_max`, `/sonic/state.base_rpy_deg[1]`.

## 4. Debug: temperatures, voice warnings, state

| What | How |
|---|---|
| Temperature report | press **F** in SONIC's terminal (also spoken: "Hottest motors …") |
| Live temperatures | Foxglove plot `/sonic/state.temp_max`, `/sonic/state.temp.<joint>` |
| Spoken "Warning! High temperature at …" | a motor is **≥ 90 °C**: stop, damp, cool for 10–15 min (our working limit is 70 °C; start tests below 60 °C) |
| "Motor error detected" | stop and check |
| "ROBOT DATA LATE" | network / CPU hiccup; note the time |
| Logs after a run | `./sonic_robot.sh export-logs` (CSV incl. `motor_temperature`) |
| Is the state stream alive? | `/robot/status` text in Foxglove (red = NO SONIC STATE) |
| Camera vs training check | `record_session.py --no-state` on the Jetson, then `~/.conda/envs/phoenix-isaac/bin/python check_inputs.py --session logs/<name>` |

## 5. BOLT (our method): shadow → dry → live

All three run on cral01 in `.venv_bolt` (the v7 model on GPU 0, about 30 ms per decision, every 0.25 s). They need SONIC
(state on port 5557) and `cam_stream.py` running. Logs go to `logs/<mode>/<name>/decisions.jsonl` (+ input frames).

| Mode | SONIC input type | Who moves the robot | Sends to SONIC? |
|---|---|---|---|
| `shadow` | gamepad_manager | operator with the gamepad | **no**; logs what the model would pick |
| `dry` | gamepad_manager | operator with the gamepad | **no**; also runs the execution logic and prints the exact planner messages |
| `live` | zmq_manager | model picks the MODE, operator sets the SPEED from the keyboard | **yes** (type `LIVE` to confirm) |

```bash
cd $RG
.venv_bolt/bin/python bolt_run.py --mode shadow --name table_s1
.venv_bolt/bin/python bolt_run.py --mode dry    --name table_d1
.venv_bolt/bin/python bolt_run.py --mode live   --name table_l1 --max-speed 0.3
```
Options: `--allow stock,slow,low1,slowP_low1` (modes the model may switch to; default: the gamepad-tested ones),
`--sidestep` (also allow SIDESTEP left / right), `--max-speed` (≤ 0.4), `--max-seconds 180`, `--cam-pitch-deg 32`.

Sidestep (`--sidestep`, added 2026-11-23, not yet tried on the robot): for gaps narrower than the shoulders (< ~0.45 m)
the model's first choice is a sidestep. As in training, the body turns 90° (left or right) and keeps travelling along the
lane, so it steps sideways through. Real robot: slow walk at your speed, capped at 0.3 m/s. SPACE holds it turned; `u` turns
it back to face forward. It never swaps directly from one side to the other, and sidestep → crawl first turns back upright.
First test it on the gantry in open space before using it at a gap.

Crouch (`--crouch`, added 2026-11-23, not yet tried on the robot): crouch walk (SONIC planner mode 22, the same "crouch" the
model was trained with; on the gamepad it sits in the D-Right styled set, which we never pressed). Capped at 0.3 m/s;
SPACE holds it crouched; `u` stands it up. Every change into or out of crouch, other than from or to upright walking, stands
up first (crouch ↔ crawl and crouch ↔ sidestep go through upright).
```bash
.venv_bolt/bin/python bolt_run.py --mode live --name table_l1 --max-speed 0.3 --sidestep --crouch
```

Model inputs (on by default since 2026-11-22): the last 6 s of robot state + commands (10 Hz) and up to 4 recent camera
frames, as in training. Frame spacing uses the commanded forward speed (no odometry); in shadow mode it is by time.
`--no-hist` / `--no-mem` turn them off (the earlier single-frame behaviour), e.g. to compare.

Keys (dry / live): `w` / `s` faster / slower (0 → 0.2 → 0.3 → 0.4 m/s) · SPACE speed 0 (hold) · `u` stand up (staged) and
pause the model until `p` · `p` pause / resume the model · `q` quit (only when upright).

Live rules:
- A switch needs 3 decisions in a row and a 2 s hold, and happens only while the speed is above 0.
- Crawl entry and exit are staged through kneel (2 s each), exactly as the gamepad does it.
- Crawls move at 0.4 m/s.
- Stale camera or state forces speed 0.

**DANGER: if the runner stops while the robot crawls, SONIC goes to IDLE 1 s later, which means it tries to stand up.
Always press `u` and wait until it's upright before `q`. Otherwise press L2+B.**

Record camera + depth + decision ("TO PASS: …") as a video:
```bash
cd $RG && .venv_viz/bin/python bolt_record.py --name table_walk1      # -> logs/rec/<name>/video.mp4, frames/, index.jsonl
```

Third-person video with the head camera + decision as an inset (offline, after the run). While filming, wave a hand close
in front of the robot's head camera once (the sync mark); note the phone time of the wave:
```bash
cd $RG && .venv_viz/bin/python tools/pov_overlay.py --phone <phone video> --rec logs/rec/<name> --phone-sync 0:12.4 --preview 30
cd $RG && .venv_viz/bin/python tools/pov_overlay.py --phone <phone video> --rec logs/rec/<name> --phone-sync 0:12.4   # -> overlay.mp4
```
`--preview T` writes one still (check sync / layout first); `--shift S` nudges the inset later (+) or earlier (-);
`--layout rgb` (colour only), `--corner tr`.

## 6. Clean shutdown
1. If the robot is crawling: `u` (live) or B then D-Up (gamepad); wait until upright.
2. Live: `q` in the runner (idle + stop → damping). Gamepad: A or Select.
3. Lower the robot onto the gantry; stop `cam_stream.py`, `fox_viz.py` and the recorder with Ctrl-C.
4. Optional: `sudo systemctl start master_service` on the Jetson (Unitree app video back).
