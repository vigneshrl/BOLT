# BOLT on the real Unitree G1

This folder runs BOLT on a real **Unitree G1** with the **GEAR-SONIC** controller. It is the code we used for the
real-robot videos.

<p align="center"><img src="../docs/media/real_robot.gif" width="520"></p>

> **Safety first.** Always use a gantry or harness, a mat, and keep one person holding the Unitree remote.
> **L2 + B on the remote = emergency stop** (the robot goes limp). It works in every mode.
> Never stop SONIC with Ctrl-C (the robot would fall): stop it with A / Select on the gamepad, or O on the keyboard.

---

## How it fits together

```
 Jetson (on the robot)                 Lab PC (tethered by Ethernet)                       Robot
 head D435i camera ── cam_stream.py ─►  bolt_run.py  ── mode + speed (ZMQ) ─►  GEAR-SONIC  ──► motors
                                          │   ▲                                 (Docker)
                                          ▼   └──── robot state (ZMQ) ──────────────┘
                                    BOLT model (GPU)
```

* **GEAR-SONIC** runs in Docker on a lab PC with an NVIDIA GPU, connected to the robot by an Ethernet cable.
* **The head camera** streams from the robot's Jetson to the PC (`tools/cam_stream.py`).
* **`bolt_run.py`** runs on the PC. Every 0.25 s it turns the camera image and the robot state into the model's input
  (`bolt_real.py`), asks the BOLT model which mode to use, and sends that mode to SONIC.
* **You** set the forward speed from the keyboard. BOLT picks the mode (walk, slow walk, crawl, crouch, side-step).

---

## One-time setup

1. **Lab PC**: Ubuntu 22.04, NVIDIA GPU, Docker with the NVIDIA runtime. Clone this repo and run
   `bash third_party/setup.sh` (it fetches GR00T-WholeBodyControl, which contains the SONIC deploy code, and GEAR-SONIC).
2. **Build SONIC in Docker** (in `real_robot/docker/`, about an hour the first time):
   ```bash
   ./sonic_robot.sh check                                   # read-only: GPU, Docker, models
   ./sonic_robot.sh extract-trt <TensorRT-10.13*.tar.gz>    # TensorRT 10.13 from NVIDIA (exactly this version)
   ./sonic_robot.sh prep-ctx && ./sonic_robot.sh build      # the Docker image
   ./sonic_robot.sh stage-ws && ./sonic_robot.sh stage-trt  # copy the SONIC code, models and TensorRT into Docker volumes
   ./sonic_robot.sh shell                                   # then inside: source scripts/setup_env.sh; export HAS_ROS2=0; just build
   ```
   `stage-ws` also applies our **e-stop patch** (`docker/patches/estop_patch.py`), which makes L2 + B work at all times.
3. **Network**: give the PC a static address on the robot's network, `192.168.123.222/24`, without a default route.
   See `docker/CRAL02_NETWORK.md`.
4. **Camera on the Jetson** (`192.168.123.164`): copy `tools/cam_stream.py` and `tools/cam_check.py` to `~/xfeas_cam/`
   and install `pyrealsense2` there.
5. **Python on the PC** (`.venv_bolt`): PyTorch, then `pip install -e <repo> pyzmq msgpack opencv-python`.
   For the live view, a second environment (`.venv_viz`) with `foxglove-sdk mcap pyzmq msgpack opencv-python`.

---

## Every session

Open one terminal per step. `source env.sh` from the repo first, and set `RG=$BOLT_ROOT/real_robot`.

**1. Start SONIC** (robot hanging on the gantry):
```bash
cd $RG/docker && ./sonic_robot.sh shell
source scripts/setup_env.sh >/dev/null 2>&1; export HAS_ROS2=0
just run g1_deploy_onnx_ref eno1 policy/release/model_decoder.onnx reference/example/ \
    --obs-config policy/release/observation_config.yaml --encoder-file policy/release/model_encoder.onnx \
    --planner-file planner/target_vel/V2/planner_sonic.onnx --input-type zmq_manager --output-type zmq --enable-csv-logs
```
Wait for `Init Done`. Do **not** press Start: `bolt_run.py` starts the robot once the camera is up.
(For shadow / dry runs use `--input-type gamepad_manager` and drive with the gamepad.)

**2. Start the camera** (after every robot reboot, first free the camera from Unitree's video service; see `RUNBOOK.md`):
```bash
ssh -t unitree@192.168.123.164 'cd ~/xfeas_cam && python3 cam_check.py 5'      # expect RESULT: OK
ssh -t unitree@192.168.123.164 'cd ~/xfeas_cam && python3 cam_stream.py --hz 10'
```

**3. Optional, the live view** (Foxglove, `ws://localhost:8765`):
```bash
cd $RG && .venv_viz/bin/python tools/fox_viz.py --cam-pitch-deg 32
```

**4. Run BOLT**, in three steps. Always go in this order with a new scene:

| Step | Command | What happens |
|---|---|---|
| shadow | `.venv_bolt/bin/python bolt_run.py --mode shadow --name test1` | you drive with the gamepad; BOLT only logs what it would pick |
| dry | `.venv_bolt/bin/python bolt_run.py --mode dry --name test1` | same, and it also prints the exact commands it would send |
| live | `.venv_bolt/bin/python bolt_run.py --mode live --name test1 --max-speed 0.3` | BOLT sends the modes, you set the speed (type `LIVE` to confirm) |

Keys (dry / live): `w` faster · `s` slower · SPACE stop and hold the pose · `u` stand up and pause BOLT · `p` pause /
resume BOLT · `q` quit (only when standing).

> **If the robot is crawling, press `u` and wait until it stands before `q`.** If the program stops during a crawl,
> SONIC tries to stand up on its own a second later. If anything looks wrong: L2 + B.

**5. Shut down**: stand the robot up (`u`), `q`, lower it onto the gantry, then Ctrl-C the camera and viewer.

Logs: every decision, with its input frames, goes to `logs/<mode>/<name>/decisions.jsonl`. SONIC's own logs:
`docker/sonic_robot.sh export-logs`.

---

## Options

* `--sidestep` also allows side-stepping through narrow gaps. `--crouch` also allows crouch-walking. Both are capped at
  0.3 m/s. Without them, BOLT may use walk, slow walk and crawl (the modes we tested with the gamepad).
* `--max-speed` (at most 0.4 m/s), `--max-seconds` (default 180), `--cam-pitch-deg` (measured head-camera tilt, default 32).
* **BOLT settings**: by default the robot uses the same settings as BOLT v7 in simulation (mode mapping, fix 1 and fix 2;
  see the main README). `--as-run` uses plain v7 instead, which is exactly what ran in our November 2026 robot tests.

Safety rules built into `bolt_run.py`:
* A new mode must win 3 decisions in a row, and the old one must have been held for 2 s.
* Modes only change while the robot is moving.
* Going into or out of a crawl goes through kneeling, 2 s each step, exactly like the gamepad.
* The speed is capped, and it drops to 0 if the camera or robot state is late by more than 0.5 s.

---

## Before a new scene: check the camera input

The model was trained on a simulated camera. Check that the real camera's input looks like the training input:
```bash
.venv_bolt/bin/python record_session.py --no-state --name scene1      # on the Jetson: record a few seconds
.venv_bolt/bin/python check_inputs.py --session logs/scene1             # compares with train_stats.json
```

---

## Files

| File | What it does |
|---|---|
| `bolt_run.py` | **Runs BOLT on the robot** (shadow / dry / live), with the safety rules above |
| `bolt_real.py` | Turns the real camera and robot state into the model's input |
| `sonic_cmd.py`, `state_sub.py` | Send commands to SONIC / read SONIC's robot state (ZMQ) |
| `mode_check.py` | Tries every mode BOLT may pick, one at a time, with the operator confirming each step |
| `record_session.py`, `check_inputs.py`, `train_stats.json` | Record the camera and check it against the training data |
| `bolt_record.py` | Records the camera with BOLT's decisions as a video |
| `latency_test.py` | Checks that the model is fast enough on this PC (one decision must take well under 0.25 s) |
| `fake_deploy.py` | A stand-in for SONIC, to test the scripts without the robot |
| `tools/` | Camera streaming and checks, the live viewer, video overlays, robot forward kinematics, a read-only motor monitor |
| `docker/` | Builds and runs SONIC in Docker, the e-stop patch, the network setup |
| `RUNBOOK.md` | The full lab runbook (more detail, debugging, temperatures) |
| `PLAN.md` | The original bring-up plan |

## Known limits

* Tested on one G1 with GEAR-SONIC, indoors. The side-step and crouch options had not been tried on the robot yet when
  this was written.
* There is no odometry: the robot goes where the operator points it; BOLT only chooses the mode.
* The real D435i sees a smaller area than the simulated training camera, so part of the model's image is empty.
