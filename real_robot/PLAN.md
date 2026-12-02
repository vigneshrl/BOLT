# Real G1 EDU: bring-up plan for the feasibility layer (model v7)

Model: `checkpoints/bolt_v7.pt` (the table-4 daylight model). It was trained ONLY on the GEAR-SONIC
controller, so the real robot must run GEAR-SONIC underneath the layer. Unitree's stock locomotion has no crawl, crouch
or side-walk modes.

The layer talks to SONIC exactly as in simulation. It sends planner commands over ZMQ (mode, movement direction,
facing, speed, height) and reads SONIC's state stream. The messages are byte-identical to NVIDIA's own test publisher
(`sonic_cmd.py --selftest`).

## Day 1 (tomorrow): bring-up, mode checks, recordings. No model in control.

| # | Step | Script | Pass criterion |
|---|------|--------|----------------|
| 0 | Scripts on the Jetson, no robot | `fake_deploy.py` + `sonic_cmd.py --demo`, `state_sub.py` | commands decoded, state at ~50 Hz |
| 1 | Model speed on the Jetson | `latency_test.py` (12 saved simulator decisions in `samples/`) | median < 150 ms, p90 < 250 ms (server GPU: 79 / 117 ms) |
| 2 | SONIC bring-up on the gantry | `gear_sonic_deploy`: `just run g1_deploy_onnx_ref enP8p1s0 policy/release/model_decoder.onnx reference/example/ --obs-config policy/release/observation_config.yaml --encoder-file policy/release/model_encoder.onnx --planner-file planner/target_vel/V2/planner_sonic.onnx --input-type zmq_manager --output-type zmq --enable-csv-logs` | robot stands; keyboard/gamepad walk works first |
| 3 | Every command the layer can pick | `mode_check.py --phase gantry`, then `--phase floor` (harness), then `--phase low` (harness + mat) | each step marked clean; the **staged stand-up** from both crawls comes back upright |
| 4 | Camera + state recordings (operator drives, layer only records) | `record_session.py --name ...` while standing, walking a lane, in front of the test obstacles | frames + state saved |
| 5 | Input check against training | `check_inputs.py --session logs/<name>` | no quantity "OUTSIDE TRAINING RANGE" (see risks) |

Only the moves that pass step 3 may be offered to the model later. Remove the others from the menu.

## Day 2+: shadow, then closed loop

6. **Shadow mode.** The layer runs on live data and logs its choices without sending them. The operator drives with
   the gamepad past the real obstacles. Check that the picks are sensible: walk on open floor, crouch or crawl only
   under low obstacles, side-walk only at narrow gaps. *Script not written yet*: it needs the camera and pose decisions
   below.
7. **Closed loop on easy scenes**, with the harness and an operator on the e-stop: open floor, then a padded overhang
   bar at an adjustable height (as in the clearance sweep: 1.30 → 0.90 m, then crawl heights), a gap between
   panels, a wet tile.
8. **The actual scenes.**

## What else you need (hardware / setup)

- **Gantry + harness, and an e-stop operator for every run.** Use the Unitree remote's damping (L2+B or your
  firmware's equivalent) and practise it before step 2. Use a gym mat for all crawl tests.
- **GEAR-SONIC deployment built on the Jetson** (`gear_sonic_deploy/deploy.sh`; TensorRT; models from
  `download_from_hf.py`). The interface name `enP8p1s0` is the Orin's Ethernet to the robot.
- **Python on the Jetson:** `pyzmq`, `msgpack`, `numpy`, `opencv-python`, `pyrealsense2`, plus the model stack (`torch`,
  `timm` ≥ 1.0.27 for `vit_small_patch16_dinov3`). Copy across:
  - the model checkpoint (129 MB);
  - the DINOv3 weights: `~/.cache/huggingface/hub/models--timm--vit_small_patch16_dinov3.lvd1689m` (83 MB). The
    checkpoint does not contain the backbone;
  - `Scripts/scripts/{gen3,gen4,gen5,gen5b,xembody,common,gen}` (imported by `model_server`).
- **A pose source for closed loop (missing).** The layer's depth memory and path following need x, y, yaw at
  10+ Hz. The standard G1 EDU answer is **FAST-LIO2 on the Livox MID-360**. Straight-lane tests can run without it:
  SONIC's planner keeps the heading from its IMU, and the lane is +x of its frame. The depth memory still needs
  forward progress, which comes from the next item.
- **Base linear velocity (missing).** It's in the model's body-history input (`prop_base` cols 0-2) and the decision
  state. SONIC's state stream doesn't provide it, so it has to come from lidar odometry (preferred) or a
  leg-kinematics estimator.
- **Joint torques (missing).** These are in the model's joint input. Subscribe to Unitree `rt/lowstate`
  (`tau_est`) in parallel to SONIC's stream.

## Known risks: check these before any closed-loop run

1. **Camera mismatch (biggest risk).** Training used a D435i **27° down** on the torso at (0.01, 0.01, 0.44) m with a
   square **82° FOV** image (`common/camera_mount.py` `g1_head_php`). The stock G1 D435i mount (`d435_joint`) is about
   **48° down**, and the D435i colour FOV is about 69 × 42°.
   - `record_session.py` measures the real pitch; `check_inputs.py` flags the gap.
   - Options: a 3D-printed bracket at 27°, plus a wider-FOV camera or depth-only fill. Or collect a new simulator
     batch with the real camera's mount and FOV and fine-tune (about one day).
   - This is the same kind of input shift that made the model crawl everywhere in simulation (11-15).
2. **Jetson speed.** The Jetson also runs SONIC's TensorRT policy. If step 1 is too slow, run the model on a tethered
   GPU laptop (the layer only needs ZMQ to the robot) or reduce the ensemble size.
3. **Staged stand-up on hardware.** Simulation needs about 4 s to stand up from a crawl; the real robot may need
   longer or may tip. Step 3 measures it. The layer's timings (stop 3 s, idle up to 5 s) are in
   `bolt_method.STAGE_UP5`.
4. **Command history.** v7 ignores the commanded-command channels (`--drop-cmd`), so real steering differences don't
   matter there. The other inputs (tilt, gyro, images) are covered by `check_inputs.py`.
5. **Hands.** The simulated robot had 43 joints (29 + 2 × 7 hand joints). Without Dex3 hands, the hand channels must be
   filled with the simulator's default hand pose.

## Files

| File | What it does | Tested here |
|------|--------------|-------------|
| `sonic_cmd.py` | layer command → SONIC planner message; mode whitelist, real-robot speed caps, 20 Hz heartbeat, 1 s watchdog → idle, idle + stop on exit | byte-identical to the release test publisher; loopback with `fake_deploy.py` |
| `state_sub.py` | SONIC `g1_debug` stream → 2 s / 50 Hz buffer (gravity in body frame, gyro, q, dq); `--out` records | synthetic message + loopback at 49.7 msg/s |
| `mode_check.py` | operator-confirmed step-through of every layer command + staged stand-up; jsonl verdicts + npz state per step | logic only (needs the robot) |
| `record_session.py` | D435i RGB-D + SONIC state chunks, intrinsics, measured camera pitch | needs a camera |
| `check_inputs.py` | real recording vs training input statistics (`train_stats.json`, from 600 v7 training moments) | training stats computed |
| `latency_test.py` | time per model decision on saved requests | server GPU: median 79 ms, p90 117 ms |
| `fake_deploy.py` | stand-in for the SONIC deployment (ZMQ in / out) | yes |
