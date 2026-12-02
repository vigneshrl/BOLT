# [BOLT](https://autonavbot.github.io/BOLT/)

**BOLT helps a robot use the skills its controller already has.**

Many robot controllers can do more than walk. They can also crouch, crawl or side-step. But a navigation system only sends
a speed and a direction, so these extra skills are never used. BOLT looks at the robot's camera and, four times a second,
picks the right skill for the scene. It does not change or retrain the controller.

<p align="center"><img src="docs/media/rescue.gif" width="560"></p>
<p align="center"><em>A Unitree G1 with the GEAR-SONIC controller. BOLT picks "crawl" to get under the pallets and reach the
people. It got there in 5 of 5 trials.</em></p>

**Run it on a real robot:** [real_robot/README.md](real_robot/README.md) (Unitree G1 + GEAR-SONIC, the code we used on
the real robot) · [ros2/README.md](ros2/README.md) (a ROS 2 node).

---
<!-- ---

<!-- ## How it works

<p align="center"><img src="docs/media/modes.jpg" width="640"></p>

1. **The skills** are the controller's own commands, for example walk, crouch, crawl and side-step.
2. **A short self-test** tries the controller's commands and measures what each one really does: how low the body gets,
   how fast it moves, and whether the robot falls.
3. **A neural network** looks at the camera image and predicts, for every skill, what will happen in the next 1.5 seconds:
   will the robot fall, get stuck, hit something, or reach the goal?
4. **BOLT sends the skill that is most likely to reach the goal without falling.** It does this every 0.25 seconds.

--- --> 

<!-- ## Results

**Same scene, three different controllers.** On their own, none of them gets under the overhang. With BOLT, all three do.
The controllers are never retrained.

<p align="center"><img src="docs/media/controllers.gif" width="640"></p>

**The overhang gets lower and lower.** BOLT crawls under every height, down to 0.65 m.

<p align="center"><img src="docs/media/overhang_sweep.gif" width="560"></p>

**On a real robot.** A real Unitree G1 with GEAR-SONIC and BOLT: crawling under tables (also with the lights off) and
side-stepping through a narrow gap.

<p align="center"><img src="docs/media/real_robot.gif" width="520"></p>

--- -->

## Quick start

```bash
git lfs install                          # once; the model file is stored with Git LFS
git clone https://github.com/vigneshrl/BOLT.git && cd BOLT
pip install -e .                         # in a Python environment with PyTorch
source env.sh                            # first edit the paths at the top of env.sh (see Setup)

python evaluate.py model --ckpt checkpoints/bolt_v7.pt --device cpu   # check the model, no simulator needed
python evaluate.py school demo sonic bolt 1 HW1                       # one run in Isaac Sim
```

---

## Setup

You need:

* **Isaac Sim 5.1** for the simulation.
* **A Python environment with PyTorch** for the BOLT model.
* **A second Python environment with `onnxruntime`** for the SONIC, PHP and GR00T controllers.

Then:

1. **Paths.** Open `env.sh` and set the paths for your machine: `ISAACSIM_PYTHON`, `BOLT_PY`, `GR00T_PY`.
   Run `source env.sh` in every new terminal.
2. **Controllers.** Run `bash third_party/setup.sh`. It downloads the released controllers (AMO, GEAR-SONIC, ReLIC, PHP,
   GR00T and others). Then unpack the BOLT extras (robot models) into `third_party/`. *(Download link: coming soon.)*
3. **Scene.** Put the Abandoned School asset pack in `third_party/scene_assets/`. If it is somewhere else, run
   `$ISAACSIM_PYTHON tools/relink_school_usd.py --pack /path/to/Collected_Abandoned_school_showcase`.
4. **Data.** Download `data/` *(link: coming soon)*. Then run `python tools/relocate_data_paths.py --apply`, which fixes the
   file paths inside the data for your machine.

The model file `checkpoints/bolt_v7.pt` comes with the repo. More about it: [checkpoints/README.md](checkpoints/README.md).

---

## Run

```bash
python evaluate.py school <name> <robot> bolt <trials> <scene>
```

* `<robot>`: `sonic` (G1 + GEAR-SONIC), `amo` (G1 + AMO) or `spot` (Spot + ReLIC).
* Use `stock` instead of `bolt` to run the controller without BOLT.
* `<scene>`: `HW1` (narrow hallway, side-step), `D1g` (low door, crouch), `SC2A_O1` (school doorway), `SC2A` (full school
  course).
* Other courses: `python evaluate.py gym ...` and `python evaluate.py terrain ...` (run `python evaluate.py` to see how).

Results are written to `data/gen5_closed/`: one line per run in `course/<name>/runs_<robot>.jsonl`, and videos in `videos/`.

---

## Train

```bash
bash bolt/train/run_v7_training.sh       # trains the model the same way as bolt_v7.pt
```

To collect new training data in Isaac Sim, see `bolt/data_collection/` and [docs/CODEBASE.md](docs/CODEBASE.md).

---

## Code

```
train.py  evaluate.py  collect.py  probe.py   start here
bolt/model/          the network and the list of skills
bolt/closed_loop/    runs BOLT in the simulator
bolt/train/          training
bolt/data_collection/ making training data
bolt/sim/            robots and controllers in Isaac Sim
bolt/scenes/         the test scenes
checkpoints/         the trained model
```

A full guide to every folder and file: [docs/CODEBASE.md](docs/CODEBASE.md).

---

## Common problems

| Problem | Fix |
|---|---|
| `checkpoints/bolt_v7.pt` is a tiny text file | run `git lfs install && git lfs pull` |
| `No module named 'bolt'` | run `pip install -e .` or `source env.sh` |
| a controller file is missing | run `bash third_party/setup.sh` |
| the school scene is empty | the scene pack is missing; see Setup, step 3 |
| an error with a path like `/p/...` | run `python tools/relocate_data_paths.py --apply` |

---

## 🙏 Acknowledgements

### Institutional & Compute Support
This research was supported by the **NVIDIA Academic Grant Program** using four **RTX PRO 6000 Blackwell GPUs**, which enabled us to perform experiments in **NVIDIA Isaac Sim 5.1** at full scale. We also thank the **University of Virginia** for providing the computational resources, research facilities, and experimental space for this work.

### Open-Source Controllers, Simulators & Baselines
We thank the authors of the following open-source repositories and SOTA methods for releasing their codebases, which allowed BOLT to run on top of existing controllers unmodified:

* **Controllers & Policies:**
  * **[AMO](https://github.com/OpenTeleVision/AMO)** — Adaptive Motion Optimization for Humanoid Whole-Body Control
  * **[GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC)** & **[GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)** — Whole-body humanoid control frameworks
  * **[PHP](https://github.com/amazon-far/php_parkour)** — Perceptive Humanoid Parkour
  * **[ReLIC](https://github.com/rai-opensource/relic)** — Reinforcement Learning for Interlimb Coordination
  * **URMA** & the **Isaac Lab G1 Velocity Policy**
* **Simulation:**
  * **[Pegasus Simulator](https://github.com/PegasusSimulator/PegasusSimulator)** — Multi-rotor simulation framework in Isaac Sim
* **Baselines:**
  * **[VAMOS](https://github.com/vamos-vla/vamos)** — Vision-language-action navigation baseline
  * **EVORA** (built on **[mppi_numba](https://github.com/mit-acl/mppi_numba)**) — Sampling-based planning baseline

> **Note on Licensing:** All third-party controllers, policies, and baselines are used unmodified and remain subject to their original licenses (e.g., Apache-2.0, MIT, BSD-3-Clause, and NVIDIA Open Model License). Please refer to each linked repository for specific terms.

