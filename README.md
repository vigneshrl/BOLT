# BOLT

**A learned feasibility layer for off-the-shelf locomotion controllers.**

<<<<<<< HEAD
A robot already has a walking controller (AMO, ReLIC, SONIC, ...). BOLT does not change or retrain it. Every 0.25 s, BOLT
looks at the robot's head camera and picks which of the controller's **own commands** to send: walk normally, slow down,
crouch or crawl, sidestep, stand back up. A neural network (the **feasibility model**) predicts what each command would lead
to over the next 1.5 s (fall, stall, hitting something, reaching the goal). Simple geometric rules decide **when** to switch
to a crouch or sidestep and how to stand back up; the model decides **which** of the controller's commands to use.

| G1 + AMO, stock commands | G1 + AMO + BOLT | Spot + ReLIC + BOLT |
|:---:|:---:|:---:|
| <img src="docs/media/g1_amo_stock_overhang.gif" width="270"> | <img src="docs/media/g1_amo_BOLT_overhang.gif" width="270"> | <img src="docs/media/spot_BOLT_overhang.gif" width="270"> |
=======
A robot already has a walking controller (AMO, ReLIC, GEAR-SONIC, ...). BOLT does not change or retrain it. Every 0.25 s,
BOLT looks at the robot's head camera and picks which of the controller's **own commands** to send: walk, slow down, crouch,
crawl, side-step, stand back up. A neural network (the **feasibility model**) predicts what each command would lead to over
the next 1.5 s (fall, stall, hitting something, reaching the goal), and BOLT sends the best one. There are no hand-written
rules for when to crouch or stand up: the model makes every choice.

| G1 + AMO, stock commands | G1 + AMO + BOLT | Spot + ReLIC + BOLT |
|:---:|:---:|:---:|
| <img src="docs/media/g1_amo_stock_overhang.gif" width="270"> | <img src="docs/media/g1_amo_bolt_overhang.gif" width="270"> | <img src="docs/media/spot_bolt_overhang.gif" width="270"> |
>>>>>>> af202c2 (BOLT v7: model only + gap fix + side-step-state fix; rename XFeas -> BOLT)
| walks into the 1.10 m lintel: **stuck** | crouches under it: **reaches the goal** | lowers its body under it: **reaches the goal** |

*Clips from an earlier BOLT model (Oct 2026). Night, headlight only, no map, goal given relative to the robot, success =
within 0.5 m with no fall. G1 clips at 3× speed, Spot at 1.5×.*

New to the code? Read **[docs/CODEBASE.md](docs/CODEBASE.md)**: what every folder and file does.

---

## Quick start

```bash
git lfs install                     # once: the model weights are stored with Git LFS
<<<<<<< HEAD
git clone <this repo> && cd BOLT
=======
git clone <this repo> && cd <repo>
>>>>>>> af202c2 (BOLT v7: model only + gap fix + side-step-state fix; rename XFeas -> BOLT)
pip install -e .                    # in your PyTorch environment
# edit the paths at the top of env.sh for your machine (see "Setup"), then:
source env.sh
bash third_party/setup.sh           # fetch the released controllers
# download data/ and the extras (see "Data"), then:
python tools/relocate_data_paths.py --apply

python evaluate.py model --ckpt checkpoints/bolt_v7.pt --device cpu      # offline check, no simulator
python evaluate.py school demo sonic bolt 1 HW1                          # one episode in Isaac Sim (G1 + SONIC)
```

---

## How it works

```
 head camera (depth) ─► perception ─► clearance map + body state ──────────┐
 controller spec ─► candidate commands (the controller's own command grid) ─┼─► BOLT network ─► best command
 controller self-test ─► what each command measurably does ─────────────────┘   (every 0.25 s)      │
                                                                                                     ▼
                                                             off-the-shelf controller ─► robot (Isaac Sim)
```

1. **Candidates are the controller's own commands**: a grid over its speed, body height, pitch and lateral ranges (or its
   discrete modes, e.g. GEAR-SONIC's walk / crouch / hand-crawl / elbow-crawl), plus "keep the current command" and "stock".
2. **Each command is described by measurement, not by name.** A short **self-test** runs on every controller and records
   what each command physically does (height reached, speed, tilt, falls, how safe switching is at speed).
3. **The network scores every candidate** for "hold this for 1.5 s": fall, stall and contact risk, progress and success.
   Five ensemble heads give an uncertainty; the score is `mean − κ·std − λ·P(fall)`, so BOLT is cautious when unsure.
<<<<<<< HEAD
4. **Rules decide when, the model decides what.** From the head-camera points, the skill rules
   (`BOLT/closed_loop/skill_rules.py`) detect overhangs and narrow gaps ahead and decide when to switch skill
   (walk / crouch-crawl / sidestep) and how to stand back up (stop low, then rise in place). The model picks the move.
   Every rule threshold is a margin of the robot's self-test measurements, not tuned on test scenes.
5. **Steering is never learned**: the same path follower steers every method, so results compare only the command choice.
6. **Training data is side by side**: the simulator state is saved at a moment before an obstacle and replayed with
   different commands, so the real outcome of every option from the same state is known.
=======
   The highest score is sent: the model alone decides what to do and when.
4. **Steering is never learned**: the same path follower steers every method, so results compare only the command choice.
5. **Training data is side by side**: the simulator state is saved at a moment before an obstacle and replayed with
   different commands, so the real outcome of every option from the same state is known. Labels get a one-step backup
   (how well the best follow-up did from where a command led).

**The current release, BOLT v7** (arm `bolt`, checkpoint `checkpoints/bolt_v7.pt`), runs with:

| Setting | What it does |
|---|---|
| model only | no timing or stand-up rules |
| mode mapping (`XF_G5_CUR_MAP=1`) | a command in force that was never a "current command" in training is described as the closest one that was |
| fix 1: gap measurement (`BOLT_GAP_FIX=1`, `bolt/model/gap_measure.py`) | the width of a narrow passage is measured correctly: pixel holes, solid far walls and door frames at slightly different depths no longer read as gaps |
| fix 2: side-step state (`BOLT_SIDESTEP_STATE=1`, in `bolt/closed_loop/model_server.py`) | while a side-step is in force, the model is told so and is offered stock / this side-step / the other one / crouch, instead of losing the side-step at the next decision |

The `bolt` arm of every launcher sets all four.
>>>>>>> af202c2 (BOLT v7: model only + gap fix + side-step-state fix; rename XFeas -> BOLT)

**Robots and controllers** (all used as released, never retrained):

| Robot | Controllers | Notes |
|---|---|---|
| Unitree G1 | GEAR-SONIC (`g1s`), AMO (`g1c`), GR00T-WBC (`g1g`), Isaac Lab policy (`g1l`), URMA (`g1u`), PHP (`g1p`) | |
| Boston Dynamics Spot | ReLIC (`spotp`), Isaac Sim flat-terrain policy (`spotf`) | `spotf` held out of training |
| Clearpath Jackal, Iris drone | one controller each | |

Training also uses *look-alike* variants of these controllers (same name and spec, different behaviour), which force the
model to rely on the self-test rather than on names.

---

## Repository layout

```
<<<<<<< HEAD
BOLT/
├── train.py  evaluate.py  collect.py  probe.py     ← the four entry points (start here)
├── env.sh                    machine paths (Isaac Sim, Python environments, third-party code)
├── BOLT/                    the code (a Python package)
│   ├── model/                the network, candidate commands, command descriptors, controller registry
│   ├── data_collection/      side-by-side data collection in Isaac Sim, controller self-test, job queue
│   ├── train/                datasets, labels, training
│   ├── closed_loop/          running BOLT in full episodes, model server, evaluation scenes and launchers
=======
├── train.py  evaluate.py  collect.py  probe.py     ← the four entry points (start here)
├── env.sh                    machine paths (Isaac Sim, Python environments, third-party code)
├── checkpoints/              trained weights (Git LFS): bolt_v7.pt
├── bolt/                     the code (a Python package)
│   ├── model/                the network, candidate commands, descriptors, controller registry, gap measurement (fix 1)
│   ├── data_collection/      side-by-side data collection in Isaac Sim, controller self-test, job queue
│   ├── train/                datasets, labels, backup labels, training, the v7 training recipe
│   ├── closed_loop/          BOLT in full episodes, model server (fix 2), evaluation scenes and launchers
>>>>>>> af202c2 (BOLT v7: model only + gap fix + side-step-state fix; rename XFeas -> BOLT)
│   ├── sim/                  robots and controllers in Isaac Sim, cameras, video
│   ├── scenes/               scene and course builders (school, gym, overhangs, stairs, terrain)
│   ├── paths.py              machine paths for Python (read from env.sh variables)
│   └── _support/             earlier model generations the current code builds on (you don't need to read these)
├── baselines/                comparison methods (VAMOS, EVORA, ...) run through the same evaluation
├── tools/                    result tables, diagnostic videos, data / scene path fixes
├── assets/                   the school scene (school.usd) and course definitions
├── third_party/setup.sh      fetches the released controllers
└── docs/                     codebase guide, README media
```

<<<<<<< HEAD
Every Python file starts with `import BOLT`, which puts all code folders on the import path; modules then import each
=======
Every Python file starts with `import bolt`, which puts all code folders on the import path; modules then import each
>>>>>>> af202c2 (BOLT v7: model only + gap fix + side-step-state fix; rename XFeas -> BOLT)
other by plain name (`import feasibility_model`).

---

## Setup

### 1. Software

| What | Why |
|---|---|
| [Isaac Sim 5.1](https://docs.isaacsim.omniverse.nvidia.com/) | simulation and rendering |
| Python 3.10+ with PyTorch (CUDA), numpy, opencv, timm | training and the model server (`pip install -e .` installs the package) |
| A second Python env with `onnxruntime` | the SONIC / PHP / GR00T policy servers (`GR00T_PY`) |
| Isaac Lab 2.3 (optional) | terrain tiles only |

The simulator and the model run in **two separate processes**: Isaac Sim's Python runs the robot, your PyTorch Python runs
<<<<<<< HEAD
the network (`BOLT/closed_loop/model_server.py`), and they talk over stdin/stdout.
=======
the network (`bolt/closed_loop/model_server.py`), and they talk over stdin/stdout. The model server builds the network
with `pretrained=True` before loading the checkpoint, so its first run downloads the DINOv3-S weights through `timm` from
Hugging Face (you may need to accept the DINOv3 license there and set `HF_TOKEN`).
>>>>>>> af202c2 (BOLT v7: model only + gap fix + side-step-state fix; rename XFeas -> BOLT)

### 2. `env.sh`

Edit the defaults at the top of `env.sh`, then `source env.sh` in every new shell (the launchers source it themselves).

| Variable | Meaning |
|---|---|
| `ISAACSIM_PYTHON` | Isaac Sim's `python.sh` |
| `BOLT_PY` | your PyTorch Python |
| `GR00T_PY` | the Python with onnxruntime for the SONIC / PHP / GR00T servers |
| `ISAACLAB_PY` | Isaac Lab venv Python (terrain tiles only) |
| `BOLT_BASELINES` | where the released controllers are (default `third_party/`) |
| `BOLT_ISAAC_ASSETS` | Isaac Sim asset mirror (environments, vegetation, sky HDRs) |
| `BOLT_SCENE_ASSETS` | folder that holds `Collected_Abandoned_school_showcase` (default `third_party/scene_assets/`) |

### 3. Released controllers

```bash
bash third_party/setup.sh     # AMO, GR00T-WholeBodyControl, php_parkour, relic, mppi_numba, vamos, PegasusSimulator, GEAR-SONIC
```
Then unpack the **BOLT extras** into `third_party/`: the robot USDs we converted from each controller's own MJCF/URDF
<<<<<<< HEAD
and the VAMOS adapter. *(Download link: TBA.)*
=======
(Spot: ReLIC's `spot_with_arm.urdf` through Isaac Sim 5.1's URDF importer) and the VAMOS adapter. *(Download link: TBA.)*
>>>>>>> af202c2 (BOLT v7: model only + gap fix + side-step-state fix; rename XFeas -> BOLT)

### 4. School scene

Put (or symlink) the Abandoned School asset pack at `third_party/scene_assets/Collected_Abandoned_school_showcase`. That is
where `assets/school.usd` looks. If the pack is elsewhere, re-point the scene once:
```bash
$ISAACSIM_PYTHON tools/relink_school_usd.py --pack /path/to/Collected_Abandoned_school_showcase
```

### 5. Data

Download into `data/` *(link: TBA)*, then re-point the absolute paths stored in the data files:
```bash
python tools/relocate_data_paths.py            # dry run: shows what will change
python tools/relocate_data_paths.py --apply
```

| Path | Contents |
|---|---|
| `checkpoints/bolt_v7.pt` (in the repo, Git LFS) | **current BOLT model**; see [checkpoints/README.md](checkpoints/README.md) |
| `data/gen_v5/specs/`, `data/gen_v4/specs/` | controller specs (each controller's command interface) |
| `data/probes_v5/`, `data/probes_v4/` | controller self-test results |
| `data/gen_v5b/` | collected side-by-side training data |
<<<<<<< HEAD
| `data/gen_train/gen5b/manifest.jsonl` | training index |
| `data/gen_train/gen4/full/*/ckpt/BOLT_gen4_ens.pt` | earlier weights the network starts from |
| `checkpoints/BOLT_all_g1s_v4.pt` (in the repo, not `data/`) | **current trained BOLT** (all controllers incl. SONIC); see [checkpoints/README.md](checkpoints/README.md) |
| `data/gen_train/gen5b/runs/all/model.pt`, `g1c_ho/` | earlier model without SONIC; `g1c_ho` = trained without AMO |
=======
| `data/gen_train/gen5b/manifest_g1s_v7.jsonl`, `backup_v7/` | v7 training index and backup labels |
| `data/gen_train/gen4/full/f_none/ckpt/xfeas_gen4_ens.pt` | earlier weights the context encoder starts from |
>>>>>>> af202c2 (BOLT v7: model only + gap fix + side-step-state fix; rename XFeas -> BOLT)

---

## Usage

All commands run from the repo root after `source env.sh`. Isaac Sim jobs run on **GPU 0**.

<<<<<<< HEAD
### Train
```bash
python train.py --out data/gen_train/gen5b/runs/all \
    --gen4-ckpt data/gen_train/gen4/full/f_none/ckpt/BOLT_gen4_ens.pt
python train.py --out data/gen_train/gen5b/runs/g1c_ho --holdout-base g1c \
    --gen4-ckpt data/gen_train/gen4/full/f_g1c/ckpt/BOLT_gen4_ens.pt          # leave AMO out
python train.py --eval-only --ckpt data/gen_train/gen5b/runs/all/model.pt --eval-split val
```
Outputs: `model.pt`, `last.pt` (for resuming), `norm.json`, `train.log` in `--out`.
Training from scratch downloads the DINOv3-S vision weights through `timm` from Hugging Face (you may need to accept
the DINOv3 license there and set `HF_TOKEN`). The model server (`evaluate.py`) also fetches them once on its first run,
before loading the checkpoint's own weights over them.
* The current model (`all_g1s_v4`, with SONIC) is trained on the v4 manifest:
  `python BOLT/train/build_manifest_v4.py ...` (filters the data and runs a quality check; exit 1 = don't train), then
  `train.py --manifest data/gen_train/gen5b/manifest_g1s_v4.jsonl ...`. The whole chain (collect → manifest + check → train
  → closed-loop test) is `bash BOLT/train/run_sonic_retrain.sh`.
* `bash BOLT/train/run_training.sh` runs the earlier sequence (held-out model, evaluations, all-controllers model).

### Evaluate
```bash
python evaluate.py model --ckpt checkpoints/BOLT_all_g1s_v4.pt --device cpu   # offline check, no simulator
=======
### Evaluate
```bash
python evaluate.py model --ckpt checkpoints/bolt_v7.pt --device cpu        # offline check, no simulator
>>>>>>> af202c2 (BOLT v7: model only + gap fix + side-step-state fix; rename XFeas -> BOLT)
python evaluate.py school <job id> <amo|spot|sonic> <arm> <trials> [scene]
python evaluate.py gym    <job id> <amo|sonic> <GC2F|CC1F> <trials>         # BOLT v7
python evaluate.py terrain <spot|amo> <tile> <trial index> <out dir>          # BOLT v7
```
<<<<<<< HEAD
* Arms (`BOLT/closed_loop/run_school_cell.sh` lists them all):

  | Arm | What runs |
  |---|---|
  | `stock` | the controller's default commands |
  | **`g5sm`** | **current method**: rules decide when + stand-up, the model picks the move (model `all_g1s_v4`) |
  | `g5smP` | `g5sm` + SONIC execution helpers (`sonic_primitives.py`: turn in place, hold heading / lateral position) |
  | `g5smC`, `g5smCF` | `g5sm` with course-safe timing |
  | `g5sr` | rules pick the skill, the model ranks the commands inside it |
  | `g5sr0` | rules only, no model (ablation) |
  | `g5s` | model only, no rules (with SONIC) |
  | `g5b`, `g5bho` | earlier model without SONIC; `g5bho` trained without AMO |
* Scenes: `SC2A` full school course; `SC2A_O1` its first doorway (lintel 1.10 m), `SC2A_O1L` lintel lowered to 0.85 m,
  `SC2A_O1N` no lintel (checks BOLT doesn't crouch for nothing); `D1g` raised door (crouch), `HW1` blocked hallway
  (sidestep), `GC2F` gym course.
* `P5_GPU=1` runs a cell on GPU 1 (default GPU 0).
* Results: `data/gen5_closed/course/<job id>/runs_<robot>.jsonl` (one row per trial: `success`, `outcome`, `t_end`,
  `max_tilt_deg`, ...), videos in `data/gen5_closed/videos/`, decision logs in `data/gen5_closed/diag/<job id>/`.
* Whole school matrix: `bash BOLT/closed_loop/run_school_matrix.sh`, summary: `python tools/summarize_school_matrix.py`.

### Collect training data
```bash
python BOLT/data_collection/make_suites.py --groups a,b,c --write-jobs   # scenes + job list
python BOLT/data_collection/job_queue.py                                 # runs every job on GPU 0, audits each
python collect.py --env school --base g1c --suite data/gen_v5b/suites/school_g1c_b1.json \
    --chunk 0:4 --part school_g1c_b1_0000                                 # or one job by hand
python BOLT/train/branch_dataset.py build --root data/gen_v5b --out data/gen_train/gen5b/manifest.jsonl
=======
* **Arms**: `bolt` = **BOLT v7** (the method), `stock` = the controller's default commands. The other arms
  (`g5b`, `g5s`, `g5sm`, `g5sr`, ...) are earlier versions, kept for reference; see `bolt/closed_loop/run_school_cell.sh`.
* **School scenes**: `SC2A` full school course; `SC2A_O1` its first doorway (lintel 1.10 m), `SC2A_O1L` lintel lowered to
  0.85 m, `SC2A_O1N` no lintel; `D1g` raised door (crouch); `HW1` blocked hallway (side-step); `GC2F` gym course.
* **Results**: `data/gen5_closed/course/<job id>/runs_<robot>.jsonl` (one row per trial: `success`, `outcome`, `t_end`,
  `max_tilt_deg`, ...), videos in `data/gen5_closed/videos/`, every decision in `data/gen5_closed/diag/<job id>/`.

### Train
```bash
bash bolt/train/run_v7_training.sh                  # the v7 recipe: manifest + data-quality gate -> backup labels -> train
python train.py --out <dir> --manifest data/gen_train/gen5b/manifest_g1s_v7.jsonl --y-backup data/gen_train/gen5b/backup_v7 \
    --gen4-ckpt data/gen_train/gen4/full/f_none/ckpt/xfeas_gen4_ens.pt --time-ratio 1.5 --drop-cmd        # the training step alone
python train.py --eval-only --ckpt checkpoints/bolt_v7.pt --eval-split val
```
Outputs: `model.pt`, `last.pt` (for resuming), `norm.json`, `train.log` in `--out`. Training from scratch downloads the
DINOv3-S weights through `timm` from Hugging Face.

### Collect training data
```bash
python bolt/data_collection/make_suites.py --groups a,b,c --write-jobs   # scenes + job list
python bolt/data_collection/job_queue.py                                 # runs every job on GPU 0, audits each
python collect.py --env school --base g1c --suite data/gen_v5b/suites/school_g1c_b1.json \
    --chunk 0:4 --part school_g1c_b1_0000                                # or one job by hand
python bolt/train/branch_dataset.py build --out data/gen_train/gen5b/manifest.jsonl
>>>>>>> af202c2 (BOLT v7: model only + gap fix + side-step-state fix; rename XFeas -> BOLT)
```

### Self-test a controller
```bash
python probe.py --base g1c --ctrls g1c
```

---

## Results

<<<<<<< HEAD
Earlier model (`g5b`, trained without SONIC, model-only), school course, first doorway. Night, headlight only, 3 trials per
cell, strict 0.5 m success, no falls in any cell. Results for the current method (`g5sm`) are being collected.

| Robot + controller | Arm | Lintel 1.10 m | Lintel 0.85 m | No lintel |
|---|---|:---:|:---:|:---:|
| G1 + AMO | stock | 0/3 | – | – |
| G1 + AMO | BOLT (`g5b`) | **3/3** | **3/3** | **3/3** |
| G1 + AMO | BOLT trained without AMO (`g5bho`) | 0/3 | 0/3 | 3/3 |
| Spot + ReLIC | BOLT (`g5b`) | **3/3** | **3/3** | **3/3** |
=======
The paper's main tables were produced with BOLT models from this codebase (Table 1 with an earlier model, v5bk; the sweeps
and the controller comparison with v7). This repo ships v7 and its exact evaluation settings (arm `bolt`).
>>>>>>> af202c2 (BOLT v7: model only + gap fix + side-step-state fix; rename XFeas -> BOLT)

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `checkpoints/*.pt` is a ~130-byte text file / `invalid load key` | it's a Git LFS pointer: `git lfs install && git lfs pull` |
<<<<<<< HEAD
| `ModuleNotFoundError: No module named 'BOLT'` | `pip install -e .` in that Python, or `source env.sh` (adds the repo to `PYTHONPATH`) |
=======
| `ModuleNotFoundError: No module named 'bolt'` | `pip install -e .` in that Python, or `source env.sh` (adds the repo to `PYTHONPATH`) |
>>>>>>> af202c2 (BOLT v7: model only + gap fix + side-step-state fix; rename XFeas -> BOLT)
| a controller's files are missing | `bash third_party/setup.sh` and unpack the extras into `third_party/` |
| the school scene loads empty or grey | the asset pack is not at `third_party/scene_assets/...`: run `tools/relink_school_usd.py` |
| `FileNotFoundError` under `/p/...` or another machine's path | `python tools/relocate_data_paths.py --apply` |

---

## Acknowledgements

BOLT runs on top of released controllers, used unmodified:
[AMO](https://github.com/OpenTeleVision/AMO), [GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC),
[GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl), [PHP](https://github.com/amazon-far/php_parkour),
[ReLIC](https://github.com/rai-opensource/relic), URMA, the Isaac Lab G1 velocity policy and
[Pegasus Simulator](https://github.com/PegasusSimulator/PegasusSimulator). Baselines: [VAMOS](https://github.com/vamos-vla/vamos)
and EVORA ([mppi_numba](https://github.com/mit-acl/mppi_numba)). Each keeps its own license.
