# Checkpoints

| File | What it is |
|---|---|
| `bolt_v7.pt` | **Current BOLT model** (arm `bolt`). Trained on all controllers including GEAR-SONIC. |

**`bolt_v7.pt`** (training run `all_g1s_v7`)
* Format `xfeas_gen5_v1_g5b` (internal name), saved 2026-11-16, 129 MB, sha256
  `05f7c26a6784a17bd2528a8acb738412ad1c1b0fcf3bbec0ced3340f37e1507d`.
* Contents: the full network weights (frozen DINOv3-S vision encoder + context encoder + 5 ensemble members), the
  training config (`cfg`), the input normalisation (`norm`) and the loss history. Every weight the model uses comes from
  this file. The model server builds the network with `pretrained=True` before loading it, so its first run downloads
  the DINOv3-S weights through `timm` from Hugging Face (then overwritten by the checkpoint).
* Training data: 4,730 decision moments / 22,993 tried branches (953 validation moments), 71 % at night.
* Recipe: `bash bolt/train/run_v7_training.sh` (v7 manifest + data-quality gate, backup labels, `--time-ratio 1.5
  --drop-cmd`), context encoder initialised from the gen4 checkpoint `f_none`. Selection score
  `U = mean P(success) − 0.5·std − 0.5·P(fall)`.
* Note on held-out scenes: v7's own training data contains no school-course situations, but the gen4 checkpoint its context
  encoder starts from was trained on data that included 519 school situations (other controllers).
* Held out of training: the Isaac Sim Spot flat-terrain policy (`spotf`).
* Evaluated with: model only, mode mapping (`XF_G5_CUR_MAP=1`), fix 1 (`BOLT_GAP_FIX=1`), fix 2 (`BOLT_SIDESTEP_STATE=1`):
  the `bolt` arm of the launchers.

**Download.** Checkpoints are stored with [Git LFS](https://git-lfs.com). Run `git lfs install` once before cloning;
in an existing clone, `git lfs pull` fetches them.

**Use.**
```bash
python evaluate.py model --ckpt checkpoints/bolt_v7.pt --device cpu      # offline check
python evaluate.py school demo sonic bolt 1 HW1                          # the bolt arm uses this file by default
```
Running an episode also needs the controller specs and self-test probes in `data/` (see the main README, "Data").
