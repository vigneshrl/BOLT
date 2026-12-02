"""Train BOLT, or evaluate a trained model offline. All arguments are passed to bolt/train/trainer.py.

    bash bolt/train/run_v7_training.sh                                   # the full v7 recipe (manifest + gate, backup, train)
    python train.py --out <dir> --manifest data/gen_train/gen5b/manifest_g1s_v7.jsonl \
        --y-backup data/gen_train/gen5b/backup_v7 --gen4-ckpt data/gen_train/gen4/full/f_none/ckpt/xfeas_gen4_ens.pt \
        --time-ratio 1.5 --drop-cmd                                      # the v7 training step alone
    python train.py --eval-only --ckpt checkpoints/bolt_v7.pt --eval-split val
"""

import runpy
import sys

import bolt  # noqa: F401  (puts every BOLT code folder on sys.path)

sys.argv[0] = "trainer.py"
runpy.run_module("trainer", run_name="__main__", alter_sys=True)
