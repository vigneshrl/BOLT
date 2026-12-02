#!/bin/bash
# Train the current BOLT model (v7) the way it was trained: raw branch manifest -> v7 manifest + data-quality gate ->
# Bellman-style backup labels -> train (time-ratio 1.5, drop-cmd, from the gen4 context encoder). GPU 0. QA FAIL -> no training.
# usage: bash bolt/train/run_v7_training.sh [out dir]        (default data/gen_train/gen5b/runs/all_g1s_v7)
source "$(dirname "$(readlink -f "$0")")/../../env.sh"; cd "$BOLT_ROOT"; export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
G=data/gen_train/gen5b; M=$G/manifest_g1s_v7.jsonl; BK=$G/backup_v7; O=${1:-$G/runs/all_g1s_v7}
log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
$BOLT_PY bolt/train/branch_dataset.py build --out $M.raw || { log "build FAIL"; exit 1; }
$BOLT_PY bolt/train/build_manifest_v7.py $M.raw $M > $M.qa.txt 2>&1 || { log "QA FAIL -> no training: $(grep '"qa"' $M.qa.txt)"; exit 1; }
log "QA PASS"
$BOLT_PY bolt/train/backup_labels.py --manifest $M --out $BK > $G/backup_v7.log 2>&1 || { log "backup FAIL"; exit 1; }
mkdir -p $O; n=0
while [ ! -f $O/model.pt ] && [ $n -lt 4 ]; do n=$((n+1)); log "train launch $n"
  $BOLT_PY bolt/train/trainer.py --out $O --manifest $M --y-backup $BK --gen4-ckpt data/gen_train/gen4/full/f_none/ckpt/xfeas_gen4_ens.pt \
      --time-ratio 1.5 --drop-cmd --workers 8 >> $O/train.log 2>&1
  [ -f $O/model.pt ] || sleep 30; done
[ -f $O/model.pt ] && log "DONE $O/model.pt" || { log "GAVE UP training"; exit 1; }
