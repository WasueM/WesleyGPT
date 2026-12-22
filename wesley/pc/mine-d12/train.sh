#!/bin/bash
# Wesley wrote this
# The real d12 pretraining run of the hand-typed nanochat. run.ps1 calls it; "test" does a tiny run instead.
# CORE is off during training: on this 12 GB card its eval left memory reserved and every later step spilled into slow
# shared RAM (24 s -> 340 s per step). Run scripts.base_eval after training instead.
# Continues from the newest complete checkpoint, so running it again after a crash or reboot loses at most 500 steps.
cd ~/mine-d12/code || exit 1
export NANOCHAT_BASE_DIR=$HOME/.cache/nanochat-mine PYTHONPATH=. PYTORCH_ALLOC_CONF=expandable_segments:True
TAG=d12; SIZE="--save-every 500 --eval-every 250 --eval-tokens 10485760 --sample-every 500 --core-metric-every -1"
if [ "$1" = test ]; then
  TAG=suptest; SIZE="--num-iterations 4 --total-batch-size 32768 --save-every 2 --eval-every -1 --sample-every -1 --core-metric-every -1"
fi
CKPT=$NANOCHAT_BASE_DIR/base_checkpoints/$TAG
RESUME=-1
for meta in $(ls -r "$CKPT"/meta_*.json 2>/dev/null); do
  s=$(basename "$meta" .json); s=${s#meta_}
  if [ -s "$CKPT/model_$s.pt" ] && [ -s "$CKPT/optim_${s}_rank0.pt" ]; then RESUME=$((10#$s)); break; fi
done
echo "=== $(date) starting $TAG, resume from step $RESUME"
exec .venv/bin/python -u -m scripts.base_train --depth 12 --window-pattern SSSL --device-batch-size 4 \
  --model-tag $TAG --resume-from-step $RESUME $SIZE
