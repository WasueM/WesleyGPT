#!/bin/bash
# Wesley wrote this
# One Qwen3.5 A/B arm on the PC: a d12 pretrained from scratch with one piece switched on, then CORE on the full
# bundle. Everything else is his d12 run (~/mine-d12/train.sh): same data in the same order, 3096 steps of 524,288
# tokens, same learning rates and weight decay, same eval tokens. So d12's own numbers are the baseline:
# val bpb 0.8275 and CORE 0.1752, at 21.8k tok/s and 8,561 MiB peak.
# Running it again carries on: a finished step is skipped and training resumes from its newest complete checkpoint.
#     bash research/qwen/pc/run.sh gate|deltanet|mtp|swiglu-set        the real run
#     bash research/qwen/pc/run.sh <arm> test                          a few CPU steps of a tiny model, into smoke-<arm>
set -euo pipefail
# research.run re-execs python without -u, so without this the step lines sit in a buffer for an hour
export PATH=$HOME/.local/bin:$PATH PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR=$HOME/.cache/nanochat-mine
ARM=${1:?which arm: gate, deltanet, mtp or swiglu-set}
DBS=4  # d12's own: 8.6 of 12 GB
case $ARM in
  gate)       SWITCHES="--attn-gate"; HOURS=23 ;;
  # at 4 rows the DeltaNet layers' chunk states passed 12 GB and spilled 5.8 GB into shared memory: 3.8k tok/s, a 115 h run
  deltanet)   SWITCHES="--layer-pattern DDDA"; DBS=2; HOURS=23 ;;
  # a second 65,536-wide logits tensor beside the first: d12 itself needs 1.9 GB per 2 rows, so 4 rows would pass 12 GB
  mtp)        SWITCHES="--mtp-weight 0.3"; DBS=2; HOURS=26 ;;
  swiglu-set) SWITCHES="--swiglu --zero-centred-norm --rope-fraction 0.25 --n-kv-head 2"; HOURS=21 ;;
  *) echo "unknown arm '$ARM': use gate, deltanet, mtp or swiglu-set"; exit 2 ;;
esac
TAG=d12-$ARM CORE=-1 STEPS=3096
SIZE="--depth 12 --device-batch-size $DBS --num-iterations $STEPS --save-every 500 --eval-every 250 --eval-tokens 10485760"
if [ "${2:-real}" = test ]; then
  TAG=smoke-$ARM CORE=20 STEPS=4
  export CUDA_VISIBLE_DEVICES=""
  SIZE="--device-type cpu --depth 2 --head-dim 32 --max-seq-len 512 --device-batch-size 2 --total-batch-size 2048 --num-iterations $STEPS --save-every 2 --eval-every 2 --eval-tokens 4096"
  EVAL_DEVICE="--device-type cpu"
fi
OUT=$HOME/.cache/nanochat-mine-research/qwen
CK=$OUT/base_checkpoints/$TAG
LOG=$OUT/logs/$TAG.log
R=".venv/bin/python -u -m research.run qwen"
say() { echo "=== $(date '+%F %T') $*"; }
cd ~/research
mkdir -p "$OUT/logs" "$OUT/evals"

complete() {  # step numbers of whole checkpoints, newest first: a torch.save cut short has no zip directory at its end
  for meta in $(ls -r "$CK"/meta_*.json 2>/dev/null); do
    local s; s=$(basename "$meta" .json); s=${s#meta_}
    .venv/bin/python -c "import sys, zipfile; [zipfile.ZipFile(f) for f in sys.argv[1:]]" "$CK/model_$s.pt" "$CK/optim_${s}_rank0.pt" 2>/dev/null && echo $((10#$s))
  done
}
prune() {  # keep only the newest whole checkpoint: one is 3.3 GB, and seven per arm would eat the C: cushion
  while sleep 300; do
    local newest; newest=$(complete | sed -n 1p)
    [ -n "$newest" ] || continue
    for meta in "$CK"/meta_*.json; do
      local s; s=$(basename "$meta" .json); s=${s#meta_}
      if (( 10#$s < newest )); then rm -f "$CK/model_$s.pt" "$CK/optim_${s}_rank0.pt" "$meta"; fi
    done
  done
}

# sed and a string match read all of complete's output: head or grep -q would cut it off, and pipefail would end the script
if [[ " $(complete | tr '\n' ' ') " != *" $STEPS "* ]]; then
  RESUME=$(complete | sed -n 1p); RESUME=${RESUME:--1}
  say "train $TAG (~$HOURS h for the real run, then ~8 h of CORE), resume from step $RESUME" | tee -a "$LOG"
  prune & PRUNER=$!
  trap 'kill $PRUNER 2>/dev/null || true' EXIT  # under set -e a failing kill in the trap would make a finished arm exit 1
  # no samples: they generate through a KV cache, which the DeltaNet layers do not have; d12's samples never touched its training
  $R scripts.base_train $SIZE --window-pattern SSSL --model-tag "$TAG" --resume-from-step "$RESUME" \
    --sample-every -1 --core-metric-every -1 $SWITCHES 2>&1 | tee -a "$LOG"
  kill $PRUNER 2>/dev/null || true
fi

CORE_LOG=$OUT/evals/core-$TAG.log
if [ ! -f "$CORE_LOG" ]; then
  say "CORE $TAG"
  $R scripts.base_eval --model-tag "$TAG" --eval core --max-per-task $CORE ${EVAL_DEVICE:-} 2>&1 | tee "$CORE_LOG.part"
  mv "$CORE_LOG.part" "$CORE_LOG"
fi

last() { grep -E "$1" "$2" | tail -n 1; }
BPB=$(last "Validation bpb" "$LOG" | sed 's/.*Validation bpb: //')
STEP=$(last "Validation bpb" "$LOG" | sed 's/^Step 0*\([0-9]*\) .*/\1/')
TOKS=$(grep -E "^step [0-9]+" "$LOG" | tail -n 100 | sed 's/.*tok\/sec: \([0-9,]*\).*/\1/' | tr -d , | awk '{ s += $1 } END { if (NR) printf "%d", s / NR }')
PEAK=$(last "Peak memory usage" "$LOG" | sed 's/.*: //')
PARAMS=$(last "^total  " "$LOG" | sed 's/.*: //')
MATRICES=$(last "^transformer_matrices" "$LOG" | sed 's/.*: //')
echo "RESULT qwen-$ARM ($SWITCHES, device batch $DBS, est ~$HOURS h training + ~8 h CORE, as d12 took on 2026-12-22): val bpb $BPB at step $STEP (d12: 0.8275)"
echo "RESULT qwen-$ARM CORE $(last "CORE metric" "$CORE_LOG" | sed 's/.*: //') (d12: 0.1752); per task in $CORE_LOG"
echo "RESULT qwen-$ARM ${TOKS:-?} tok/s over the last 100 steps (d12: 21,824); peak memory ${PEAK:-?} (d12: 8561 MiB); params ${PARAMS:-?}, of them in block matrices ${MATRICES:-?} (d12: 487.6M, 84.9M)"
echo "RESULT qwen-$ARM checkpoint $CK, training log $LOG"
say "done"
