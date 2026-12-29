#!/bin/bash
# Wesley wrote this
# Arm 1 on the real d12, start to finish: SigLIP 2 features, stage 1, stage 2, CORE of d12 and of stage 2,
# then image chat SFT. A finished step is skipped, so running it again after a crash carries on.
# "test" does the same with a few hundred images and a few steps, into *-test folders, to rehearse the plumbing.
set -euo pipefail
# research.run re-execs python without -u, so without this the step lines sit in a buffer for an hour
export PATH=$HOME/.local/bin:$PATH PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR=$HOME/.cache/nanochat-mine
V=$HOME/.cache/nanochat-mine-research/vision
D12=$NANOCHAT_BASE_DIR/base_checkpoints/d12
# S1/S2/SFT and RUN (a tag suffix) can be set from outside: the once-only rerun is S1=60 S2=130 SFT=320 RUN=-1pass
LIMIT=25000 SHARD=1024 S1=${S1:-200} S2=${S2:-600} SFT=${SFT:-800} CORE=-1 T="" RUN=${RUN:-}
if [ "${1:-real}" = test ]; then LIMIT=300 SHARD=128 S1=4 S2=4 SFT=4 CORE=20 T=-test; fi
F=$V/vision_features$T
# 32 rows of 2048 tokens per step either way. Training the GPT too (stage 2, SFT) needs its optimizer state on the
# card, and 4 rows at once then filled all 12 GB: WSL spills into system RAM and a step takes many minutes, silently.
FROZEN="--device-batch-size 4 --grad-accum 8"
TRAIN="--device-batch-size 2 --grad-accum 16"
R=".venv/bin/python -u -m research.run vision"
say() { echo "=== $(date '+%F %T') $*"; }
cd ~/research
mkdir -p "$V/evals$T"

for c in localized_narratives "sharegpt4v(coco)" vqav2 LLaVA_Instruct_150K; do
  [ -f "$F/$c/.done" ] && continue
  # streamed from Hugging Face: a home-network DNS blip outlasted the hub's own retries on 2026-12-22, so try again
  for try in 1 2 3 4 5; do
    say "features $c (try $try)"
    rm -rf "$F/$c"
    if $R scripts.vision_features --config "$c" --limit $LIMIT --shard-size $SHARD --out "$F/$c"; then touch "$F/$c/.done"; break; fi
    sleep 60
  done
  [ -f "$F/$c/.done" ] || { say "features $c failed 5 times"; exit 1; }
done
CAPTIONS=("$F/localized_narratives" "$F/sharegpt4v(coco)")

if [ ! -f "$V/vision_checkpoints/d12-stage1$T$RUN/projector.pt" ]; then
  say "stage 1: projector only"
  $R scripts.vision_train --checkpoint-dir "$D12" --features "${CAPTIONS[@]}" --num-iterations $S1 $FROZEN --tag d12-stage1$T$RUN
fi

if ! ls "$V/base_checkpoints/d12-vision$T$RUN"/model_*.pt >/dev/null 2>&1; then
  say "stage 2: projector and GPT, half the rows text"
  $R scripts.vision_train --checkpoint-dir "$D12" --features "${CAPTIONS[@]}" --train-llm 1 \
    --projector "$V/vision_checkpoints/d12-stage1$T$RUN/projector.pt" --num-iterations $S2 $TRAIN --tag d12-vision$T$RUN
fi

core() {  # $1 name, then the command; the log is kept only when the eval finished
  local out="$V/evals$T/core-$1.log"; [ -f "$out" ] && return
  say "CORE $1"; shift
  "$@" --eval core --max-per-task $CORE 2>&1 | tee "$out.part"; mv "$out.part" "$out"
}
core d12 bash -c 'cd ~/mine-d12/code && exec .venv/bin/python -u -m scripts.base_eval --model-tag d12 "$@"' _
core d12-vision$T$RUN $R scripts.base_eval --model-tag d12-vision$T$RUN

if ! ls "$V/chatsft_checkpoints/d12-vision$T$RUN"/model_*.pt >/dev/null 2>&1; then
  say "chat SFT: questions about images, half the rows text chat"
  $R scripts.vision_train --mode chat --checkpoint-dir "$V/base_checkpoints/d12-vision$T$RUN" \
    --features "$F/vqav2" "$F/LLaVA_Instruct_150K" --num-iterations $SFT $TRAIN --tag d12-vision$T$RUN
fi
say "all done"
