#!/bin/bash
# Wesley wrote this
# Audio arm A on the d12 that already sees, start to finish: Whisper features, stage 1 (ears only), its WER,
# stage 2 (ears and GPT, mixed with image and text chat), its WER. A finished step is skipped, so running it
# again after a crash carries on. "test" does the same with a few dozen clips and two steps, into *-test folders.
# DEVICE=cpu runs it all on the processor, for rehearsing while the GPU is busy.
set -euo pipefail
export PATH=$HOME/.local/bin:$PATH PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR=$HOME/.cache/nanochat-mine
V=$HOME/.cache/nanochat-mine-research/vision
A=$HOME/.cache/nanochat-mine-research/vision+audio
START=$V/chatsft_checkpoints/d12-vision
SPEECH=20000 SOUNDS=12000 TEST=600 SHARD=1024 S1=300 S2=400 EVAL=50 ROWS=16 WER=500 T="" IMG=vision_features
FROZEN="--device-batch-size 4 --grad-accum 8"
TRAIN="--device-batch-size 2 --grad-accum 16"  # training the GPT needs its optimizer state on the 12 GB card too
if [ "${1:-real}" = test ]; then
  SPEECH=48 SOUNDS=32 TEST=24 SHARD=16 S1=2 S2=2 EVAL=1 ROWS=2 WER=3 T=-test IMG=vision_features-test
  FROZEN="--device-batch-size 1 --grad-accum 1" TRAIN="$FROZEN"
fi
DEV=${DEVICE:+--device-type $DEVICE}
F=$A/audio_features$T
R=".venv/bin/python -u -m research.run vision+audio"
say() { echo "=== $(date '+%F %T') $*"; }
cd ~/research
mkdir -p "$A/evals$T"

features() {  # $1 source, $2 clips, $3 clips per file
  local out="$F/${1/:/-}"; [ -f "$out/.done" ] && return
  for try in 1 2 3 4 5; do  # streamed from Hugging Face; a home-network DNS blip outlasts the hub's own retries
    say "features $1 (try $try)"
    rm -rf "$out"
    if $R scripts.audio_features --source "$1" --limit "$2" --shard-size "$3" --out "$out" $DEV; then touch "$out/.done"; return; fi
    sleep 60
  done
  say "features $1 failed 5 times"; exit 1
}
features librispeech:train.clean.100 $SPEECH $SHARD
features audiocaps:train $SOUNDS $SHARD
features librispeech:test.clean $TEST $((TEST / 3))
CLIPS=("$F/librispeech-train.clean.100" "$F/audiocaps-train")

wer() {  # $1 name, then checkpoint arguments; the log is kept only when the eval finished
  local name=$1 out="$A/evals$T/wer-$1.log"; [ -f "$out" ] && return
  say "WER $name"; shift
  $R scripts.audio_eval "$@" --features "$F/librispeech-test.clean" --limit $WER --out "$A/evals$T/wer-$name.jsonl" $DEV 2>&1 | tee "$out.part"
  mv "$out.part" "$out"
}

S1DIR=$A/audio_checkpoints/d12-vision-audio-stage1$T
if [ ! -f "$S1DIR/ears.pt" ]; then
  say "stage 1: audio projector only"
  $R scripts.audio_train --checkpoint-dir "$START" --audio-features "${CLIPS[@]}" --num-iterations $S1 $FROZEN \
    --eval-every $EVAL --eval-rows $ROWS --tag d12-vision-audio-stage1$T $DEV
fi
wer stage1 --checkpoint-dir "$START" --ears "$S1DIR/ears.pt"

if ! ls "$A/chatsft_checkpoints/d12-vision-audio$T"/model_*.pt >/dev/null 2>&1; then
  say "stage 2: ears and GPT, with image and text chat mixed in"
  $R scripts.audio_train --checkpoint-dir "$START" --audio-features "${CLIPS[@]}" --train-llm 1 --ears "$S1DIR/ears.pt" \
    --image-features "$V/$IMG/vqav2" "$V/$IMG/LLaVA_Instruct_150K" --num-iterations $S2 $TRAIN \
    --eval-every $EVAL --eval-rows $ROWS --tag d12-vision-audio$T $DEV
fi
wer stage2 --checkpoint-dir "$A/chatsft_checkpoints/d12-vision-audio$T"
say "all done"
