#!/bin/bash
# Wesley wrote this
# Overnight audio experiments after pipeline.sh, one after another, each with its own log in <v+a>/night/.
# A finished experiment is skipped, so running it again after a crash carries on. Holds the GPU lease the whole
# time and hands it back at the end. Every run is scored the same way: held-out text and image chat loss
# (forgetting) and WER on the same 500 LibriSpeech test-clean clips.
#   e1  the shipped recipe with more text in the mix and half the GPT learning rate (less forgetting?)
#   e2  eyes and ears in ONE chat training, from the vision base model before its image SFT
#   e3  e1's gentle recipe, with twice the audio and four times the steps
set -uo pipefail
export PATH=$HOME/.local/bin:$PATH PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR=$HOME/.cache/nanochat-mine
V=$HOME/.cache/nanochat-mine-research/vision
A=$HOME/.cache/nanochat-mine-research/vision+audio
F=$A/audio_features N=$A/night
EARS=$A/audio_checkpoints/d12-vision-audio-stage1/ears.pt
IMAGES=("$V/vision_features/vqav2" "$V/vision_features/LLaVA_Instruct_150K")
SMALL=("$F/librispeech-train.clean.100" "$F/audiocaps-train")
BIG=("${SMALL[@]}" "$F/librispeech-train.clean.360" "$F/audiocaps-train-2")
TRAIN="--device-batch-size 2 --grad-accum 16 --eval-every 50 --eval-rows 16"
R=".venv/bin/python -u -m research.run vision+audio"
say() { echo "=== $(date '+%F %T') $*"; }
gpu() { powershell.exe -NoProfile -Command "$@" 2>&1 | tail -2; }
cd ~/research
mkdir -p "$N"
gpu "gpu-borrow -Minutes 480 -Who claude-audio-night -Why 'WesleyGPT audio experiments overnight'"

features() {  # $1 source, $2 clips, $3 folder name, then extra arguments
  local out="$F/$3"; [ -f "$out/.done" ] && return 0
  local source=$1 clips=$2; shift 3
  for try in 1 2 3 4 5; do
    say "features $source -> $out (try $try)"
    rm -rf "$out"
    $R scripts.audio_features --source "$source" --limit "$clips" --out "$out" "$@" && { touch "$out/.done"; return 0; }
    sleep 60
  done
  return 1
}

run() {  # $1 name, $2 start checkpoint, then audio_train arguments; trains, then scores WER
  local name=$1 start=$2; shift 2
  local out=$A/chatsft_checkpoints/$name
  if ! ls "$out"/model_*.pt >/dev/null 2>&1; then
    say "train $name"
    $R scripts.audio_train --checkpoint-dir "$start" --train-llm 1 --ears "$EARS" --image-features "${IMAGES[@]}" $TRAIN --tag "$name" "$@" \
      > "$N/$name.log" 2>&1 || { say "train $name FAILED (see $N/$name.log)"; return 1; }
  fi
  [ -f "$N/$name.wer.log" ] && return 0
  say "WER $name"
  $R scripts.audio_eval --checkpoint-dir "$out" --features "$F/librispeech-test.clean" --limit 500 --out "$N/$name.wer.jsonl" > "$N/$name.wer.log.part" 2>&1 \
    && mv "$N/$name.wer.log.part" "$N/$name.wer.log"
  tail -1 "$N/$name.wer.log"
}

run d12-vision-audio-e1 "$V/chatsft_checkpoints/d12-vision" --audio-features "${SMALL[@]}" \
  --text-fraction 0.6 --image-fraction 0.2 --llm-lr-scale 0.1 --num-iterations 400
features librispeech:train.clean.360 22000 librispeech-train.clean.360 --shard-size 1024
features audiocaps:train 20000 audiocaps-train-2 --skip 12000 --shard-size 1024
run d12-joint-e2 "$V/base_checkpoints/d12-vision" --audio-features "${BIG[@]}" \
  --text-fraction 0.4 --image-fraction 0.3 --llm-lr-scale 0.8 --num-iterations 1600
run d12-vision-audio-e3 "$V/chatsft_checkpoints/d12-vision" --audio-features "${BIG[@]}" \
  --text-fraction 0.6 --image-fraction 0.2 --llm-lr-scale 0.1 --num-iterations 1600
gpu "gpu-return"
say "night done"
