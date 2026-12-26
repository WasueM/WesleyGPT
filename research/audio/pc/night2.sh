#!/bin/bash
# Wesley wrote this
# The second overnight wave, started once night.sh has finished (it waits for it): e2's joint recipe trained
# twice as long, to see whether "longer" keeps paying. Scored like night.sh's runs; borrows the GPU and hands it back.
#   e4  e2 (eyes and ears in one chat training from the vision base model) at 3200 steps instead of 1600
set -uo pipefail
export PATH=$HOME/.local/bin:$PATH PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR=$HOME/.cache/nanochat-mine
V=$HOME/.cache/nanochat-mine-research/vision
A=$HOME/.cache/nanochat-mine-research/vision+audio
F=$A/audio_features N=$A/night
EARS=$A/audio_checkpoints/d12-vision-audio-stage1/ears.pt
IMAGES=("$V/vision_features/vqav2" "$V/vision_features/LLaVA_Instruct_150K")
BIG=("$F/librispeech-train.clean.100" "$F/audiocaps-train" "$F/librispeech-train.clean.360" "$F/audiocaps-train-2")
R=".venv/bin/python -u -m research.run vision+audio"
say() { echo "=== $(date '+%F %T') $*"; }
gpu() { powershell.exe -NoProfile -Command "$@" 2>&1 | tail -2; }
cd ~/research
while pgrep -f "bash research/audio/pc/night.sh" >/dev/null; do sleep 60; done
gpu "gpu-borrow -Minutes 420 -Who claude-audio-night -Why 'WesleyGPT audio experiment e4'"
name=d12-joint-e4 out=$A/chatsft_checkpoints/d12-joint-e4
if ! ls "$out"/model_*.pt >/dev/null 2>&1; then
  say "train $name"
  $R scripts.audio_train --checkpoint-dir "$V/base_checkpoints/d12-vision" --train-llm 1 --ears "$EARS" --image-features "${IMAGES[@]}" \
    --device-batch-size 2 --grad-accum 16 --eval-every 50 --eval-rows 16 --tag "$name" --audio-features "${BIG[@]}" \
    --text-fraction 0.4 --image-fraction 0.3 --llm-lr-scale 0.8 --num-iterations 3200 > "$N/$name.log" 2>&1 \
    || say "train $name FAILED (see $N/$name.log)"
fi
if ls "$out"/model_*.pt >/dev/null 2>&1 && [ ! -f "$N/$name.wer.log" ]; then
  say "WER $name"
  $R scripts.audio_eval --checkpoint-dir "$out" --features "$F/librispeech-test.clean" --limit 500 --out "$N/$name.wer.jsonl" > "$N/$name.wer.log.part" 2>&1 \
    && mv "$N/$name.wer.log.part" "$N/$name.wer.log"
  tail -1 "$N/$name.wer.log"
fi
gpu "gpu-return"
say "night2 done"
