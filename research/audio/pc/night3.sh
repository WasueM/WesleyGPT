#!/bin/bash
# Wesley wrote this
# e5: e4's joint recipe (3,200 steps) under the once-only rule, across the model's history, to compare with e4, which
# saw its images up to 6 times and its clips about 4. Same start, mix and length; only the data is fresh. Waits for night2.sh. The GPU lease is taken and returned from Windows, not from here:
# WSL's bridge to Windows timed out on 2026-12-26.
#   1. ledgers for the two checkpoints e5 starts from, made before ledgers existed
#   2. new images and clips, from rows no earlier extraction took (images and audio at once: neither fills the GPU)
#   3. train e5, then score it on the same 500 test clips
# Extraction stops at the disk cushion (30 GB free on C:); e5 then trains as many steps as its fresh data covers.
set -uo pipefail
export PATH=$HOME/.local/bin:$PATH PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR=$HOME/.cache/nanochat-mine
V=$HOME/.cache/nanochat-mine-research/vision
A=$HOME/.cache/nanochat-mine-research/vision+audio
I=$V/vision_features F=$A/audio_features N=$A/night
S1=$A/audio_checkpoints/d12-vision-audio-stage1
R=".venv/bin/python -u -m research.run vision+audio"
say() { echo "=== $(date '+%F %T') $*"; }
cd ~/research
while pgrep -f "bash research/audio/pc/night2.sh" >/dev/null; do sleep 60; done

# 1. the vision base model: d12's pretraining (all 40 training files, the conservative count) and the caption stages;
#    stage 1's ears: the clips stage 1 trained on
[ -f "$V/base_checkpoints/d12-vision/data_used.json" ] || $R scripts.seed_ledger --out "$V/base_checkpoints/d12-vision" \
  --image-features "$I/localized_narratives" "$I/sharegpt4v(coco)" --pretraining-files 40 || exit 1
[ -f "$S1/data_used.json" ] || $R scripts.seed_ledger --out "$S1" \
  --audio-features "$F/librispeech-train.clean.100" "$F/audiocaps-train" || exit 1

# 2. streamed from Hugging Face; a home-network DNS blip outlasts the hub's own retries, so try again
extract() {  # $1 folder, then the extraction command
  local out=$1; shift
  [ -f "$out/.done" ] && return 0
  for try in 1 2 3 4 5; do
    say "features -> $out (try $try)"  # a retry resumes after the last whole shard
    "$@" --out "$out"; local code=$?
    [ $code = 0 ] && { touch "$out/.done"; return 0; }
    [ $code = 3 ] && { say "features -> $out stopped at the disk cushion; training fits to the data it has"; return 3; }
    sleep 60
  done
  say "features -> $out failed 5 times"; return 1
}
images() {
  extract "$I/vqav2-2" $R scripts.vision_features --config vqav2 --skip 25000 --limit 60000 &&
  extract "$I/LLaVA_Instruct_150K-2" $R scripts.vision_features --config LLaVA_Instruct_150K --skip 25000 --limit 140000 &&
  extract "$I/sharegpt4v(coco)-2" $R scripts.vision_features --config "sharegpt4v(coco)" --skip 25000 --limit 30000 &&
  extract "$I/localized_narratives-2" $R scripts.vision_features --config localized_narratives --skip 25000 --limit 60000
}
# audio_features --skip counts raw rows; an overlap with an earlier folder is dropped by id when training
speech() {
  extract "$F/librispeech-train.other.500" $R scripts.audio_features --source librispeech:train.other.500 --limit 150000 &&
  extract "$F/librispeech-train.clean.100-2" $R scripts.audio_features --source librispeech:train.clean.100 --skip 20000 --limit 10000
}
sounds() {
  extract "$F/librispeech-train.clean.360-2" $R scripts.audio_features --source librispeech:train.clean.360 --skip 22000 --limit 90000 &&
  extract "$F/audiocaps-train-3" $R scripts.audio_features --source audiocaps:train --skip 32000 --limit 14000 &&
  extract "$F/peoples-clean" $R scripts.audio_features --source peoples:clean --limit 60000
}
images > "$N/e5-images.log" 2>&1 & a=$!
speech > "$N/e5-speech.log" 2>&1 & b=$!
sounds > "$N/e5-sounds.log" 2>&1 & c=$!
for pid in $a $b $c; do wait $pid; code=$?; [ $code = 0 ] || [ $code = 3 ] || { say "features failed (see $N/e5-*.log)"; exit 1; }; done

# 3. e2's folders first, in e2's order: the held-out rows come from the first folders, so the losses compare. The
#    ledger drops the clips stage 1's ears trained on from training; their held-out files still measure.
name=d12-joint-e5-once out=$A/chatsft_checkpoints/d12-joint-e5-once
if ! ls "$out"/model_*.pt >/dev/null 2>&1; then
  say "train $name"
  # a folder the cushion stopped before its second shard has nothing to train on (its last shard is held out)
  usable() { for d in "$@"; do n=$(ls "$d"/feats_*.npy 2>/dev/null | wc -l); [ "$n" -ge 2 ] && echo "$d" || say "skipping $d: $n shards" >&2; done; }
  mapfile -t images < <(usable "$I/vqav2" "$I/LLaVA_Instruct_150K" "$I/vqav2-2" "$I/LLaVA_Instruct_150K-2" "$I/sharegpt4v(coco)-2" "$I/localized_narratives-2")
  mapfile -t clips < <(usable "$F/librispeech-train.clean.100" "$F/audiocaps-train" "$F/librispeech-train.clean.360" "$F/audiocaps-train-2" \
    "$F/librispeech-train.clean.360-2" "$F/librispeech-train.other.500" "$F/librispeech-train.clean.100-2" "$F/audiocaps-train-3" "$F/peoples-clean")
  $R scripts.audio_train --checkpoint-dir "$V/base_checkpoints/d12-vision" --train-llm 1 --ears "$S1/ears.pt" \
    --image-features "${images[@]}" --audio-features "${clips[@]}" \
    --device-batch-size 2 --grad-accum 16 --eval-every 50 --eval-rows 16 --tag "$name" \
    --text-fraction 0.4 --image-fraction 0.3 --llm-lr-scale 0.8 --num-iterations 3200 --fit-iterations 1 > "$N/$name.log" 2>&1 \
    || { say "train $name FAILED (see $N/$name.log)"; exit 1; }
fi
if [ ! -f "$N/$name.wer.log" ]; then
  say "WER $name"
  $R scripts.audio_eval --checkpoint-dir "$out" --features "$F/librispeech-test.clean" --limit 500 --out "$N/$name.wer.jsonl" > "$N/$name.wer.log.part" 2>&1 \
    && mv "$N/$name.wer.log.part" "$N/$name.wer.log"
  tail -1 "$N/$name.wer.log"
fi
say "night3 done"
