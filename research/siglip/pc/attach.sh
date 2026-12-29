#!/bin/bash
# Wesley wrote this
# Roadmap step 2, second half: freeze our own encoder (siglip-s16) and attach it to the base d12 exactly like arm 1
# attached SigLIP 2 (research/vision/pc/pipeline.sh), so the only change is whose encoder it is. Same images (the
# first 25,000 of each subset), same steps, same batch. Then the scores arm 1 got, on the same held-out questions.
# A finished step is skipped, so running it again after a crash carries on. Lines starting RESULT go to the queue's
# RESULTS.md. Differences from arm 1, both forced by the once-only rule: the base d12 gets a ledger first (its 40
# pretraining files), so stage 2's text rows come from files 40+ instead of re-reading 0+ as arm 1 did.
set -euo pipefail
export PATH=$HOME/.local/bin:$PATH PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR=$HOME/.cache/nanochat-mine
S=$HOME/.cache/nanochat-mine-research/vision+siglip
V=$HOME/.cache/nanochat-mine-research/vision
D12=$NANOCHAT_BASE_DIR/base_checkpoints/d12
ENC=$S/siglip_checkpoints/siglip-s16
F=$S/vision_features E=$S/evals
# arm 1's 200/600/800 steps would reuse its 25,000 images per set; one pass over them packs into 4,131 caption rows
# (stage 1 takes 32 a step, stage 2 16) and 5,276 chat rows (16 a step). arm 1 reruns at these steps as d12-vision-1pass.
LIMIT=25000 SHARD=1024 S1=60 S2=130 SFT=320
FROZEN="--device-batch-size 4 --grad-accum 8"
TRAIN="--device-batch-size 2 --grad-accum 16"
R=".venv/bin/python -u -m research.run vision+siglip"
say() { echo "=== $(date '+%F %T') $*"; }
cd ~/research
mkdir -p "$E"

# fresh pretraining text for stage 2: d12 read files 0-39, so fetch 40-59 (about 1 file is needed)
(cd ~/mine-d12/code && .venv/bin/python -m nanochat.dataset -n 60)
[ -f "$D12/data_used.json" ] || .venv/bin/python -u -m research.run vision+audio scripts.seed_ledger --out "$D12" --pretraining-files 40

for c in localized_narratives "sharegpt4v(coco)" vqav2 LLaVA_Instruct_150K; do
  [ -f "$F/$c/.done" ] && continue
  for try in 1 2 3 4 5; do  # streamed from Hugging Face; a DNS blip can outlast the hub's own retries
    say "features $c with our encoder (try $try)"
    rm -rf "$F/$c"
    if $R scripts.vision_features --encoder "$ENC" --config "$c" --limit $LIMIT --shard-size $SHARD --out "$F/$c"; then touch "$F/$c/.done"; break; fi
    sleep 60
  done
  [ -f "$F/$c/.done" ] || { say "features $c failed 5 times"; exit 1; }
done
CAPTIONS=("$F/localized_narratives" "$F/sharegpt4v(coco)")

if [ ! -f "$S/vision_checkpoints/d12-ownvit-stage1/projector.pt" ]; then
  say "stage 1: projector only"
  $R scripts.vision_train --checkpoint-dir "$D12" --features "${CAPTIONS[@]}" --num-iterations $S1 $FROZEN --tag d12-ownvit-stage1 2>&1 | tee "$E/stage1.log"
fi
if ! ls "$S/base_checkpoints/d12-ownvit"/model_*.pt >/dev/null 2>&1; then
  say "stage 2: projector and GPT, 60% of rows text"
  $R scripts.vision_train --checkpoint-dir "$D12" --features "${CAPTIONS[@]}" --train-llm 1 \
    --projector "$S/vision_checkpoints/d12-ownvit-stage1/projector.pt" --num-iterations $S2 $TRAIN --tag d12-ownvit 2>&1 | tee "$E/stage2.log"
fi
if [ ! -f "$E/core-d12-ownvit.log" ]; then
  say "CORE of stage 2"
  $R scripts.base_eval --model-tag d12-ownvit --eval core 2>&1 | tee "$E/core-d12-ownvit.log.part"
  mv "$E/core-d12-ownvit.log.part" "$E/core-d12-ownvit.log"
fi
if ! ls "$S/chatsft_checkpoints/d12-ownvit"/model_*.pt >/dev/null 2>&1; then
  say "chat SFT: questions about images, 70% of rows text chat"
  $R scripts.vision_train --mode chat --checkpoint-dir "$S/base_checkpoints/d12-ownvit" \
    --features "$F/vqav2" "$F/LLaVA_Instruct_150K" --num-iterations $SFT $TRAIN --tag d12-ownvit 2>&1 | tee "$E/sft.log"
fi
# the same held-out VQAv2 questions for both models: each folder's last shard is the first 25,000's tail
if [ ! -f "$E/vqa-d12-ownvit.log" ]; then
  say "VQA: our encoder"
  $R scripts.vision_vqa_eval --checkpoint-dir "$S/chatsft_checkpoints/d12-ownvit" --features "$F/vqav2" > "$E/vqa-d12-ownvit.log.part"
  mv "$E/vqa-d12-ownvit.log.part" "$E/vqa-d12-ownvit.log"
fi
if [ ! -f "$E/vqa-d12-vision.log" ]; then
  say "VQA: SigLIP 2 (arm 1), rerun with the same script"
  .venv/bin/python -u -m research.run vision scripts.vision_vqa_eval --checkpoint-dir "$V/chatsft_checkpoints/d12-vision" --features "$V/vision_features/vqav2" > "$E/vqa-d12-vision.log.part"
  mv "$E/vqa-d12-vision.log.part" "$E/vqa-d12-vision.log"
fi
if [ ! -f "$E/vqa-d12-vision-1pass.log" ]; then
  say "VQA: SigLIP 2 (arm 1), rerun once-only at these steps"
  .venv/bin/python -u -m research.run vision scripts.vision_vqa_eval --checkpoint-dir "$V/chatsft_checkpoints/d12-vision-1pass" --features "$V/vision_features/vqav2" > "$E/vqa-d12-vision-1pass.log.part"
  mv "$E/vqa-d12-vision-1pass.log.part" "$E/vqa-d12-vision-1pass.log"
fi

last_eval() { grep "VIG" "$1" | tail -n 1 | sed 's/^step [0-9]* | //'; }
core() { grep -h "CORE metric" "$1" | tail -n 1; }
echo "RESULT own encoder (siglip-s16) attached to d12 vs SigLIP 2 (arm 1)"
echo "RESULT   stage 2 ours:    $(last_eval "$E/stage2.log")"
echo "RESULT   CORE: d12 $(core "$V/evals/core-d12.log") | arm 1 old $(core "$V/evals/core-d12-vision.log") | arm 1 one pass $(core "$V/evals/core-d12-vision-1pass.log") | ours $(core "$E/core-d12-ownvit.log")"
for m in d12-vision d12-vision-1pass d12-ownvit; do echo "RESULT   VQA $m: $(grep -E '^(all|prior fails) ' "$E/vqa-$m.log" | tr -s ' ' | paste -sd'|')"; done
echo "RESULT   (VQA columns: n, prior, own image, other image, blank)"
say "attach done"
