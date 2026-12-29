#!/bin/bash
# Wesley wrote this
# Arm C, stage 2: start from stage 1's encoder and learn to match clips to captions with SigLIP's sigmoid loss (CLAP).
# Freesound no-overlap train_1 (460 tars, ~235k clips, 334 GB) plus AudioCaps, Clotho train+valid, MACS and MusicCaps
# (~63k clips, 69 GB): ~400 GB at ~7 MB/s is about 16 h. Held out: Clotho test retrieval, zero-shot ESC-50, ESC-50 kNN.
# Needs stage1.sh finished. Finished work is skipped and a crash resumes from the last save.
set -euo pipefail
export PATH=$HOME/.local/bin:$PATH PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR=$HOME/.cache/nanochat-mine
STACK=vision+audio+siglip+audioenc
TAG=audioenc-clap
CK=$HOME/.cache/nanochat-mine-research/$STACK/audioenc_checkpoints
OUT=$CK/$TAG
LOG=$HOME/queue/audioenc/$TAG.log
R=".venv/bin/python -u -m research.run $STACK"
cd ~/research
mkdir -p ~/queue/audioenc ~/queue/figures
[ -f "$CK/audioenc-mae/.done" ] || { echo "stage 1 ($CK/audioenc-mae) is not finished: run stage1.sh first"; exit 1; }

if [ ! -f "$OUT/.done" ]; then
  resume=0; [ -f "$OUT/encoder.pt" ] && resume=1
  echo "=== $(date '+%F %T') stage 2, resume=$resume" | tee -a "$LOG"
  $R scripts.audioenc_train --stage 2 --init "$CK/audioenc-mae" --tag $TAG --resume $resume 2>&1 | tee -a "$LOG"
  touch "$OUT/.done"
fi
$R scripts.audioenc_plot --log "$LOG" --out ~/queue/figures/$TAG.png
echo "RESULT $TAG first: $(grep -E 'retrieval on' "$LOG" | head -n 1)"
echo "RESULT $TAG final: $(grep -E 'retrieval on' "$LOG" | tail -n 1)"
echo "RESULT $TAG zero-shot set: ESC-50 (Freesound clips). Training Freesound clips are LAION's freesound_no_overlap, which its authors built by removing ESC-50 (and FSD50K, UrbanSound8K, Clotho); Clotho train is Freesound too and was not checked against ESC-50, so read zero-shot as an upper bound"
echo "RESULT $TAG stage 1's final ESC-50 kNN, to compare: $(grep -E 'held-out MAE loss' ~/queue/audioenc/audioenc-mae.log | tail -n 1)"
echo "RESULT $TAG $(grep -E '^done:' "$LOG" | tail -n 1) | figure ~/queue/figures/$TAG.png | checkpoint $OUT"
