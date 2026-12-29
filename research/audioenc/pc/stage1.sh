#!/bin/bash
# Wesley wrote this
# Arm C, stage 1 (wesley/TODO.md "Audio in"): our spectrogram ViT learns by filling in hidden patches (AudioMAE) on
# AudioSet unbal_train (125 files, ~250k clips, 344 GB) plus LibriSpeech train.other.500 (149k clips, 31 GB), one pass,
# every clip once. Download is the limit: ~375 GB at ~7 MB/s is about 15 h; the GPU needs well under that.
# Finished work is skipped and a crash resumes from the last save (every 200 steps), skipping every clip already shown.
# Lines starting RESULT go to the queue's RESULTS.md; the curves go to ~/queue/figures/audioenc-mae.png.
set -euo pipefail
export PATH=$HOME/.local/bin:$PATH PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR=$HOME/.cache/nanochat-mine
STACK=vision+audio+siglip+audioenc
TAG=audioenc-mae
OUT=$HOME/.cache/nanochat-mine-research/$STACK/audioenc_checkpoints/$TAG
LOG=$HOME/queue/audioenc/$TAG.log
R=".venv/bin/python -u -m research.run $STACK"
cd ~/research
mkdir -p ~/queue/audioenc ~/queue/figures

if [ ! -f "$OUT/.done" ]; then
  resume=0; [ -f "$OUT/encoder.pt" ] && resume=1
  echo "=== $(date '+%F %T') stage 1, resume=$resume" | tee -a "$LOG"
  $R scripts.audioenc_train --stage 1 --tag $TAG --resume $resume 2>&1 | tee -a "$LOG"
  touch "$OUT/.done"
fi
$R scripts.audioenc_plot --log "$LOG" --out ~/queue/figures/$TAG.png
echo "RESULT $TAG first: $(grep -E 'held-out MAE loss' "$LOG" | head -n 1)"
echo "RESULT $TAG final: $(grep -E 'held-out MAE loss' "$LOG" | tail -n 1)"
echo "RESULT $TAG last train line: $(grep -E '^step [0-9]+ \| loss' "$LOG" | tail -n 1)"
echo "RESULT $TAG $(grep -E '^done:' "$LOG" | tail -n 1) | figure ~/queue/figures/$TAG.png | checkpoint $OUT"
