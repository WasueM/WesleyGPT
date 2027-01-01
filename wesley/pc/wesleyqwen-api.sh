#!/bin/bash
# Wesley wrote this
# The home-PC model API that MangumHub's /wesleygpt page reaches through Tailscale Funnel. Started at logon by the
# "wesleyqwen-api" Scheduled Task (wesley/pc/windows/register-wesleyqwen-api.ps1), which also keeps WSL awake.
# The key lives in ~/.wesleyqwen-api-key (mode 600); MangumHub holds the same value as Secret Manager's wesleyqwen-api-key.
cd ~/wesleyqwen
export WESLEYQWEN_BASE="$HOME/wesleyqwen/base/Qwen3.5-2B" WESLEYQWEN_GEMMA="$HOME/wesleyqwen/base/gemma-4-E2B-it" HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error
# The d12 that sees runs from the research branch's checkout (research/vision/scripts/vision_chat.py).
export WESLEYGPT_RESEARCH="$HOME/research" NANOCHAT_BASE_DIR="$HOME/.cache/nanochat-mine"
export WESLEYGPT_VISION_CHECKPOINT="$HOME/.cache/nanochat-mine-research/vision/chatsft_checkpoints/d12-vision"
export WESLEYGPT_AUDIO_CHECKPOINT="$HOME/.cache/nanochat-mine-research/vision+audio/chatsft_checkpoints/d12-joint-e5-once"
export WESLEYGPT_OWNVIT_CHECKPOINT="$HOME/.cache/nanochat-mine-research/vision+siglip/chatsft_checkpoints/d12-ownvit"
export WESLEYGPT_OWNVIT_ENCODER="$HOME/.cache/nanochat-mine-research/vision+siglip/siglip_checkpoints/siglip-s16"
export WESLEYQWEN_API_KEY="$(cat ~/.wesleyqwen-api-key)"
export WESLEYQWEN_ALLOWED_ORIGINS="https://mangumhub.com,http://localhost:3000"
mkdir -p ~/wesleyqwen/logs
# Restart here rather than through the task's RestartCount: when the server died, the task stayed "running" and
# Windows never restarted it.
while true; do
  .venv/bin/python -u -m wesleyqwen.api "$@" >> ~/wesleyqwen/logs/api.log 2>&1
  echo "[api] exited with $?; restarting in 5 s" >> ~/wesleyqwen/logs/api.log
  sleep 5
done
