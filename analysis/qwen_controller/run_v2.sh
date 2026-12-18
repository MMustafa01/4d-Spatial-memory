#!/bin/bash
# Runs the strict-prompt (v2) scoring after the v1 full run has finished.
cd ~/qwen_ctrl
while pgrep -f run_qwen.sh >/dev/null || docker ps --format '{{.Names}}' | grep -q qwen_ctrl_score; do sleep 10; done
echo "v2 start $(date)"
docker run --rm --name qwen_ctrl_score --gpus all --ipc=host \
  -v ~/qwen_ctrl:/work -v ~/qwen_ctrl/hf:/root/.cache/huggingface \
  --entrypoint python3 vllm/vllm-openai:latest /work/score_windows_v2.py --strict \
  --video /work/in/overview.mp4 --frames-csv /work/in/frames.csv --out /work/out/full_strict > full_strict.log 2>&1 \
  && echo "v2 ok $(date)" || echo "v2 FAILED $(date)"
