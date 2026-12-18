#!/bin/bash
# Prompt v3 = v1 + map-state counts; runs next to the seq 6 depth job, so capped at 45 % of GPU memory.
cd ~/qwen_ctrl
echo "v3 start $(date)"
docker run --rm --name qwen_ctrl_score --gpus all --ipc=host \
  -v ~/qwen_ctrl:/work -v ~/qwen_ctrl/hf:/root/.cache/huggingface \
  --entrypoint python3 vllm/vllm-openai:latest /work/score_windows_v3.py --map-csv /work/in/map_counts.csv --gpu-mem 0.45 --max-seqs 128 \
  --video /work/in/overview.mp4 --frames-csv /work/in/frames.csv --out /work/out/full_map > full_map.log 2>&1 \
  && echo "v3 ok $(date)" || echo "v3 FAILED $(date)"
