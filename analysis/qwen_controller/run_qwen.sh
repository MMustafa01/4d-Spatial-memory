#!/bin/bash
# Waits for the vLLM image pull, then a 20-window test, then all windows (one GPU container at a time).
cd ~/qwen_ctrl
while pgrep -f "docker pull vllm/vllm-openai" >/dev/null; do sleep 20; done
run() {  # $1 = out dir, rest = extra args
  out=$1; shift
  docker run --rm --name qwen_ctrl_score --gpus all --ipc=host \
    -v ~/qwen_ctrl:/work -v ~/qwen_ctrl/hf:/root/.cache/huggingface \
    --entrypoint python3 vllm/vllm-openai:latest /work/score_windows.py \
    --video /work/in/overview.mp4 --frames-csv /work/in/frames.csv --out /work/out/$out "$@"
}
echo "test start $(date)"; run test --limit 20 --latency-samples 5 > test.log 2>&1 && echo "test ok $(date)" || { echo "test FAILED $(date)"; exit 1; }
echo "full start $(date)"; run full > full.log 2>&1 && echo "full ok $(date)" || echo "full FAILED $(date)"
