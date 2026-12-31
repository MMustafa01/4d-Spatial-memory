# Evaluating with a local LLM (vLLM)

How to host Qwen3.8-27B yourself and use it for the OC-NaVQA evaluation instead of the paid OpenAI API. For the short version, see the [README](../README.md#evaluate-a-run).

Why local: the weights are fixed. OpenAI shut down DAAAM's default model (`gpt-5-mini`) on 11 Dec 2026, so scores made with it can't be reproduced. The cost is a minor point (luna: about $0.10 per seed).

## How it fits together
```
[vLLM container]  vllm serve <model>  <── http://127.0.0.1:<port>/v1 ──  [DAAAM container]  eval_navqa.py
 official image, unchanged                                                 our image, unchanged
```
- **vLLM** loads the model onto the GPU and answers requests in the format of OpenAI's API.
- **DAAAM** uses the `openai` Python client. It sends requests to `OPENAI_BASE_URL` with `OPENAI_API_KEY`, so two environment variables switch it from OpenAI to our server. DAAAM itself is not changed.
- **Our wrapper** ([scripts/eval_navqa_model.py](../scripts/eval_navqa_model.py)) sits around that client and adjusts five things for a local model: the timeout, the thinking budget, the sampling seed, the extra user message described next, and a trace of every request and reply.
- **Two images, not one.** DAAAM pins torch 2.8 (CUDA 12.8) and transformers 4.55. vLLM 0.35 comes with torch 2.14 (CUDA 13.2) and transformers 5.25. So `container/daaam.def` and the Dockerfile stay as they are.

### One message more than DAAAM sends
For each question, DAAAM first lets the LLM search the graph. Then a last call sends the question and the LLM's own answer, and asks for that answer as JSON. No user message follows the answer, so Qwen sees two assistant turns in a row and often starts over: it writes "I have no observations" and guesses.

Measured on 20 Dec 2026 by resending three recorded final calls, 8 times each per variant:

| Final call | Kept the position Qwen had found |
|---|---|
| as DAAAM sends it | 7 / 24 |
| the same, prefix cache bypassed (control) | 6 / 24 |
| the same, thinking off | 18 / 24 |
| **plus one user message at the end** | **24 / 24** |

So for local models the wrapper appends "Give your final answer to the question in the required format, based on what you found." (`--final-turn`). It carries no information from the graph. The luna results were made without it; mention this when Qwen and luna scores appear together.

### Temperature 0 (repeatable answers)
DAAAM sends no temperature, so vLLM samples with the model's defaults. `LLM_TEMPERATURE=0` sends temperature 0
(greedy decoding) with every request: the questions through `scripts/eval_navqa_model.py --temperature`, the
region summaries through `scripts/llm_temperature.py`, which patches the OpenAI client classes before running
DAAAM's `summarize_regions.py`. Results go to `eval_<model>_<effort>_t0/`. Seeds then should not matter; check it.

## The models
Defined in [scripts/llm_profiles.sh](../scripts/llm_profiles.sh), used by both runners:

| Profile | Model | Download | Machine | Status |
|---|---|---|---|---|
| `nvfp4-qad` | `nvidia/Qwen3.8-27B-NVFP4-QAD` (4-bit) | 20.0 GB | gib087, RTX 5000 Ada 32 GB | tested 20 Dec 2026 |
| `fp8` | `Qwen/Qwen3.8-27B-FP8` (8-bit), 262k context | 30.9 GB | Marvin, A100 80 GB | does not fit an A40 (30 Dec 2026) |
| `fp8-a40` | same weights, 160k context | (same files) | Marvin, A40 48 GB | first run 31 Dec 2026 |
| `bf16` | `Qwen/Qwen3.8-27B` (original) | 55.6 GB | Marvin, A100 80 GB | not tested |

Each profile pins the model revision (a commit on Hugging Face), and the vLLM image is pinned by digest. The same profile is therefore the same model next year.

**Never mix profiles or LLMs in one comparison.** The LLM answers the questions, so changing it changes the scores. Pick one and rerun every baseline with it.

## Step by step on gib087
Run everything from the repo root.

**1. Download the model (once)**
```bash
scripts/docker/bg.sh scripts/docker/download_llm.sh nvfp4-qad
```

**2. Host it by hand (optional, good for learning and debugging)**
```bash
scripts/docker/serve_llm.sh start nvfp4-qad    # returns when the server answers (80 s on 20 Dec 2026)
scripts/docker/serve_llm.sh logs               # Ctrl-C stops following, not the server
scripts/docker/serve_llm.sh status
```
Send a request yourself:
```bash
set -a; . ~/daaam_ws/secrets/vllm.env; set +a   # address and key of the running server
curl -s $OPENAI_BASE_URL/responses -H "Authorization: Bearer $OPENAI_API_KEY" \
    -H "Content-Type: application/json" \
    -d '{"model": "qwen3.8-27b-nvfp4-qad", "input": "Say hello."}' | python3 -m json.tool
```
To use it from the laptop, forward the port first: `ssh -L 8077:127.0.0.1:8077 gib087`.

Stop it when you are done. It holds about 27 GB of GPU memory on a shared PC, and other GPU jobs refuse to start while it runs:
```bash
scripts/docker/serve_llm.sh stop
```

**3. Evaluate a run** (starts and stops its own server, so stop yours first)
```bash
LLM=nvfp4-qad QUESTIONS=analysis/results/seq3_segment/segment_questions.json SEEDS=0 \
    scripts/docker/bg.sh scripts/docker/navqa_eval.sh $WS/runs/<run folder>
```
What the job does:
1. **Prepare** (GPU): embeds the object descriptions and clusters the places into regions. This needs no LLM, so the files are copied if another evaluation of the same run already has them. All LLMs then answer from the same graph.
2. **Start the server** and wait for `/health`.
3. **Smoke test** ([scripts/smoke_llm.py](../scripts/smoke_llm.py)): plain answer, tool call, structured answer, thinking budget. The job stops here if one fails.
4. **Region summaries**, written by the LLM.
5. **Questions**, for each seed. DAAAM's text encoders run on the CPU here, because the model fills the GPU.
6. **Stop the server**, also after an error.

To add seeds later, run the same command with `SEEDS=0,1,2`. Finished seeds are skipped.

## Step by step on Marvin (not tested yet)
```bash
lfs df -h /lustre/scratch                  # free space first
sbatch slurm/setup_llm.sbatch fp8          # once: vLLM image as .sif + model
LLM=fp8 QUESTIONS=analysis/results/seq3_segment/segment_questions.json SEEDS=0,1,2 \
    sbatch slurm/navqa_eval.sbatch $WS/runs/<run folder>
```
For the A100, use `bf16` and override the partition on the command line (`#SBATCH` lines can be overridden that way):
```bash
LLM=bf16 sbatch --partition=sgpu_short --gres=gpu:a100:1 slurm/navqa_eval.sbatch $WS/runs/<run folder>
```

### Docker and Slurm compared
| | gib087 (Docker) | Marvin (Slurm + Apptainer) |
|---|---|---|
| vLLM image | `docker pull` | `apptainer pull docker://...` converts the same image to a `.sif`; no def file needed |
| Server process | detached container `daaam-vllm` | background process inside the job |
| Stopped by | `serve_llm.sh stop`, at the end of the job | end of the job, or `scancel` |
| Port | 8077 | 20000 + last four digits of the job id, because nodes are shared |
| Log | `<eval folder>/logs/vllm_server_<job>.log` | the same |

Server and evaluation share one job because they need the same GPU and talk over `127.0.0.1`.

### Check when Marvin is back
- **Driver:** the A40 nodes had driver 580.65 (CUDA 13.0) on 5 Dec, and the image is built for CUDA 13.2. If the server log complains about the driver, submit with `VLLM_ENABLE_CUDA_COMPATIBILITY=1` in front of `sbatch`.
- **A100 access:** whether our account may use `sgpu`, the exact `--gres` name (`sinfo -p sgpu_short -o "%G"`), and the queue time.
- **Disk:** both models need about 87 GB, and files took about 2.5× their size on 15 Dec.

## The server flags
| Flag | Why |
|---|---|
| `--reasoning-parser qwen3` | separates Qwen's thinking from its answer |
| `--enable-auto-tool-choice --tool-call-parser qwen3_coder` | turns the tool calls Qwen writes as text into API tool calls. Without it, DAAAM sees plain text and never searches the graph |
| `--default-chat-template-kwargs` | sets the thinking depth (`EFFORT`) |
| `--reasoning-config` | the sentence vLLM inserts to end the thinking when `THINK_BUDGET` is used up |
| `--override-generation-config` | caps every reply at 16384 tokens, as a backstop for requests without a budget (region summaries) |
| `--max-model-len` | longest conversation in tokens: prompt + thinking + answer. gib087: 196608, as much as its KV cache holds (227k tokens); 131072 was too short for 3 of 45 answers on the seq 6 split. Marvin: 262144, the model's maximum. Qwen's conversations grow longer than luna's: up to 400,000 characters of tool results |
| `--max-num-seqs 4` | DAAAM asks one question at a time, so there is no need to reserve memory for more |
| `--language-model-only` | skips the image encoder; the evaluation's four tools return text |
| `--gpu-memory-utilization` | share of the GPU vLLM may take. What the weights leave over becomes the KV cache, the model's working memory |
| `--enforce-eager` (gib087) | skips recording CUDA graphs, which ran out of memory on another 32 GB card in vLLM's own recipe. Recording them here gained only 2-3 % speed (21 Dec 2026) |
| `--host 127.0.0.1` + random key | both machines are shared: nobody else can use the server |

## Knobs
| Variable | Default | Meaning |
|---|---|---|
| `LLM` | empty | profile; empty means OpenAI (paid) |
| `EFFORT` | `medium` | thinking depth: `off`, `low`, `medium`, `xhigh`. Part of the results folder name |
| `THINK_BUDGET` | `8192` | most thinking tokens per request, then the model must answer. Without a limit, one question in the first run thought for over 12 minutes (more than 20,000 tokens) and had not finished; normal answers stay below 5,000 |
| `SEEDS` | `0` | repeats. DAAAM uses the number only as a file label. For a local model our wrapper sends it along (`--send-seed`), because vLLM's random generator starts from 0 at every server start: without it, the first seed of every job gave the same answers. OpenAI's API gets no seed |
| `QUESTIONS` | all | question file of a split |
| `PARALLEL_SEEDS` | `0` | `1`: one process per seed at the same time. The server answers them together, so the whole evaluation is faster; per request it is slower, and long prompts of different seeds share the KV cache. Seq 3 split, 21 Dec 2026: 30 min instead of 50-60. Text answers differ from a sequential run with the same seeds, because the server batches requests differently |
| `RUN_LABEL` | empty | appended to the results folder (`oc_navqa_<split>_<label>`), so a test doesn't mix with real results |
| `VLLM_PORT`, `VLLM_EXTRA` | | other port; extra `vllm serve` flags |

## Results
`<run>/eval_qwen3.8-27b-<profile>_<effort>/`:
- `oc_navqa_<split>/`: one JSON per seed, plus `aggregated_*.json`
- `llm_server_<job>.txt`: model revision, image, flags, GPU
- `logs/`: server log, smoke test, questions, and `llm_trace_*.jsonl` with every request and reply. Look there first when an answer is strange: DAAAM's own result files keep only token counts

First result (20 Dec 2026, seq 3 split, 11 questions, 3 seeds, same scene graph). It shows that the setup works; it doesn't rank the LLMs:

| | `gpt-5.6-luna` | Qwen3.8-27B NVFP4-QAD |
|---|---|---|
| Yes/no correct | 9/9 | 9/9 |
| Position error | 13.9 m | 6.5 m |
| Time error | 0.16 min | 0.16 min |
| Failed answers | 0/33 | 0/33 |
| Time per question, mean (longest) | 11 s (23 s) | 106 s (632 s) |

## Adding another LLM
Add an entry to the `case` in `scripts/llm_profiles.sh`: repo, revision, GPU flags. For a model that isn't from the Qwen3.5-3.8 family, the two parsers, the served name and the thinking setting must change too. Then run the smoke test before an evaluation.

## Troubleshooting
| Symptom | Likely cause |
|---|---|
| `port 8077 is in use` | set `VLLM_PORT` to another port |
| `A DAAAM container is already running: daaam-vllm` | a server you started by hand: `serve_llm.sh stop` |
| Server stops during start-up, "out of memory" | someone else uses the GPU (`nvidia-smi`), or lower `--max-model-len` with `VLLM_EXTRA` |
| Smoke test: "no tool call" | wrong `--tool-call-parser` for the model |
| Wrong positions although the search found the right object; "no observations" in the reasoning | the final call lost the answer: check the last `create` reply against the `parse` reply in the trace, and that `--final-turn` is set |
| A question takes many minutes | runaway thinking; `THINK_BUDGET` stops it after 8192 tokens (about 5 min on gib087) |
| One request takes about 10 minutes and ends as `incomplete` in the trace | Qwen got stuck on a malformed tool call until the 16384-token cap (1 of 162 requests on 20 Dec). The evaluation continues by itself |
| Answers with errors, "maximum context length" | conversation longer than `--max-model-len`: raise `--max-model-len` |
| "FP4 ... Weight-only ... Marlin" warning | expected on gib087: GPUs before Blackwell can't compute in 4-bit, so vLLM keeps the weights in 4-bit and computes in 16-bit |
