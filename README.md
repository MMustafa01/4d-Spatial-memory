# 4d-Spatial-memory

Runs and evaluates [DAAAM](https://github.com/MIT-SPARK/DAAAM) on CODa sequences, on two machines:

| | Machine | How-to |
|---|---|---|
| Docker | gib087 (RTX 5000 Ada 32 GB) | [docs/docker.md](docs/docker.md) |
| Apptainer + Slurm | Marvin (A40 48 GB, A100 80 GB) | [docs/apptainer.md](docs/apptainer.md), [cheatsheet](docs/marvin_cheatsheet.md) |

[Mundo](docs/mundo.md) (submodule `Mundo/`): the office proxy world with live physics in a browser viewer, on gib087's CPU.

## Evaluate a run
OC-NaVQA: an LLM answers questions about the scene graph of a finished run. Pick the LLM with `LLM=`. `<run>` is a folder in `$WS/runs/`. Run the commands from the repo root.

| LLM | Machine | Command | Status |
|---|---|---|---|
| Qwen3.8-27B NVFP4-QAD (4-bit) | gib087 | `LLM=nvfp4-qad scripts/docker/bg.sh scripts/docker/navqa_eval.sh <run>` | tested 20 Dec 2026 (seq 3 split, 3 seeds, about 1 h) |
| Qwen3.8-27B FP8 | Marvin, A40 | `LLM=fp8 sbatch slurm/navqa_eval.sbatch <run>` | not tested |
| Qwen3.8-27B BF16 (original) | Marvin, A100 | `LLM=bf16 sbatch --partition=sgpu_short --gres=gpu:a100:1 slurm/navqa_eval.sbatch <run>` | not tested |
| `gpt-5.6-luna` (**paid**, OpenAI) | gib087 | `scripts/docker/bg.sh scripts/docker/navqa_eval.sh <run>` | used for the Dec 2026 results |
| `gpt-5.6-luna` (**paid**, OpenAI) | Marvin | `sbatch slurm/navqa_eval.sbatch <run>` | used for the Dec 2026 results |

**Never compare scores from different LLMs, or from different versions of Qwen.** Rerun every baseline with the same one.

### Set up once per machine
```bash
scripts/docker/bg.sh scripts/docker/download_llm.sh nvfp4-qad   # gib087, 20 GB
sbatch slurm/setup_llm.sbatch fp8                               # Marvin: vLLM image + model (or bf16)
```
Luna needs a key instead: `OPENAI_API_KEY=...` in `$WS/secrets/openai.env`, mode 600. Runs with `LLM=` never read it.

### Options
Set them in front of the command.

| Option | Default | Meaning |
|---|---|---|
| `QUESTIONS` | all questions of the sequence | question file of a split: `analysis/results/{seq3_segment,seq6_segment,seq4_full}/segment_questions.json` |
| `SEEDS` | `0` | repeats, e.g. `0,1,2`. Finished seeds are skipped |
| `EFFORT` | `medium` | Qwen's thinking depth: `off`, `low`, `medium`, `xhigh` |

Complete example, the seq 3 split on gib087 with three seeds:
```bash
LLM=nvfp4-qad SEEDS=0,1,2 QUESTIONS=analysis/results/seq3_segment/segment_questions.json \
    scripts/docker/bg.sh scripts/docker/navqa_eval.sh \
    ~/daaam_ws/runs/20261218_0152_seq3_seg9400-11799_q100_gib087-20261218015254
tail -f logs/navqa_eval-*.log      # follow it; the scores are printed at the end
```

### Results
- Qwen: `<run>/eval_qwen3.8-27b-<profile>_<effort>/oc_navqa_<split>/`
- Luna: `<run>/eval_gpt-5.6-luna/oc_navqa_<split>/`

Each folder has one JSON per seed and an `aggregated_*.json` with the mean scores. Without `QUESTIONS`, the folder is `oc_navqa/`.

### Add another LLM
Add one entry to [scripts/llm_profiles.sh](scripts/llm_profiles.sh). [docs/local_llm.md](docs/local_llm.md) explains how the hosting works, what each vLLM flag does, and what to check when something fails.
