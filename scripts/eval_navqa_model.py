#!/usr/bin/env python3
"""Run DAAAM's own OC-NaVQA evaluation (scripts/eval_navqa.py) with another LLM, seed set and results folder.

DAAAM's script hard-codes MODEL_NAME and JUDGE_MODEL ("gpt-5-mini", shut down by OpenAI on 11 Dec 2026),
SEEDS (0, 1, 2) and OUTPUT_DIR. This wrapper imports it unchanged and only resets those module constants
before calling its main(); questions, corrected annotations, agent, tools, temporal filtering and scoring
are DAAAM's. Seeds whose result file already exists in --out are skipped by DAAAM's main(), so running
--seeds 0 first and --seeds 0,1,2 later evaluates only seeds 1 and 2 the second time.

After the run it prints the agent's token totals and their cost at the given prices. The totals are what
eval_navqa.py records per answer (the tool-calling iterations); the final structured-output call is not
in them, so the OpenAI usage page is the authoritative cost.

A local vLLM server works the same way: set OPENAI_BASE_URL (docs/local_llm.md) and raise --timeout, because
DAAAM gives up after 120 s per request and then asks again.

Run inside the DAAAM image (needs OPENAI_API_KEY and a GPU for the retrieval encoders), e.g.:

  python3 scripts/eval_navqa_model.py --daaam-dir /opt/ros2_ws/src/daaam --model gpt-5.6-luna \\
      --seeds 0 --out $EVAL_DIR/oc_navqa  0=$EVAL_DIR/clustered_dsg_with_summaries.json
"""
import argparse
import functools
import importlib.util
import json
import sys
from pathlib import Path


def token_totals(out_dir: Path):
    """Sum the per-answer token_usage of every result file in out_dir, per seed."""
    per_file = {}
    for path in sorted(out_dir.glob("navqa_eval_seq_*.json")):
        responses = json.load(open(path)).get("responses", [])
        tot = {"answers": len(responses), "input": 0, "cached": 0, "output": 0, "calls": 0, "errors": 0}
        for r in responses:
            u = r.get("token_usage") or {}
            tot["input"] += u.get("total_input_tokens", 0)
            tot["cached"] += u.get("total_cached_tokens", 0)
            tot["output"] += u.get("total_output_tokens", 0)
            tot["calls"] += u.get("num_api_calls", 0)
            tot["errors"] += r.get("response") is None
        per_file[path.name] = tot
    return per_file


def client_factory(create_client, timeout, thinking_budget):
    """DAAAM's create_client with another timeout and, for vLLM, a thinking budget on every request."""
    def create(provider):
        client = create_client(provider, **({"timeout": timeout} if timeout else {}))
        if thinking_budget:
            # Not part of OpenAI's API, so it travels in extra_body.
            body = {"thinking_token_budget": thinking_budget}
            client.responses.create = functools.partial(client.responses.create, extra_body=body)
            client.responses.parse = functools.partial(client.responses.parse, extra_body=body)
        return client
    return create


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--daaam-dir", required=True, type=Path, help="DAAAM repo root (has scripts/eval_navqa.py)")
    p.add_argument("--model", required=True, help="agent (and judge) model, e.g. gpt-5.6-luna")
    p.add_argument("--seeds", default="0", help="comma-separated seeds, e.g. 0 or 0,1,2")
    p.add_argument("--out", required=True, type=Path, help="results folder")
    p.add_argument("--questions", type=Path,
                   help="question file instead of DAAAM's human_qa_fullseq_v2_seconds.json, e.g. a split's "
                        "analysis/results/<split>/segment_questions.json (analysis/qa_segment.py)")
    p.add_argument("--price-in", type=float, default=0.20, help="USD per 1M input tokens (luna, 16 Dec 2026)")
    p.add_argument("--price-out", type=float, default=1.20, help="USD per 1M output tokens (luna, 16 Dec 2026)")
    p.add_argument("--timeout", type=float, help="seconds per LLM request instead of DAAAM's 120")
    p.add_argument("--thinking-budget", type=int, default=0,
                   help="vLLM only: most thinking tokens per request, then the model must answer (0: no limit)")
    a, dsg_args = p.parse_known_args()

    spec = importlib.util.spec_from_file_location("eval_navqa", a.daaam_dir / "scripts" / "eval_navqa.py")
    ev = importlib.util.module_from_spec(spec)
    sys.modules["eval_navqa"] = ev      # dataclasses look the module up while it is being executed
    spec.loader.exec_module(ev)
    ev.MODEL_NAME = a.model
    ev.JUDGE_MODEL = a.model            # judge is off by default (JUDGE_TEXT_ANSWERS=False); set for safety
    ev.SEEDS = tuple(int(s) for s in a.seeds.split(","))
    ev.OUTPUT_DIR = a.out.resolve()
    if a.timeout or a.thinking_budget:
        from daaam.scene_understanding import services
        services.create_client = client_factory(services.create_client, a.timeout, a.thinking_budget)
    if a.questions:
        # load_questions() reads QUESTIONS_DIR / <seq> / QUESTION_FILE; joining an absolute path gives that path.
        ev.QUESTION_FILE = str(a.questions.resolve())
        print(f"questions {ev.QUESTION_FILE}", flush=True)
    print(f"model {ev.MODEL_NAME}, seeds {ev.SEEDS}, results -> {ev.OUTPUT_DIR}", flush=True)
    ev.main(dsg_args)

    print("\ntoken totals (agent iterations; final structured-output call not included):")
    grand_in = grand_out = 0
    for name, t in token_totals(ev.OUTPUT_DIR).items():
        cost = (t["input"] * a.price_in + t["output"] * a.price_out) / 1e6
        grand_in += t["input"]; grand_out += t["output"]
        print(f"  {name}: {t['answers']} answers ({t['errors']} errors), {t['calls']} calls, "
              f"in {t['input']:,} (cached {t['cached']:,}), out {t['output']:,} -> ${cost:.2f}")
    print(f"  all files: in {grand_in:,}, out {grand_out:,} -> "
          f"${(grand_in * a.price_in + grand_out * a.price_out) / 1e6:.2f}")


if __name__ == "__main__":
    sys.exit(main())
