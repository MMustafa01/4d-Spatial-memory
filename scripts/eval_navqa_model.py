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
DAAAM gives up after 120 s per request and then asks again. Qwen also needs --final-turn.
DAAAM never sends its seeds to the LLM; --send-seed does, so that seeds differ and can be repeated exactly.

Run inside the DAAAM image (needs OPENAI_API_KEY and a GPU for the retrieval encoders), e.g.:

  python3 scripts/eval_navqa_model.py --daaam-dir /opt/ros2_ws/src/daaam --model gpt-5.6-luna \\
      --seeds 0 --out $EVAL_DIR/oc_navqa  0=$EVAL_DIR/clustered_dsg_with_summaries.json
"""
import argparse
import itertools
import importlib.util
import json
import sys
import time
from pathlib import Path


# DAAAM's last call per question sends [question, the model's own answer] and asks for that answer as JSON,
# without a user message after the answer. Qwen3.8 then often starts over and invents one (kept the position
# it had found in 7 of 24 test calls; with this message in 24 of 24; docs/local_llm.md). The message adds no
# information. DAAAM itself sends a similar one when a question runs out of iterations.
FINAL_TURN = {"role": "user", "content": "Give your final answer to the question in the required format, "
                                         "based on what you found."}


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


def traced(call, name, path):
    """Append every request and reply to a JSONL file: DAAAM's result files keep only token counts."""
    def plain(x):
        if hasattr(x, "model_dump"):
            return x.model_dump(mode="json", warnings=False, exclude_none=True)
        return [plain(i) for i in x] if isinstance(x, (list, tuple)) else x

    def wrapper(**kwargs):
        start, sent = time.time(), plain(kwargs.get("input"))
        reply = error = None
        try:
            reply = call(**kwargs)
            return reply
        except Exception as exc:
            error = str(exc)
            raise
        finally:
            with open(path, "a") as f:
                f.write(json.dumps({"call": name, "seconds": round(time.time() - start, 1),
                                    "instructions": kwargs.get("instructions"), "input": sent,
                                    "extra_body": kwargs.get("extra_body"),
                                    "status": getattr(reply, "status", None), "error": error,
                                    "output": plain(reply.output) if reply else None}, default=str) + "\n")
    return wrapper


def with_final_turn(parse):
    """Add FINAL_TURN unless the conversation already ends with a user message."""
    def wrapper(**kwargs):
        last = kwargs["input"][-1]
        if not (isinstance(last, dict) and last.get("role") == "user"):
            kwargs["input"] = [*kwargs["input"], FINAL_TURN]
        return parse(**kwargs)
    return wrapper


class RequestSeeds:
    """A different, repeatable sampling seed for every request of an evaluation seed.

    vLLM starts its random generator at 0 each time the server starts. Without this, the first seed of every job
    gives the same answers (20 Dec 2026: seed 1 of one job was a copy of seed 0 of the job before).
    """
    def __init__(self):
        self.start(0)

    def start(self, seed):
        self.numbers = itertools.count(seed * 1_000_000)

    def hook(self, evaluate_sequence):  # DAAAM calls evaluate_sequence(..., seed, output_path) once per seed
        def wrapper(seq_id, dsg_path, sg, agent, samples, seed, output_path):
            self.start(seed)
            return evaluate_sequence(seq_id, dsg_path, sg, agent, samples, seed, output_path)
        return wrapper


def with_vllm_fields(call, thinking_budget, seeds):
    """Add request fields that are not part of OpenAI's API; they travel in extra_body."""
    def wrapper(**kwargs):
        body = {}
        if thinking_budget:
            body["thinking_token_budget"] = thinking_budget
        if seeds:
            body["seed"] = next(seeds.numbers)
        return call(**kwargs, extra_body=body)
    return wrapper


def with_temperature(call, temperature):
    """Send a sampling temperature (DAAAM sends none, so vLLM would use the model's defaults)."""
    def wrapper(**kwargs):
        kwargs.setdefault("temperature", temperature)
        return call(**kwargs)
    return wrapper


def client_factory(create_client, timeout=None, thinking_budget=0, trace=None, final_turn=False, seeds=None,
                   temperature=None):
    """DAAAM's create_client with another timeout, a trace file and, for vLLM, a thinking budget, seeds, FINAL_TURN
    and a fixed temperature."""
    def create(provider):
        client = create_client(provider, **({"timeout": timeout} if timeout else {}))
        if trace:       # innermost, so it records what is really sent
            client.responses.create = traced(client.responses.create, "create", trace)
            client.responses.parse = traced(client.responses.parse, "parse", trace)
        if thinking_budget or seeds:
            client.responses.create = with_vllm_fields(client.responses.create, thinking_budget, seeds)
            client.responses.parse = with_vllm_fields(client.responses.parse, thinking_budget, seeds)
        if temperature is not None:   # outside the trace, so the trace shows it
            client.responses.create = with_temperature(client.responses.create, temperature)
            client.responses.parse = with_temperature(client.responses.parse, temperature)
        if final_turn:
            client.responses.parse = with_final_turn(client.responses.parse)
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
    p.add_argument("--final-turn", action="store_true",
                   help="end DAAAM's final structured-answer call with a user message (needed for Qwen3.8)")
    p.add_argument("--send-seed", action="store_true",
                   help="vLLM only: derive each request's sampling seed from the evaluation seed")
    p.add_argument("--trace", type=Path, help="append every LLM request and reply to this JSONL file")
    p.add_argument("--temperature", type=float,
                   help="sampling temperature of every request (0 = greedy, repeatable answers); default: not sent")
    a, dsg_args = p.parse_known_args()

    spec = importlib.util.spec_from_file_location("eval_navqa", a.daaam_dir / "scripts" / "eval_navqa.py")
    ev = importlib.util.module_from_spec(spec)
    sys.modules["eval_navqa"] = ev      # dataclasses look the module up while it is being executed
    spec.loader.exec_module(ev)
    ev.MODEL_NAME = a.model
    ev.JUDGE_MODEL = a.model            # judge is off by default (JUDGE_TEXT_ANSWERS=False); set for safety
    ev.SEEDS = tuple(int(s) for s in a.seeds.split(","))
    ev.OUTPUT_DIR = a.out.resolve()
    if a.timeout or a.thinking_budget or a.trace or a.final_turn or a.send_seed or a.temperature is not None:
        from daaam.scene_understanding import services
        seeds = RequestSeeds() if a.send_seed else None
        if seeds:
            ev.evaluate_sequence = seeds.hook(ev.evaluate_sequence)
        services.create_client = client_factory(services.create_client, a.timeout, a.thinking_budget, a.trace,
                                                a.final_turn, seeds, a.temperature)
    if a.questions:
        # load_questions() reads QUESTIONS_DIR / <seq> / QUESTION_FILE; joining an absolute path gives that path.
        ev.QUESTION_FILE = str(a.questions.resolve())
        print(f"questions {ev.QUESTION_FILE}", flush=True)
    print(f"model {ev.MODEL_NAME}, seeds {ev.SEEDS}, results -> {ev.OUTPUT_DIR}"
          + (f", temperature {a.temperature:g}" if a.temperature is not None else ""), flush=True)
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
