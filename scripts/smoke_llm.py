#!/usr/bin/env python3
"""Check that a vLLM server handles the three kinds of request DAAAM's evaluation sends.

Runs inside the DAAAM image, so it uses the same openai client as the evaluation, and follows the calls in
daaam/scene_understanding/services.py. Address and key come from OPENAI_BASE_URL and OPENAI_API_KEY.

  1. plain answer       responses.create
  2. tool round trip    responses.create with a strict tool, run it, send the result back
  3. structured answer  responses.parse into a pydantic model (the final step of every question), as the
                        evaluation sends it to a local model; several times, because without FINAL_TURN
                        Qwen loses the position it found only in some of the calls
  4. thinking budget    a hard question with a tiny budget: the model must stop thinking and still answer

Exit code 0 only if all pass. Prints tokens/s, for estimating how long an evaluation takes.
"""
import argparse
import json
import sys
import time

from openai import OpenAI
from pydantic import BaseModel

from eval_navqa_model import FINAL_TURN

TOOL = {
    "type": "function",
    "name": "get_objects_in_radius",
    "description": "List the objects within a radius around a 3D position.",
    "parameters": {
        "type": "object",
        "properties": {
            "position": {"type": "array", "items": {"type": "number"}, "description": "[x, y, z] in metres"},
            "radius": {"type": "number", "description": "radius in metres"},
        },
        "required": ["position", "radius"],
        "additionalProperties": False,
    },
    "strict": True,
}
TOOL_RESULT = {"objects": [{"description": "a brown horse sculpture", "position": [12.5, -3.0, 0.4]}]}


class LocationResponse(BaseModel):  # same fields as DAAAM's
    reasoning: str
    answer: list[float]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    a = p.parse_args()
    client = OpenAI(timeout=900, max_retries=0)
    print(f"server {client.base_url}, models {[m.id for m in client.models.list()]}")
    tokens, seconds = 0, 0.0

    def timed(fn, **kwargs):
        nonlocal tokens, seconds
        start = time.time()
        r = fn(model=a.model, **kwargs)
        dt = time.time() - start
        tokens += r.usage.output_tokens
        seconds += dt
        print(f"   {[i.type for i in r.output]}  in {r.usage.input_tokens}, out {r.usage.output_tokens} "
              f"(thinking {r.usage.output_tokens_details.reasoning_tokens}), {dt:.1f} s")
        return r

    print("1. plain answer")
    r = timed(client.responses.create, instructions="Answer with one word.", input="What is the capital of France?")
    print(f"   -> {r.output_text.strip()!r}")
    assert "paris" in r.output_text.lower(), "wrong or empty answer"

    print("2. tool round trip")
    system = "You answer questions about a scene a robot mapped. Use the tools to look things up."
    messages = [{"role": "user", "content": "You are at [10.0, -2.0, 0.0]. Where is the horse sculpture, within 10 m?"}]
    r = timed(client.responses.create, instructions=system, input=messages, tools=[TOOL], tool_choice="auto")
    calls = [i for i in r.output if i.type == "function_call"]
    assert calls, f"no tool call; the server returned text: {r.output_text[:300]!r}"
    messages += r.output
    for call in calls:
        args = json.loads(call.arguments)
        print(f"   -> {call.name}({args})")
        assert call.name == TOOL["name"] and set(args) == {"position", "radius"}, "wrong tool arguments"
        assert isinstance(args["position"], list) and isinstance(args["radius"], (int, float)), "wrong argument types"
        messages.append({"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(TOOL_RESULT)})
    r = timed(client.responses.create, instructions=system, input=messages, tools=[TOOL], tool_choice="auto")
    assert not any(i.type == "function_call" for i in r.output), "called the tool again instead of answering"
    print(f"   -> {r.output_text.strip()[:200]!r}")

    print("3. structured answer, 5 times")
    final_input = [messages[0], *r.output, FINAL_TURN]
    for _ in range(5):
        r = timed(client.responses.parse, instructions="Respond only in the given format: reasoning, answer ([x, y, z]).",
                  input=final_input, text_format=LocationResponse)
        print(f"   -> {r.output_parsed}")
        assert r.output_parsed is not None and len(r.output_parsed.answer) == 3, "no valid structured answer"
        assert abs(r.output_parsed.answer[0] - 12.5) < 0.1, "position not taken from the tool result"

    print("4. thinking budget of 100 tokens")
    r = timed(client.responses.create, input="How many prime numbers are there between 1000 and 1100? Check every one.",
              extra_body={"thinking_token_budget": 100})
    thinking = r.usage.output_tokens_details.reasoning_tokens
    print(f"   -> {r.output_text.strip()[:150]!r}")
    assert thinking <= 200, f"budget ignored: {thinking} thinking tokens"
    assert r.output_text.strip(), "no answer after the budget ran out"

    print(f"OK: all passed, {tokens / seconds:.1f} output tokens/s (including prompt processing)")


if __name__ == "__main__":
    sys.exit(main())
