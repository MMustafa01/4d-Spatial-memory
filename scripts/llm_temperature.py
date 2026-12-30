"""Fix the sampling temperature of every OpenAI-client request that does not set one itself.

DAAAM's QA agent, its judge and summarize_regions.py never send a temperature, so a local vLLM server samples
with the model's defaults (Qwen: temperature 0.6, top_p 0.95). For repeatable answers we send temperature 0
(greedy decoding) instead. The patch is on the client classes, so it covers every client DAAAM creates.

Two uses:
  import llm_temperature; llm_temperature.patch(0.0)                 (scripts/eval_navqa_model.py --temperature)
  python3 llm_temperature.py 0 scripts/summarize_regions.py --data-dir ...   (run a script with the patch)
"""
import functools
import os
import runpy
import sys


def patch(temperature: float):
    from openai.resources.responses import Responses
    targets = [(Responses, ("create", "parse"))]
    try:
        from openai.resources.chat.completions import Completions
        targets.append((Completions, ("create", "parse")))
    except ImportError:
        pass
    patched = []
    for cls, names in targets:
        for name in names:
            orig = getattr(cls, name, None)
            if orig is None or getattr(orig, "_llm_temperature", False):
                continue

            @functools.wraps(orig)
            def wrapper(self, *args, _orig=orig, **kwargs):
                kwargs.setdefault("temperature", temperature)
                return _orig(self, *args, **kwargs)
            wrapper._llm_temperature = True
            setattr(cls, name, wrapper)
            patched.append(f"{cls.__name__}.{name}")
    print(f"[llm_temperature] temperature={temperature:g} on {', '.join(patched)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("usage: llm_temperature.py <temperature> <script.py> [args...]")
    patch(float(sys.argv[1]))
    script = sys.argv[2]
    sys.argv = [script] + sys.argv[3:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name="__main__")
