"""`mundo render` on GPUs too small for the text encoder.

MiniMax-H3's text encoder needs 51.5 GB, more than one A40 has (48 GB). This runs Mundo's own command unchanged, except
that the encoder's layers are spread over two GPUs: the first SPLIT layers on cuda:0, the rest on cuda:1. The numbers
it computes are the same. Everything else (arguments, pipeline, sampler) is Mundo's.
PREPARE_ONLY=1 stops before the video model (a test that needs only two GPUs).

  PYTHONPATH=<Mundo> python scripts/mundo/render.py render --config CONFIG --world WORLD --trajectory T.json --out OUT
"""

import os
import sys

import torch

SPLIT = int(os.environ.get("TEXT_ENCODER_SPLIT", 20))  # of 50 layers; the video VAE (5 GB) is on cuda:0 too


def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, (tuple, list)):
        return type(value)(move(v, device) for v in value)
    return value


def split_layers(model, first, second, split):
    """Put layers `split` and later of a Qwen3VLModel on `second` and everything else on `first`."""
    layers = model.language_model.layers

    def to_second(module, args, kwargs):  # every such layer: masks and position embeddings come from `first`
        return move(args, second), {k: move(v, second) for k, v in kwargs.items()}

    for layer in layers[split:]:
        layer.to(second)
        layer.register_forward_pre_hook(to_second, with_kwargs=True)
    for layer in layers[:split]:
        layer.to(first)
    for name, module in model.named_children():
        if name != "language_model":
            module.to(first)
    for name, module in model.language_model.named_children():
        if name != "layers":
            module.to(first)
    return model


def patch():
    import mundo.render.conditions as conditions

    load = conditions.load_h3_text_encoder

    def load_split(path, *, device, **kwargs):
        first = torch.device(device)
        second = torch.device("cuda", first.index + 1)
        model = split_layers(load(path, device="cpu", **kwargs), first, second, SPLIT)
        used = [f"{torch.cuda.memory_allocated(d) / 1e9:.1f} GB" for d in (first, second)]
        print(f"text encoder: layers 0-{SPLIT - 1} on {first}, the rest on {second}; {' + '.join(used)}", flush=True)
        return model

    conditions.load_h3_text_encoder = load_split


def stop_before_sampling():
    import mundo.render.pipeline as pipeline

    def stop(out, *args, **kwargs):
        peak = [f"{torch.cuda.max_memory_allocated(d) / 1e9:.1f} GB" for d in range(torch.cuda.device_count())]
        print(f"prepared, not sampled: {out}; peak {' + '.join(peak)}", flush=True)
        sys.exit(0)  # Mundo keeps the work folder

    pipeline.sample = stop


if __name__ == "__main__":
    import mundo  # noqa: F401  (selects Mesa before MuJoCo loads)
    from mundo.cli import main

    patch()
    if os.environ.get("PREPARE_ONLY") == "1":
        stop_before_sampling()
    main(sys.argv[1:])
