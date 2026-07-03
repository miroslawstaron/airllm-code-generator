# AirLLM examples

Two scripts using [AirLLM](https://github.com/lyogavin/airllm), which runs large models on
small GPUs by streaming them layer by layer instead of loading the whole model into VRAM.
Useful here since the local GPU (GTX 1650 Ti, 4GB) can't hold a 7B model normally.

## Setup

```
pip install -r requirements.txt
```

If you have an NVIDIA GPU, make sure `pip install torch` actually gave you a CUDA
build, not the CPU-only one (plain `pip install torch` on Windows can silently
resolve to CPU-only, which makes AirLLM fail with
`AssertionError: Torch not compiled with CUDA enabled`). Check with:

```
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If it prints `False` or a version ending in `+cpu`, reinstall with the CUDA index
matching your driver (CUDA 12.6 works with recent drivers):

```
pip install --index-url https://download.pytorch.org/whl/cu126 torch
```

First run of either script downloads the model from Hugging Face and splits it into
per-layer shards on disk (needs free disk space roughly equal to the model size).
Later runs reuse the shards and start faster.

## Files

- `airllm_example.py` - minimal single-prompt example straight from the AirLLM API.
- `code_generator.py` - a console REPL: type a description, get back a generated program,
  optionally save it to `generated/`.

## Running the code generator

```
python code_generator.py
```

Then at the `prompt>` line, describe what you want, e.g.:

```
prompt> a command-line tic-tac-toe game against a random-move opponent
```

Type `:quit` to exit.

## Configuration

- `AIRLLM_MODEL` env var - Hugging Face model id (default `Qwen/Qwen2.5-Coder-1.5B-Instruct`).
  AirLLM re-streams every layer from disk for each generated token, so on a 4GB card
  larger models (e.g. `Qwen/Qwen2.5-Coder-7B-Instruct`) can take many minutes even for
  a short response. The 1.5B default is picked for reasonable interactive speed.
- `AIRLLM_MAX_NEW_TOKENS` env var - max tokens per generated program (default `1024`).

To reduce memory further, pass `compression='4bit'` (or `'8bit'`) to
`AutoModel.from_pretrained(...)` in either script.
