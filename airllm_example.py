"""Minimal AirLLM example: run a model too big for your GPU by streaming it layer by layer.

See https://github.com/lyogavin/airllm
"""
import torch
from airllm import AutoModel

MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MAX_LENGTH = 128
MAX_NEW_TOKENS = 64

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# First run downloads the model and splits it into per-layer shards on disk
# (needs disk space roughly equal to the model size); later runs reuse the shards.
model = AutoModel.from_pretrained(MODEL_NAME)

input_text = ["Write a Python function that returns the nth Fibonacci number."]

input_tokens = model.tokenizer(
    input_text,
    return_tensors="pt",
    return_attention_mask=True,
    truncation=True,
    max_length=MAX_LENGTH,
    padding=False,
)

generation_output = model.generate(
    input_tokens["input_ids"].to(DEVICE),
    attention_mask=input_tokens["attention_mask"].to(DEVICE),
    max_new_tokens=MAX_NEW_TOKENS,
    use_cache=True,
    return_dict_in_generate=True,
)

output = model.tokenizer.decode(generation_output.sequences[0])
print(output)
