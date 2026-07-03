"""Console REPL that turns a plain-English description into a saved program, using AirLLM.

Type a description of the program you want; the model replies with a code block,
which gets printed and optionally saved to the generated/ folder. Type ':quit' to exit.
"""
import os
import re
import time

import torch
from airllm import AutoModel

MODEL_NAME = os.environ.get("AIRLLM_MODEL", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
MAX_NEW_TOKENS = int(os.environ.get("AIRLLM_MAX_NEW_TOKENS", "1024"))
OUTPUT_DIR = "generated"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SYSTEM_PROMPT = (
    "You are a coding assistant. Given a task description, respond with a single "
    "fenced code block containing a complete, runnable program. Do not include any "
    "explanation before or after the code block."
)

CODE_BLOCK_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.DOTALL)


def extract_code(text):
    match = CODE_BLOCK_RE.search(text)
    return match.group(1).strip() if match else text.strip()


def build_prompt(model, task):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]
    return model.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def generate_code(model, task):
    prompt = build_prompt(model, task)
    inputs = model.tokenizer(
        prompt,
        return_tensors="pt",
        return_attention_mask=True,
        truncation=True,
        max_length=4096,
        padding=False,
    )
    input_ids = inputs["input_ids"].to(DEVICE)
    attention_mask = inputs["attention_mask"].to(DEVICE)

    generation_output = model.generate(
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=MAX_NEW_TOKENS,
        use_cache=True,
        return_dict_in_generate=True,
    )

    new_tokens = generation_output.sequences[0][input_ids.shape[1]:]
    text = model.tokenizer.decode(new_tokens, skip_special_tokens=True)
    return extract_code(text)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading {MODEL_NAME} with AirLLM (first run downloads and shards the model)...")
    model = AutoModel.from_pretrained(MODEL_NAME)

    print("\nDescribe a program you want. Type ':quit' to exit.\n")
    counter = 0
    while True:
        try:
            task = input("prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not task:
            continue
        if task in (":quit", ":exit"):
            break

        start = time.time()
        code = generate_code(model, task)
        elapsed = time.time() - start
        print(f"\n--- generated in {elapsed:.1f}s ---\n{code}\n")

        counter += 1
        default_name = f"program_{counter}.py"
        answer = input(f"save as [{default_name}, or 'n' to skip]: ").strip()
        if answer.lower() in ("n", "no"):
            continue

        filename = answer or default_name
        path = os.path.join(OUTPUT_DIR, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        print(f"saved to {path}\n")


if __name__ == "__main__":
    main()
