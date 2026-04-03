"""
Needle-in-Haystack (NIAH) Benchmark.

Reproduces NIAH results from Section 6 of:
"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
(Zandieh et al., ICLR 2026, arXiv:2504.19874)

Paper claim (Table 2):
  Model: Gemma-7B on Needle-in-Haystack (NIAH)
  TurboQuant [3-bit]: 100% recall at ALL context lengths (1K to 128K tokens)
  PolarQuant [3-bit]: near-perfect (≥98%) recall
  Both beat KIVI [4-bit] on long contexts

The NIAH task: a short "needle" fact is hidden at a specific depth inside
a long "haystack" document. The model must retrieve the exact fact.

Usage:
    python benchmarks/needle.py --model google/gemma-7b-it --bits 3
    python benchmarks/needle.py --model google/gemma-7b-it --bits 3 --baseline
    python benchmarks/needle.py --model meta-llama/Llama-3.1-8B-Instruct --bits 3
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# ─── NIAH task parameters ─────────────────────────────────────────────────────

# Context lengths to evaluate (tokens, approximately)
CONTEXT_LENGTHS = [1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 64_000, 128_000]

# Needle depths (how far into the haystack the needle is placed)
NEEDLE_DEPTHS = [0.1, 0.25, 0.5, 0.75, 0.9]  # fraction from start

# The needle fact to inject
NEEDLE_TEMPLATE = (
    "The secret magic number is: {secret}. "
    "This is the answer to the question about the magic number."
)

# The question to ask
QUESTION_TEMPLATE = "Based on the document above, what is the secret magic number?"

# Haystack: lorem-ipsum style filler text
HAYSTACK_SENTENCE = (
    "The grass was greener. The light was softer. "
    "The nights were longer. The wind was warmer. "
    "The birds were singing. "
)

HAYSTACK_WORDS_PER_TOKEN = 0.75  # approximate tokens/word ratio


def make_haystack(n_tokens: int) -> str:
    """Generate ~n_tokens of filler text."""
    n_words = int(n_tokens / HAYSTACK_WORDS_PER_TOKEN)
    sentences = [HAYSTACK_SENTENCE] * (n_words // len(HAYSTACK_SENTENCE.split()) + 1)
    text = " ".join(sentences)
    return " ".join(text.split()[:n_words])


def make_niah_prompt(
    context_length: int,
    depth: float,
    secret: str,
    tokenizer=None,
) -> Tuple[str, str]:
    """
    Build a NIAH prompt with the needle at the specified depth.

    Args:
        context_length: Target context length in tokens.
        depth: Where to place the needle (0=start, 1=end).
        secret: The secret value to insert.
        tokenizer: If provided, use for accurate token counting.

    Returns:
        (prompt, expected_answer) tuple.
    """
    needle = NEEDLE_TEMPLATE.format(secret=secret)

    # Build haystack of appropriate length
    n_haystack_tokens = context_length - 50  # reserve for needle + question
    haystack = make_haystack(n_haystack_tokens)

    # Split haystack at depth
    haystack_words = haystack.split()
    split_idx = int(len(haystack_words) * depth)
    before = " ".join(haystack_words[:split_idx])
    after = " ".join(haystack_words[split_idx:])

    # Assemble prompt
    document = f"{before}\n\n{needle}\n\n{after}"
    prompt = f"{document}\n\n{QUESTION_TEMPLATE}\n\nAnswer:"

    return prompt, secret


def extract_answer(generated: str) -> str:
    """Extract the numeric answer from model output."""
    import re
    # Try to find a number in the output
    numbers = re.findall(r'\b\d+\b', generated)
    if numbers:
        return numbers[0]
    return generated.strip()[:20]


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_niah(
    model,
    tokenizer,
    context_lengths: List[int],
    depths: List[float],
    bits: int,
    use_turboquant: bool,
    n_trials: int = 9,
) -> Dict:
    """
    Run NIAH evaluation across context lengths and depths.

    Args:
        model: HuggingFace model.
        tokenizer: Corresponding tokenizer.
        context_lengths: List of context lengths to test.
        depths: List of depths (fractions) to test.
        bits: TurboQuant bits (if use_turboquant=True).
        use_turboquant: Use TurboQuant compression.
        n_trials: Number of independent trials per (length, depth).

    Returns:
        Nested dict: results[length][depth] = {"correct": int, "total": int}
    """
    results = {}

    for ctx_len in context_lengths:
        results[ctx_len] = {}
        for depth in depths:
            correct = 0
            for trial in range(n_trials):
                torch.manual_seed(42 + trial)
                secret = str(random.randint(10_000, 99_999))

                prompt, expected = make_niah_prompt(ctx_len, depth, secret, tokenizer)

                if use_turboquant:
                    from turboquant import TurboQuantCache
                    cache = TurboQuantCache(bits=bits, algo="prod",
                                           protected_layers=2)
                else:
                    cache = None

                try:
                    inputs = tokenizer(
                        prompt, return_tensors="pt", truncation=True,
                        max_length=ctx_len + 200,
                    )
                    inputs = {k: v.to(next(model.parameters()).device)
                              for k, v in inputs.items()}

                    with torch.inference_mode():
                        out = model.generate(
                            **inputs,
                            max_new_tokens=20,
                            do_sample=False,
                            use_cache=True,
                            past_key_values=cache,
                            pad_token_id=tokenizer.eos_token_id,
                        )

                    input_len = inputs["input_ids"].shape[1]
                    generated = tokenizer.decode(out[0, input_len:], skip_special_tokens=True)
                    answer = extract_answer(generated)

                    if expected in answer:
                        correct += 1

                except Exception as e:
                    print(f"      Trial {trial}: error — {e}")

            results[ctx_len][depth] = {
                "correct": correct,
                "total": n_trials,
                "recall": correct / n_trials,
            }

            print(f"  ctx={ctx_len:7d} | depth={depth:.2f} | "
                  f"recall = {correct}/{n_trials} = {correct/n_trials:.1%}")

    return results


def summarize_results(results: Dict, method_name: str):
    """Print a summary table of NIAH results."""
    ctx_lengths = sorted(results.keys())
    depths = sorted(results[ctx_lengths[0]].keys()) if ctx_lengths else []

    print(f"\n{'='*70}")
    print(f"NIAH Results — {method_name}")
    print(f"{'='*70}")

    # Header
    header = f"{'Context':>12}" + "".join(f"  d={d:.1f}" for d in depths) + "  Overall"
    print(header)
    print("-" * len(header))

    for ctx in ctx_lengths:
        row = f"{ctx:12,}"
        recalls = []
        for d in depths:
            r = results[ctx][d]["recall"]
            recalls.append(r)
            row += f"  {r:5.1%}"
        overall = np.mean(recalls)
        row += f"  {overall:6.1%}"
        print(row)

    # Overall
    all_recalls = [
        results[ctx][d]["recall"]
        for ctx in ctx_lengths
        for d in depths
    ]
    print("-" * len(header))
    print(f"{'Overall':>12}" + "             " * len(depths) + f"  {np.mean(all_recalls):6.1%}")


# ─── Main ──────────────────────────────────────────────────────────────────────

def run_needle_benchmark(
    model_id: str,
    bits: int = 3,
    baseline: bool = False,
    context_lengths: Optional[List[int]] = None,
    depths: Optional[List[float]] = None,
    n_trials: int = 9,
    device: str = "auto",
    output: Optional[str] = None,
):
    """Run full NIAH benchmark."""
    context_lengths = context_lengths or CONTEXT_LENGTHS
    depths = depths or NEEDLE_DEPTHS

    print("=" * 70)
    mode = "FP16 Baseline" if baseline else f"TurboQuant {bits}-bit"
    print(f"Needle-in-Haystack Benchmark — {mode}")
    print(f"Model: {model_id}")
    print(f"Context lengths: {context_lengths}")
    print(f"Depths: {depths}")
    print(f"Trials per cell: {n_trials}")
    print("=" * 70)

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16,
            device_map=device, trust_remote_code=True,
        )
        model.eval()
    except Exception as e:
        print(f"Failed to load model: {e}")
        sys.exit(1)

    results = evaluate_niah(
        model, tokenizer,
        context_lengths=context_lengths,
        depths=depths,
        bits=bits,
        use_turboquant=not baseline,
        n_trials=n_trials,
    )

    summarize_results(results, f"{'FP16' if baseline else f'TurboQuant {bits}-bit'}")

    if output:
        with open(output, "w") as f:
            json.dump({"results": results, "model": model_id, "bits": bits,
                       "baseline": baseline}, f, indent=2)
        print(f"\nResults saved to: {output}")

    return results


def main():
    parser = argparse.ArgumentParser(description="NIAH benchmark with TurboQuant")
    parser.add_argument("--model", default="google/gemma-7b-it")
    parser.add_argument("--bits", type=int, default=3, choices=[2, 3, 4])
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--context-lengths", type=int, nargs="+", default=None)
    parser.add_argument("--depths", type=float, nargs="+", default=None)
    parser.add_argument("--n-trials", type=int, default=9)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    run_needle_benchmark(
        model_id=args.model, bits=args.bits,
        baseline=args.baseline,
        context_lengths=args.context_lengths,
        depths=args.depths,
        n_trials=args.n_trials,
        device=args.device, output=args.output,
    )


if __name__ == "__main__":
    main()
