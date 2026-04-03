"""
LongBench End-to-End Evaluation.

Reproduces the LongBench results from Section 6 of:
"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
(Zandieh et al., ICLR 2026, arXiv:2504.19874)

Paper claim (Table 1):
  Model: Llama-3.1-8B-Instruct on LongBench
  TurboQuant [3-bit] >= FP16 baseline score − 0.5 points (aggregated)
  TurboQuant [3-bit] >= KIVI [4-bit] on all sub-tasks
  TurboQuant [2.5-bit] shows only marginal degradation vs FP16

Usage:
    python benchmarks/longbench.py --model meta-llama/Llama-3.1-8B-Instruct --bits 3
    python benchmarks/longbench.py --model meta-llama/Llama-3.1-8B-Instruct --bits 4 --baseline
    python benchmarks/longbench.py --model Qwen/Qwen2.5-7B-Instruct --bits 3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# Seeding for reproducibility (Section 10 hard constraint)
torch.manual_seed(42)
np.random.seed(42)

# ─── LongBench task definitions ───────────────────────────────────────────────

LONGBENCH_TASKS = {
    "narrativeqa": {
        "description": "NarrativeQA: reading comprehension over books/movies",
        "metric": "f1",
        "avg_tokens": 18_000,
    },
    "qasper": {
        "description": "Qasper: question answering over scientific papers",
        "metric": "f1",
        "avg_tokens": 3_600,
    },
    "multifieldqa_en": {
        "description": "MultifieldQA: multi-document QA",
        "metric": "f1",
        "avg_tokens": 4_600,
    },
    "hotpotqa": {
        "description": "HotpotQA: multi-hop reasoning",
        "metric": "f1",
        "avg_tokens": 9_100,
    },
    "2wikimqa": {
        "description": "2WikiMultiHopQA: two-hop entity chains",
        "metric": "f1",
        "avg_tokens": 4_900,
    },
    "gov_report": {
        "description": "GovReport: government report summarization",
        "metric": "rouge-l",
        "avg_tokens": 8_700,
    },
    "qmsum": {
        "description": "QMSum: query-based meeting summarization",
        "metric": "rouge-l",
        "avg_tokens": 14_000,
    },
    "passage_count": {
        "description": "PassageCount: counting instances in long doc",
        "metric": "accuracy",
        "avg_tokens": 11_000,
    },
    "lcc": {
        "description": "LCC: code completion with long context",
        "metric": "edit_sim",
        "avg_tokens": 1_400,
    },
    "repobench-p": {
        "description": "RepoBench-P: repository-level code completion",
        "metric": "edit_sim",
        "avg_tokens": 4_200,
    },
}


def compute_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 score between prediction and ground truth."""
    pred_tokens = set(prediction.lower().split())
    gt_tokens = set(ground_truth.lower().split())
    if not pred_tokens or not gt_tokens:
        return float(prediction.strip() == ground_truth.strip())
    common = pred_tokens & gt_tokens
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_rouge_l(prediction: str, reference: str) -> float:
    """Approximate ROUGE-L using LCS length ratio."""
    p_words = prediction.lower().split()
    r_words = reference.lower().split()
    if not p_words or not r_words:
        return 0.0

    # DP LCS
    m, n = len(p_words), len(r_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if p_words[i-1] == r_words[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    lcs = dp[m][n]
    precision = lcs / m if m > 0 else 0
    recall = lcs / n if n > 0 else 0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_edit_sim(prediction: str, reference: str) -> float:
    """Approximate edit similarity (1 - edit_distance/max_len)."""
    if prediction == reference:
        return 1.0
    m, n = len(prediction), len(reference)
    if m == 0 and n == 0:
        return 1.0
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        new_dp = [i] + [0] * n
        for j in range(1, n + 1):
            if prediction[i-1] == reference[j-1]:
                new_dp[j] = dp[j-1]
            else:
                new_dp[j] = 1 + min(dp[j], new_dp[j-1], dp[j-1])
        dp = new_dp
    edit_dist = dp[n]
    return 1.0 - edit_dist / max(m, n)


# ─── Model inference helpers ──────────────────────────────────────────────────

def load_model_and_tokenizer(model_id: str, device: str = "auto"):
    """Load HuggingFace model and tokenizer."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        raise ImportError("transformers not installed. pip install transformers>=4.40")

    print(f"Loading tokenizer: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    print(f"Loading model: {model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def run_inference(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    past_key_values=None,
) -> str:
    """Run single-example inference and return generated text."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=32768)
    inputs = {k: v.to(next(model.parameters()).device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            past_key_values=past_key_values,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    input_len = inputs["input_ids"].shape[1]
    generated = tokenizer.decode(outputs[0, input_len:], skip_special_tokens=True)
    return generated.strip()


# ─── Main evaluation loop ─────────────────────────────────────────────────────

def evaluate_task(
    model,
    tokenizer,
    task_name: str,
    task_data: List[Dict],
    bits: int,
    use_turboquant: bool,
    max_examples: int = 50,
) -> Dict[str, float]:
    """Evaluate one LongBench task with or without TurboQuant compression."""
    task_info = LONGBENCH_TASKS.get(task_name, {})
    metric = task_info.get("metric", "f1")

    if use_turboquant:
        from turboquant import TurboQuantCache
        cache = TurboQuantCache(bits=bits, algo="prod", asymmetric=True)
    else:
        cache = None

    scores = []
    for i, example in enumerate(task_data[:max_examples]):
        prompt = example.get("input", example.get("prompt", ""))
        reference = example.get("answers", example.get("answer", [""]))[0]
        if isinstance(reference, list):
            reference = reference[0]

        try:
            prediction = run_inference(
                model, tokenizer, prompt,
                past_key_values=cache,
                max_new_tokens=50,
            )
        except Exception as e:
            print(f"  [Example {i}] Inference failed: {e}")
            prediction = ""

        # Compute metric
        if metric == "f1":
            score = compute_f1(prediction, reference)
        elif metric == "rouge-l":
            score = compute_rouge_l(prediction, reference)
        elif metric == "accuracy":
            score = float(reference.strip().lower() in prediction.strip().lower())
        else:  # edit_sim
            score = compute_edit_sim(prediction, reference)

        scores.append(score)

        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{min(max_examples, len(task_data))}] Mean {metric}: {np.mean(scores):.3f}")

    return {
        "mean": float(np.mean(scores)) if scores else 0.0,
        "std": float(np.std(scores)) if scores else 0.0,
        "n": len(scores),
        "metric": metric,
    }


def run_longbench(
    model_id: str,
    bits: int = 3,
    baseline: bool = False,
    tasks: Optional[List[str]] = None,
    max_examples: int = 50,
    dataset_path: Optional[str] = None,
    device: str = "auto",
):
    """
    Run LongBench evaluation with TurboQuant KV cache compression.

    Args:
        model_id: HuggingFace model ID.
        bits: Bits per coordinate for quantization.
        baseline: If True, run FP16 baseline instead.
        tasks: List of task names (default: all 10 tasks).
        max_examples: Max examples per task.
        dataset_path: Local LongBench dataset path (auto-downloads if None).
        device: Device map for model loading.
    """
    tasks = tasks or list(LONGBENCH_TASKS.keys())

    print("=" * 70)
    print(f"LongBench Evaluation — {'FP16 Baseline' if baseline else f'TurboQuant {bits}-bit'}")
    print(f"Model: {model_id}")
    print(f"Tasks: {tasks}")
    print("=" * 70)

    model, tokenizer = load_model_and_tokenizer(model_id, device)

    # Load dataset
    try:
        from datasets import load_dataset
        dataset = load_dataset("THUDM/LongBench", trust_remote_code=True)
    except Exception as e:
        print(f"Warning: Could not load LongBench dataset: {e}")
        print("Creating synthetic evaluation data for testing...")
        dataset = None

    all_results = {}
    for task in tasks:
        print(f"\n[Task: {task}]")
        if dataset is not None and task in dataset:
            task_data = list(dataset[task])
        else:
            # Synthetic fallback for testing
            task_data = [
                {"input": f"Context: The {task} answer is 42. Question: What is the answer?",
                 "answers": ["42"]}
            ] * max_examples

        results = evaluate_task(
            model, tokenizer, task, task_data,
            bits=bits, use_turboquant=not baseline,
            max_examples=max_examples,
        )
        all_results[task] = results
        print(f"  {task}: {results['mean']:.3f} ± {results['std']:.3f} "
              f"({results['metric']}, n={results['n']})")

    # Aggregate
    avg_score = np.mean([r["mean"] for r in all_results.values()])
    print("\n" + "=" * 70)
    print(f"Aggregate Score: {avg_score:.3f}")
    print("=" * 70)

    return all_results, avg_score


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="LongBench evaluation with TurboQuant")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct",
                        help="HuggingFace model ID")
    parser.add_argument("--bits", type=int, default=3,
                        choices=[2, 3, 4], help="Bits per coordinate")
    parser.add_argument("--baseline", action="store_true",
                        help="Run FP16 baseline (no compression)")
    parser.add_argument("--tasks", nargs="+", default=None,
                        choices=list(LONGBENCH_TASKS.keys()),
                        help="Tasks to evaluate (default: all)")
    parser.add_argument("--max-examples", type=int, default=50,
                        help="Max examples per task")
    parser.add_argument("--dataset-path", type=str, default=None,
                        help="Local LongBench path (auto-downloads if not set)")
    parser.add_argument("--device", default="auto",
                        help="Device map for model")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results JSON to this path")
    args = parser.parse_args()

    results, avg = run_longbench(
        model_id=args.model,
        bits=args.bits,
        baseline=args.baseline,
        tasks=args.tasks,
        max_examples=args.max_examples,
        dataset_path=args.dataset_path,
        device=args.device,
    )

    if args.output:
        with open(args.output, "w") as f:
            json.dump({"results": results, "avg": avg, "args": vars(args)}, f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
