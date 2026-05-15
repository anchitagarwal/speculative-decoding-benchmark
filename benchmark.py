"""
Speculative Decoding Benchmark
-------------------------------
Compares autoregressive baseline vs speculative decoding across 3 prompt categories.

Usage:
    python src/benchmark.py

Results saved to results/benchmark_<timestamp>.json
"""

import json
import time
import argparse
import logging
from pathlib import Path
from datetime import datetime

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from prompts import CATEGORIES
from speculative import speculative_decode

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Model config ──────────────────────────────────────────────────────────────
# Qwen2.5 family: same tokenizer/vocab, ungated on HuggingFace, runs on 12GB VRAM
TARGET_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DRAFT_MODEL  = "Qwen/Qwen2.5-0.5B-Instruct"

# Why Qwen2.5?
#   - Same tokenizer across sizes (required for spec decoding)
#   - Ungated: no HuggingFace access token needed
#   - 3B + 0.5B fits in 12GB VRAM with headroom
#   - Instruction-tuned: gives coherent chat completions

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.bfloat16   # bfloat16 is stable on RTX 3060 and saves VRAM vs float32


def load_models(target_id: str, draft_id: str):
    """Load target and draft models onto GPU."""
    log.info(f"Loading tokenizer from {target_id}")
    tokenizer = AutoTokenizer.from_pretrained(target_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    log.info(f"Loading target model: {target_id}")
    target = AutoModelForCausalLM.from_pretrained(
        target_id,
        torch_dtype=DTYPE,
        device_map="auto",         # auto-places layers across available VRAM
    )
    target.eval()

    log.info(f"Loading draft model: {draft_id}")
    draft = AutoModelForCausalLM.from_pretrained(
        draft_id,
        torch_dtype=DTYPE,
        device_map="auto",
    )
    draft.eval()

    target = torch.compile(target, mode="reduce-overhead")
    draft = torch.compile(draft, mode="reduce-overhead")

    log.info(f"Models loaded. Device: {DEVICE}")
    return tokenizer, target, draft


def build_prompt(tokenizer, user_message: str) -> str:
    """Format a user message using the model's chat template."""
    messages = [{"role": "user", "content": user_message}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def run_baseline(model, tokenizer, input_ids: torch.Tensor, max_new_tokens: int) -> dict:
    """
    Standard autoregressive generation.
    One forward pass per token. This is the baseline we're trying to beat.
    """
    start = time.perf_counter()

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,          # greedy — matches our greedy spec decoding
            pad_token_id=tokenizer.eos_token_id,
        )

    elapsed = time.perf_counter() - start
    generated_ids = output_ids[:, input_ids.shape[1]:]
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    n_tokens = generated_ids.shape[1]

    return {
        "method": "baseline",
        "generated_text": generated_text,
        "tokens_generated": n_tokens,
        "elapsed_sec": elapsed,
        "tokens_per_sec": n_tokens / elapsed if elapsed > 0 else 0,
    }


def run_speculative(target_model, draft_model, tokenizer, input_ids: torch.Tensor,
                    max_new_tokens: int, k: int) -> dict:
    """
    Speculative decoding generation.
    Draft proposes K tokens, target verifies in one pass.
    """
    start = time.perf_counter()

    result = speculative_decode(
        target_model=target_model,
        draft_model=draft_model,
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        num_speculative_tokens=k,
        greedy=True,
        eos_token_id=tokenizer.eos_token_id,
    )

    elapsed = time.perf_counter() - start
    generated_text = tokenizer.decode(result.generated_ids[0], skip_special_tokens=True)

    return {
        "method": "speculative",
        "generated_text": generated_text,
        "tokens_generated": result.total_tokens,
        "elapsed_sec": elapsed,
        "tokens_per_sec": result.total_tokens / elapsed if elapsed > 0 else 0,
        "acceptance_rate": result.acceptance_rate,
        "avg_tokens_per_step": result.avg_tokens_per_step,
        "num_steps": result.num_steps,
        "total_draft_tokens": result.total_draft_tokens,
        "k": k,
    }


def check_output_equivalence(baseline_text: str, spec_text: str) -> bool:
    """
    Lossless verification: greedy spec decoding should produce identical output
    to greedy baseline. Logs a warning if they differ (indicates a bug).
    """
    # Normalize whitespace for comparison
    return baseline_text.strip() == spec_text.strip()


def benchmark(
    categories: list[str] = None,
    max_new_tokens: int = 150,
    k: int = 5,
    max_prompts_per_category: int = None,
    output_dir: str = "results",
):
    """Run the full benchmark and save results."""

    categories = categories or list(CATEGORIES.keys())
    tokenizer, target_model, draft_model = load_models(TARGET_MODEL, DRAFT_MODEL)

    all_results = []
    summary = {}

    for category in categories:
        prompts = CATEGORIES[category]
        if max_prompts_per_category:
            prompts = prompts[:max_prompts_per_category]

        log.info(f"\n{'='*60}")
        log.info(f"Category: {category.upper()} ({len(prompts)} prompts)")
        log.info(f"{'='*60}")

        cat_results = []

        for i, prompt in enumerate(prompts):
            log.info(f"  [{i+1}/{len(prompts)}] {prompt[:60]}...")

            # Tokenize
            formatted = build_prompt(tokenizer, prompt)
            input_ids = tokenizer(formatted, return_tensors="pt").input_ids.to(DEVICE)

            # Baseline
            baseline = run_baseline(target_model, tokenizer, input_ids, max_new_tokens)

            # Speculative decoding
            spec = run_speculative(target_model, draft_model, tokenizer,
                                   input_ids, max_new_tokens, k)

            # Equivalence check (greedy should be identical)
            equivalent = check_output_equivalence(baseline["generated_text"],
                                                  spec["generated_text"])
            if not equivalent:
                log.warning(f"    Output mismatch on prompt {i+1}!")
                log.warning(f"    Baseline: {baseline['generated_text'][:100]}")
                log.warning(f"    Speculative: {spec['generated_text'][:100]}")

            speedup = spec["tokens_per_sec"] / max(baseline["tokens_per_sec"], 1e-8)

            result = {
                "category": category,
                "prompt": prompt,
                "prompt_tokens": input_ids.shape[1],
                "baseline": baseline,
                "speculative": spec,
                "speedup": speedup,
                "outputs_equivalent": equivalent,
            }
            cat_results.append(result)
            all_results.append(result)

            log.info(f"    Baseline:     {baseline['tokens_per_sec']:.1f} tok/s "
                     f"({baseline['tokens_generated']} tokens in {baseline['elapsed_sec']:.2f}s)")
            log.info(f"    Speculative:  {spec['tokens_per_sec']:.1f} tok/s "
                     f"(accept_rate={spec['acceptance_rate']:.2%}, "
                     f"speedup={speedup:.2f}x)")
            log.info(f"    Equivalent:   {equivalent}")

        # Category summary
        avg_speedup = sum(r["speedup"] for r in cat_results) / len(cat_results)
        avg_acceptance = sum(r["speculative"]["acceptance_rate"] for r in cat_results) / len(cat_results)
        avg_baseline_tps = sum(r["baseline"]["tokens_per_sec"] for r in cat_results) / len(cat_results)
        avg_spec_tps = sum(r["speculative"]["tokens_per_sec"] for r in cat_results) / len(cat_results)

        summary[category] = {
            "num_prompts": len(cat_results),
            "avg_speedup": avg_speedup,
            "avg_acceptance_rate": avg_acceptance,
            "avg_baseline_tokens_per_sec": avg_baseline_tps,
            "avg_speculative_tokens_per_sec": avg_spec_tps,
        }

        log.info(f"\n  {category.upper()} SUMMARY:")
        log.info(f"    Avg speedup:        {avg_speedup:.2f}x")
        log.info(f"    Avg acceptance rate: {avg_acceptance:.2%}")

    # Save results
    output = {
        "metadata": {
            "target_model": TARGET_MODEL,
            "draft_model": DRAFT_MODEL,
            "device": DEVICE,
            "dtype": str(DTYPE),
            "max_new_tokens": max_new_tokens,
            "k": k,
            "timestamp": datetime.now().isoformat(),
        },
        "summary": summary,
        "results": all_results,
    }

    Path(output_dir).mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(output_dir) / f"benchmark_{ts}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    log.info(f"\nResults saved to {out_path}")
    print_summary(summary)
    return output


def print_summary(summary: dict):
    print("\n" + "="*60)
    print("BENCHMARK SUMMARY")
    print("="*60)
    print(f"{'Category':<12} {'Speedup':>10} {'Accept Rate':>14} {'Base tok/s':>12} {'Spec tok/s':>12}")
    print("-"*60)
    for cat, s in summary.items():
        print(f"{cat:<12} {s['avg_speedup']:>9.2f}x "
              f"{s['avg_acceptance_rate']:>13.1%} "
              f"{s['avg_baseline_tokens_per_sec']:>11.1f} "
              f"{s['avg_speculative_tokens_per_sec']:>11.1f}")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Speculative decoding benchmark")
    parser.add_argument("--categories", nargs="+", default=None,
                        help="Categories to benchmark (factual reasoning code)")
    parser.add_argument("--max-new-tokens", type=int, default=150)
    parser.add_argument("--k", type=int, default=5,
                        help="Draft tokens per speculative step")
    parser.add_argument("--max-prompts", type=int, default=None,
                        help="Limit prompts per category (useful for quick test)")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    benchmark(
        categories=args.categories,
        max_new_tokens=args.max_new_tokens,
        k=args.k,
        max_prompts_per_category=args.max_prompts,
        output_dir=args.output_dir,
    )
