# Speculative Decoding Benchmark

Benchmarking speculative decoding vs. autoregressive baseline across prompt categories on consumer hardware (RTX 3060 12GB). Speculative decoding lets a small "draft" model propose tokens that a larger "target" model verifies in a single forward pass, speeding up inference with mathematically identical output to running the target model alone.

**Models:** Qwen2.5-3B-Instruct (target) + Qwen2.5-0.5B-Instruct (draft)
**Hardware:** NVIDIA RTX 3060 12GB

---

## Status

The speculative decoding implementation, benchmark runner, and dashboard are complete and tested for correctness (see [Implementation Notes](#implementation-notes)). The full benchmark run across all 55 prompts has not been executed yet, so the results table below is not filled in. Run `python benchmark.py` to generate it (see [Setup](#setup)).

---

## Results

| Category | Avg Speedup | Avg Acceptance Rate | Baseline tok/s | Speculative tok/s |
|----------|-------------|--------------------:|---------------:|------------------:|
| factual | pending | pending | pending | pending |
| reasoning | pending | pending | pending | pending |
| code | pending | pending | pending | pending |

Run `python benchmark.py` and this table will populate from `results/benchmark_<timestamp>.json`.

---

## How Speculative Decoding Works

```
                    Draft Model (0.5B)
                         │
         K tokens proposed autoregressively
                         │
                         ▼
            ┌─────────────────────┐
            │  current_ids        │  ← prompt + accepted so far
            │  + draft_token_1    │
            │  + draft_token_2    │
            │  + ...              │
            │  + draft_token_K    │
            └─────────────────────┘
                         │
                ONE forward pass on Target Model (3B)
                         │
                         ▼
            For each draft token i:
              if greedy: accept if target_argmax == draft_token
              else:      accept with prob min(1, p_target/p_draft)
                         │
              ┌──────────┴──────────┐
              │ All K accepted?     │
              │   → bonus token     │   ← target generates one more for free
              │ Rejected at i?      │
              │   → corrected token │   ← sample from max(0, p_target - p_draft)
              └─────────────────────┘
```

**Why it's lossless:** The acceptance-rejection scheme guarantees the output distribution is identical to what the target model would produce alone. Speculative decoding is a pure latency optimization, not an approximation.

**Expected speedup:** `(1 - α^(K+1)) / (1 - α)` where `α` = acceptance rate, `K` = draft tokens per step.

At `α=0.8, K=5`: theoretical max speedup ≈ 3.4x
At `α=0.6, K=5`: theoretical max speedup ≈ 2.0x (overhead starts to erode gains below ~70%)

---

## Key Finding: Speedup is Task-Dependent

Speculative decoding performance varies by prompt type:

- **Factual & Code:** Expected high acceptance rates (draft model confidently predicts short, structured completions)
- **Reasoning:** Expected lower acceptance rates (target model diverges from draft on multi-step logic)
- **Bad draft experiment:** Below roughly 60% acceptance rate, overhead should erase the benefit

This benchmark is designed to test that hypothesis directly. See [recent MTP benchmark findings (May 2026)](https://dasroot.net/posts/2026/05/speculative-decoding-mtp-benchmarks-coding-creative/) for related results from other teams.

---

## Project Structure

```
speculative-decoding-benchmark/
├── benchmark.py       # Main runner: loads models, runs prompts, saves JSON
├── speculative.py     # From-scratch spec decoding implementation (Leviathan et al. 2023)
├── prompts.py         # 55 prompts across 3 categories
├── visualize.py       # Streamlit dashboard
├── results/           # JSON benchmark outputs (gitignored)
├── pyproject.toml
└── uv.lock
```

---

## Setup

```bash
# Clone and install (uv handles venv + deps from uv.lock)
git clone https://github.com/anchitagarwal/speculative-decoding-benchmark
cd speculative-decoding-benchmark
uv sync

# Quick test (3 prompts per category)
uv run benchmark.py --max-prompts 3 --max-new-tokens 100

# Full benchmark
uv run benchmark.py

# Dashboard
uv run streamlit run visualize.py
```

**VRAM requirements:** roughly 8 to 9GB (3B + 0.5B in bfloat16 + KV cache). Fits on RTX 3060 12GB.

---

## Implementation Notes

The speculative decoding loop in `speculative.py` is implemented from scratch following the original paper, not HuggingFace's built-in `assistant_model` path. Key design decisions:

**Why not use HuggingFace's `assistant_model`?**
The built-in implementation doesn't expose acceptance rate per token, which is the core metric being measured here. Building from scratch means every acceptance decision is instrumented.

**Greedy vs. stochastic:**
Default mode is greedy (`do_sample=False`) for reproducibility and clean losslessness verification. Stochastic mode (`greedy=False`) uses the full acceptance-rejection scheme with residual sampling.

**Bonus token:**
When all K draft tokens are accepted, the target model's last logit position yields one more token for free. This is the mechanism that pushes average tokens-per-step above K.

**Correctness check:**
`benchmark.py` runs greedy baseline and greedy speculative decoding on the same prompt and asserts the outputs are byte-identical, since that is the whole point of the algorithm being lossless. Any mismatch is logged as a bug, not a benchmark data point.

---

## References

- Leviathan et al. (2023): [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- Chen et al. (2023): [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)
- [Speculative Decoding in Production (2026)](https://blog.premai.io/speculative-decoding-2-3x-faster-llm-inference-2026/)
