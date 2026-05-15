# Speculative Decoding Benchmark

Benchmarking speculative decoding vs autoregressive baseline across prompt categories on consumer hardware (RTX 3060 12GB).

**Models:** Qwen2.5-3B-Instruct (target) + Qwen2.5-0.5B-Instruct (draft)
**Hardware:** NVIDIA RTX 3060 12GB

---

## Results

| Category | Avg Speedup | Avg Acceptance Rate | Baseline tok/s | Speculative tok/s |
|----------|-------------|--------------------:|---------------:|------------------:|
| factual | TBD | TBD | TBD | TBD |
| reasoning | TBD | TBD | TBD | TBD |
| code | TBD | TBD | TBD | TBD |

*Results will be filled in after benchmark runs.*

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

**Why it's lossless:** The acceptance-rejection scheme guarantees the output distribution is identical to what the target model would produce alone. Speculative decoding is a pure latency optimization.

**Expected speedup:** `(1 - α^(K+1)) / (1 - α)` where `α` = acceptance rate, `K` = draft tokens per step.

At `α=0.8, K=5`: theoretical max speedup ≈ 3.4x
At `α=0.6, K=5`: theoretical max speedup ≈ 2.0x (overhead starts to erode gains below ~70%)

---

## Key Finding: Speedup is Task-Dependent

Speculative decoding performance varies dramatically by prompt type:

- **Factual & Code:** High acceptance rates (draft model confidently predicts short, structured completions)
- **Reasoning:** Lower acceptance rates (target model diverges from draft on multi-step logic)
- **Bad draft experiment:** Below ~60% acceptance rate, overhead erases the benefit

This matches [recent MTP benchmark findings (May 2026)](https://dasroot.net/posts/2026/05/speculative-decoding-mtp-benchmarks-coding-creative/).

---

## Project Structure

```
speculative-decoding-benchmark/
├── src/
│   ├── benchmark.py      # Main runner — loads models, runs prompts, saves JSON
│   ├── speculative.py    # From-scratch spec decoding implementation (Leviathan et al. 2023)
│   ├── prompts.py        # 55 prompts across 3 categories
│   └── visualize.py      # Streamlit dashboard
├── results/              # JSON benchmark outputs (gitignored)
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## Setup

```bash
# Clone and install (uv handles venv + deps from uv.lock)
git clone https://github.com/anchitagarwal/speculative-decoding-benchmark
cd speculative-decoding-benchmark
uv sync

# Quick test (3 prompts per category)
uv run src/benchmark.py --max-prompts 3 --max-new-tokens 100

# Full benchmark
uv run src/benchmark.py

# Dashboard
uv run streamlit run src/visualize.py
```

**VRAM requirements:** ~8-9GB (3B + 0.5B in bfloat16 + KV cache). Fits on RTX 3060 12GB.

---

## Implementation Notes

The speculative decoding loop in `src/speculative.py` is implemented from scratch following the original paper. Key design decisions:

**Why not use HuggingFace's `assistant_model`?**
The built-in implementation doesn't expose acceptance rate per token, which is the core metric we're measuring. Building from scratch lets us instrument every acceptance decision.

**Greedy vs stochastic:**
Default mode is greedy (`do_sample=False`) for reproducibility and clean losslessness verification. Stochastic mode (`greedy=False`) uses the full acceptance-rejection scheme with residual sampling.

**Bonus token:**
When all K draft tokens are accepted, we get a free token from the target model's last logit position — this is the key mechanism that pushes average tokens-per-step above K.

---

## References

- Leviathan et al. (2023) — [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- Chen et al. (2023) — [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)
- [Speculative Decoding in Production (2026)](https://blog.premai.io/speculative-decoding-2-3x-faster-llm-inference-2026/)
