"""
Speculative Decoding Benchmark — Results Dashboard
Run with: streamlit run src/visualize.py
"""

import json
import glob
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Speculative Decoding Benchmark",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Speculative Decoding Benchmark")
st.caption("Qwen2.5-3B (target) + Qwen2.5-0.5B (draft) on RTX 3060 12GB")


def load_results(results_dir: str = "results") -> dict:
    files = sorted(glob.glob(f"{results_dir}/benchmark_*.json"), reverse=True)
    if not files:
        return None
    with open(files[0]) as f:
        return json.load(f)


data = load_results()

if data is None:
    st.warning("No benchmark results found. Run `python src/benchmark.py` first.")
    st.stop()

meta = data["metadata"]
summary = data["summary"]
results = data["results"]

# ── Metadata banner ────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Target Model", meta["target_model"].split("/")[-1])
col2.metric("Draft Model", meta["draft_model"].split("/")[-1])
col3.metric("Draft Tokens (K)", meta["k"])
col4.metric("Max New Tokens", meta["max_new_tokens"])

st.divider()

# ── Summary metrics ────────────────────────────────────────────────────────────
st.subheader("Summary by Category")

cols = st.columns(len(summary))
for col, (cat, s) in zip(cols, summary.items()):
    with col:
        st.metric(
            label=cat.upper(),
            value=f"{s['avg_speedup']:.2f}x speedup",
            delta=f"{s['avg_acceptance_rate']:.1%} acceptance rate",
        )

# ── Bar chart: speedup by category ────────────────────────────────────────────
st.subheader("Speedup by Category")

df_summary = pd.DataFrame([
    {
        "category": cat,
        "avg_speedup": s["avg_speedup"],
        "avg_acceptance_rate": s["avg_acceptance_rate"],
        "baseline_tps": s["avg_baseline_tokens_per_sec"],
        "speculative_tps": s["avg_speculative_tokens_per_sec"],
    }
    for cat, s in summary.items()
])

fig_speedup = px.bar(
    df_summary,
    x="category",
    y="avg_speedup",
    color="category",
    text=df_summary["avg_speedup"].apply(lambda x: f"{x:.2f}x"),
    title="Average Speedup by Prompt Category",
    labels={"avg_speedup": "Speedup (x)", "category": "Category"},
    color_discrete_sequence=px.colors.qualitative.Set2,
)
fig_speedup.add_hline(y=1.0, line_dash="dash", line_color="gray",
                      annotation_text="Baseline (1.0x)")
fig_speedup.update_traces(textposition="outside")
st.plotly_chart(fig_speedup, use_container_width=True)

# ── Throughput comparison ──────────────────────────────────────────────────────
st.subheader("Throughput: Baseline vs Speculative")

df_tps = pd.melt(
    df_summary,
    id_vars=["category"],
    value_vars=["baseline_tps", "speculative_tps"],
    var_name="method",
    value_name="tokens_per_sec",
)
df_tps["method"] = df_tps["method"].map({
    "baseline_tps": "Baseline (autoregressive)",
    "speculative_tps": "Speculative Decoding"
})

fig_tps = px.bar(
    df_tps,
    x="category",
    y="tokens_per_sec",
    color="method",
    barmode="group",
    title="Tokens/sec: Baseline vs Speculative Decoding",
    labels={"tokens_per_sec": "Tokens/sec", "category": "Category"},
    color_discrete_sequence=["#636EFA", "#00CC96"],
)
st.plotly_chart(fig_tps, use_container_width=True)

# ── Per-prompt scatter: acceptance rate vs speedup ────────────────────────────
st.subheader("Acceptance Rate vs Speedup (per prompt)")

df_all = pd.DataFrame([
    {
        "category": r["category"],
        "prompt": r["prompt"][:50] + "...",
        "acceptance_rate": r["speculative"]["acceptance_rate"],
        "speedup": r["speedup"],
        "tokens_generated": r["speculative"]["tokens_generated"],
        "outputs_equivalent": r["outputs_equivalent"],
    }
    for r in results
])

fig_scatter = px.scatter(
    df_all,
    x="acceptance_rate",
    y="speedup",
    color="category",
    hover_data=["prompt", "tokens_generated"],
    title="Acceptance Rate vs Speedup (each dot = one prompt)",
    labels={
        "acceptance_rate": "Token Acceptance Rate",
        "speedup": "Speedup (x)",
    },
    color_discrete_sequence=px.colors.qualitative.Set2,
)
fig_scatter.add_hline(y=1.0, line_dash="dash", line_color="gray",
                      annotation_text="Break-even (1.0x)")
fig_scatter.add_vline(x=0.7, line_dash="dot", line_color="orange",
                      annotation_text="70% acceptance threshold")
st.plotly_chart(fig_scatter, use_container_width=True)

st.caption(
    "Theory: speedup ≈ (1 - α^(K+1)) / (1-α) where α = acceptance rate, K = draft tokens. "
    "Below ~70% acceptance rate, overhead erases the gain."
)

# ── Losslessness verification ──────────────────────────────────────────────────
st.subheader("Losslessness Verification")

n_total = len(df_all)
n_equivalent = df_all["outputs_equivalent"].sum()
n_mismatch = n_total - n_equivalent

col1, col2 = st.columns(2)
col1.metric("Outputs Identical to Baseline", f"{n_equivalent}/{n_total}",
            delta="✓ Lossless" if n_mismatch == 0 else f"⚠ {n_mismatch} mismatches")

if n_mismatch > 0:
    st.error(f"{n_mismatch} outputs did not match the baseline. This indicates a bug in the implementation.")
    mismatches = df_all[~df_all["outputs_equivalent"]]
    st.dataframe(mismatches[["category", "prompt"]])
else:
    st.success("All speculative outputs are identical to autoregressive baseline. "
               "Speculative decoding is mathematically lossless. ✓")

# ── Raw results table ──────────────────────────────────────────────────────────
with st.expander("Raw results table"):
    st.dataframe(
        df_all.sort_values("speedup", ascending=False),
        use_container_width=True,
    )
