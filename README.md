# Synthetic Image Dataset Evaluator

A **production-grade LangGraph multi-agent system** that evaluates synthetic image datasets and delivers a justified verdict:

> **GOOD** | **BAD** | **MIXED** | **NEEDS REVIEW**

Built on **ReAct (Reason → Act → Observe)** and **Reflexion (self-critique → refinement)** patterns. No hardcoded rules — all decisions emerge from LLM reasoning over embedding-space evidence.

---

## Architecture

```
START
  → Intent Planner        (LLM: dataset type, risks, hypotheses)
  → Representation        (LLM: which embedding model to use)
  → Global Scan           (CLIP: full-dataset embeddings, clusters, outliers, near-dups)
  → Stratified Chunking   (structure-aware chunks: cluster / outlier / near-dup / boundary)
  → Thinker               (ReAct: Observe → Reason → Act — selects tools)
  → Evaluator             (dispatches tools: clustering, similarity, variance, outlier, distribution, probe)
  → Critic                (Reflexion: critiques reasoning, routes back to Thinker or forward)
  → Judge                 (final evidence-based verdict + confidence score)
  END
```

The **Thinker → Evaluator → Critic** loop runs up to `MAX_REFLECTIONS` times before the Judge finalizes.

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/SrinivasKashyapC/image-data-synth
cd image-data-synth
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and set:
#   OPENROUTER_API_KEY=your_key_here
#   OPENROUTER_MODEL=anthropic/claude-3.5-sonnet
```

### 3. Run

```bash
python main.py \
  --dataset /path/to/your/images \
  --intent "GAN face dataset, evaluating diversity and training suitability" \
  --output eval_report.json
```

---

## Project Structure

```
image_eval/
├── .env.example          # Config template
├── requirements.txt
├── state.py              # Shared AgentState (18 fields, full observability)
├── graph.py              # LangGraph StateGraph + conditional Reflexion edge
├── main.py               # CLI entry point + rich terminal output
│
├── nodes/
│   ├── llm_client.py     # OpenRouter LLM factory with 15-model cascade fallback
│   ├── intent_planner.py # Node 1: LLM — dataset type, risks, hypotheses
│   ├── representation.py # Node 2: LLM — embedding model selection
│   ├── global_scan.py    # Node 3: CLIP full-dataset scan
│   ├── chunking.py       # Node 4: Stratified chunking
│   ├── thinker.py        # Node 5: ReAct core (Observe→Reason→Act)
│   ├── evaluator.py      # Node 6: Tool dispatcher
│   ├── critic.py         # Node 7: Reflexion critic
│   └── judge.py          # Node 8: Final verdict
│
└── tools/
    ├── clustering.py     # KMeans + auto-k + silhouette
    ├── similarity.py     # Cosine sim + near-duplicate detection
    ├── variance.py       # PCA effective rank + mode-collapse signals
    ├── outlier.py        # IsolationForest + LOF
    ├── distribution.py   # Density coverage + entropy
    └── probe.py          # Linear probe for semantic separability
```

---

## Key Design Principles

- **No hardcoded rules** — all verdict logic emerges from LLM reasoning
- **ReAct loop** — Thinker observes evidence, reasons, selects next tools dynamically
- **Reflexion** — Critic evaluates reasoning quality and triggers re-analysis if needed
- **Stratified chunking** — structure-aware (not random) — clusters, outliers, near-dups each get their own chunk
- **Model cascade** — automatically tries 15 free/paid models if one is unavailable or rate-limited
- **Full observability** — every node logs structured JSON, full `eval_report.json` saved

---

## Configuration (`.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENROUTER_API_KEY` | required | Your OpenRouter API key |
| `OPENROUTER_MODEL` | `anthropic/claude-3.5-sonnet` | Model slug (any from openrouter.ai/models) |
| `MAX_REFLECTIONS` | `3` | Max Thinker→Evaluator→Critic loops |
| `MAX_SCAN_IMAGES` | `0` | Images for global scan (0 = all) |
| `EMBEDDING_BATCH_SIZE` | `32` | CLIP batch size (reduce if OOM) |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## Tools

| Tool | Method | Measures |
|------|--------|----------|
| `clustering` | KMeans + auto-k | Cluster count, silhouette, imbalance |
| `similarity` | Cosine pairwise | Near-duplicate ratio, mean similarity |
| `variance` | PCA | Intrinsic dimensionality, mode collapse |
| `outlier` | IsolationForest + LOF | Anomalous sample detection |
| `distribution` | Grid coverage + KDE | Density gaps, coverage ratio |
| `probe` | Logistic regression CV | Semantic separability |

---

## Output

**Terminal** — rich colored verdict panel with evidence and recommendations.

**`eval_report.json`** — full structured report including:
- `final_verdict`, `confidence_score`
- `final_reasoning`, `key_evidence`
- `critical_issues`, `recommendations`, `limitations`
- Complete tool outputs from every evaluation loop
