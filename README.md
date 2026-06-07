# Sentinel-RAG — multimodal, agentic RAG over video-analytics events

[![CI](https://github.com/Shalom-P/sentinel-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Shalom-P/sentinel-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A natural-language query layer over the structured events a computer-vision
pipeline produces while watching a bank of warehouse cameras. Ask
*"summarize the PPE violations at the loading dock on Tuesday"* or
*"how many near-miss events happened in the forklift lane last week"* and get a
**grounded, cited answer** back — or an explicit *"I don't know"* when the
footage doesn't support one.

It is a complete RAG system — ingestion, chunking, embeddings, a named vector
database, **hybrid retrieval + metadata filtering + reranking**, grounded
generation with citations, an **agent** that decides when to retrieve vs.
compute an exact count, and a **measured evaluation harness** — built around
video analytics instead of yet another "chat with your PDF" demo.

> **Runs on clone.** The default configuration uses a deterministic offline
> stack (no model downloads, no API keys, no services) so `pip install` →
> `make demo` reproduces every number below in seconds. Flip a few env vars to
> swap in Qdrant, sentence-transformers, a cross-encoder reranker and a local
> or hosted LLM — the contracts between layers never change.

---

## Headline result

Measured by the bundled evaluation harness (`sentinel eval`) over a 24-case test
set, adding each retrieval technique on top of a naive dense baseline:

| Configuration | Recall@5 | Precision@5 | MRR | nDCG@5 | Faithfulness | Correct abstention |
|---|---|---|---|---|---|---|
| Dense top-k (baseline) | 0.637 | 0.714 | 0.827 | 0.738 | 0.833 | 0.737 |
| + Hybrid fusion (BM25 + RRF) | 0.653 | 0.729 | 0.845 | 0.773 | 0.833 | 0.737 |
| + Reranking | 0.828 | 0.914 | 0.946 | 0.948 | 0.833 | 0.737 |
| **+ Metadata filtering (full stack)** | **0.870** | **1.000** | **1.000** | **1.000** | **0.826** | **1.000** |

**Hybrid retrieval + reranking + metadata filtering lifted recall@5 by +37%,
precision@5 by +40%, MRR by +21%, and correct-abstention (hallucination control)
from 0.74 → 1.00.** The agent routed every counting question to an exact
aggregation tool and matched ground truth **100%** of the time — something a
retrieve-then-read pipeline cannot do reliably.

> Résumé bullet this earns you: *"Built an agentic RAG system over video-analytics
> data with hybrid (BM25 + vector) retrieval, metadata filtering and reranking;
> measured retrieval and answer quality with a RAGAS-style harness, improving
> recall@5 from 0.64 → 0.87 and eliminating hallucinated answers on
> out-of-scope queries (abstention 0.74 → 1.00)."*

---

## What it demonstrates (the reviewer checklist)

| # | Component | How it's done here |
|---|---|---|
| 1 | **Ingestion + chunking** | CV events → NL descriptions + rich filterable metadata (timestamp, camera, zone, event type, severity, objects) |
| 2 | **Embeddings + vector DB** | pluggable embedder (TF-IDF offline / sentence-transformers) into **Qdrant** (or an in-process NumPy store) |
| 3 | **Retrieval strategy** | **hybrid** dense + BM25 via **Reciprocal Rank Fusion**, **metadata filtering**, and a **reranking** stage — not just top-k cosine |
| 4 | **Grounded generation** | answers strictly from retrieved context, **inline `[n]` citations** to source frames, explicit **"I don't know"** when retrieval is empty |
| 5 | **Agentic orchestration** | a **ReAct** router decides retrieve vs. exact `count`/`breakdown` tools (extends a ReAct-over-KPIs pattern to retrieval) |
| 6 | **Evaluation** | from-scratch retrieval + answer metrics, a baseline-vs-hybrid-vs-rerank **ablation**, plus an optional **RAGAS** cross-check |

See [`docs/architecture.md`](docs/architecture.md) for the full diagram and the
offline↔production backend matrix.

---

## Architecture

```mermaid
flowchart LR
    V[Video / cameras] --> CV[CV pipeline<br/>YOLO detect + track + zone rules]
    CV --> E[Structured events] --> CH[Chunk: NL + metadata]
    CH --> EMB[Embeddings] --> VS[(Vector store<br/>Qdrant / NumPy)]
    CH --> BM[BM25 index]
    Q[Question] --> QU[Query understanding -> filter]
    QU --> R{Hybrid retrieve}
    VS --> R
    BM --> R
    R --> RRF[RRF fusion] --> RR[Rerank] --> G[Grounded generator<br/>cite or abstain] --> A[Answer + citations]
    Q -.-> AG{ReAct agent} -.->|count / breakdown| T[Exact aggregation tools] -.-> G
    A --> EV[Eval harness: retrieval + answer metrics]
```

---

## Quickstart

```bash
git clone https://github.com/Shalom-P/sentinel-rag.git
cd sentinel-rag
python -m pip install -r requirements.txt      # offline stack — nothing else needed
pip install -e .                               # optional: the `sentinel` CLI

make demo            # generate data, build the index, run the evaluation harness
```

Ask it things (CLI):

```bash
sentinel query "Summarize PPE violations at the loading dock on 2026-06-03"
sentinel agent "How many near-miss events happened in the forklift lane on 2026-06-05?"
sentinel agent "Which zone had the most intrusions?"
sentinel eval        # prints the table above; writes data/eval/results.{json,md}
```

Or over HTTP:

```bash
sentinel serve       # FastAPI on http://localhost:8000  (Swagger UI at /docs)
curl -s localhost:8000/health
curl -s localhost:8000/query  -H 'content-type: application/json' \
  -d '{"question":"Show critical near-miss events in the forklift lane"}'
curl -s localhost:8000/agent  -H 'content-type: application/json' \
  -d '{"question":"How many intrusion alerts occurred at the entrance gate on 2026-06-06?"}'
```

Example grounded answer (every claim cites a source frame):

```
Retrieved 5 relevant events of type near-miss in the loading dock on 2026-06-07:
[1] Near-miss between a pedestrian (track 18) and a forklift (track 81) in the loading dock ...
[2] Near-miss between a pedestrian (track 24) and a box truck (track 150) in the loading dock ...
...
Sources:
  [1] evt-0121  cam-01/loading_dock  2026-06-07T12:17:27  -> frames/cam-01/2026-06-07/evt-0121_f629.jpg
```

---

## Going to the production stack

Every backend is a config flip — no code changes. Mix and match freely:

```bash
# Real vector database (local file mode needs no server)
export SENTINEL_VECTOR_BACKEND=qdrant SENTINEL_QDRANT_PATH=./.qdrant
pip install '.[qdrant]'

# Neural embeddings + a cross-encoder reranker
export SENTINEL_EMBEDDING_BACKEND=sentence-transformer SENTINEL_RERANKER=cross-encoder
pip install '.[transformers]'

# A local LLM (your differentiator) for generation
export SENTINEL_LLM_PROVIDER=ollama SENTINEL_LLM_MODEL=llama3.1   # or openai / anthropic
```

Or bring up the API wired to a **real Qdrant** with one command:

```bash
docker compose up --build      # api + qdrant
```

| Layer | Offline default (zero setup) | Production switch |
|---|---|---|
| Embeddings | deterministic TF-IDF hashing | `SENTINEL_EMBEDDING_BACKEND=sentence-transformer` |
| Vector store | in-process NumPy | `SENTINEL_VECTOR_BACKEND=qdrant` |
| Reranker | IDF-weighted lexical | `SENTINEL_RERANKER=cross-encoder` |
| LLM | extractive (grounded, no model) | `SENTINEL_LLM_PROVIDER=ollama\|openai\|anthropic` |
| CV ingestion | synthetic event stream | `YOLOCVPipeline` (`pip install '.[cv]'`) |

---

## Evaluation, in depth

`sentinel eval` runs the test set (`data/eval/testcases.json`) through four
configurations and reports **retrieval quality** (recall / precision / MRR /
nDCG / hit-rate) and **answer quality** (faithfulness, answer relevance, answer
correctness, abstention accuracy). The metrics are implemented from scratch in
[`src/sentinel/eval/metrics.py`](src/sentinel/eval/metrics.py) so the numbers are
reproducible in CI with no heavy dependencies; an optional
[RAGAS adapter](src/sentinel/eval/ragas_adapter.py) cross-checks them with an
LLM judge when you want one.

Two design choices make the eval trustworthy rather than decorative:

- **Gold sets are derived, not hard-coded.** Each test case carries a metadata
  predicate; the relevant set is computed by applying it over the (deterministic)
  corpus at eval time, so labels can never drift from the data.
- **Abstention is scored.** Five cases ask about events that *cannot exist*
  (PPE violations in a zone with no PPE detection, etc.). The naive baseline
  answers them anyway; the full stack correctly says *"I don't know"* — and the
  harness measures the difference.

---

## Project layout

```
src/sentinel/
  ingestion/     synthetic CV event generator · YOLO plug-in point · chunking
  embeddings/    TF-IDF (offline) · sentence-transformers
  vectorstore/   NumPy (offline) · Qdrant · filter language
  index/         self-contained BM25
  retrieval/     query understanding · RRF fusion · rerankers · the Retriever
  generation/    LLM providers · grounded generator (citations + IDK)
  agent/         ReAct router · count / breakdown / retrieve tools
  eval/          metrics · harness (ablation) · RAGAS adapter
  pipeline.py    RAGPipeline — wires it all together
  api/           FastAPI service
data/eval/       the evaluation test set
tests/           28 tests covering every layer
```

A note on orchestration: the retriever/reranker/tool/agent layer is hand-rolled
rather than pulled from LangChain or LlamaIndex — deliberately, so the retrieval
internals are transparent and the offline path stays dependency-free. The
abstractions map one-to-one onto those frameworks, so swapping in
`LangChain` retrievers/agents is mechanical if a stack mandates it.

---

## Extending to real video (the multimodal half)

`SyntheticCVPipeline` emits the same `Event` objects a real detector would, so
the RAG half is already "real". To run over actual footage, implement the rule
engine in
[`YOLOCVPipeline`](src/sentinel/ingestion/cv_pipeline.py) (detection + tracking
are already wired to `ultralytics`): decode frames → detect+track → fire zone
rules → emit `Event`s with `frame_uri`/`clip_uri` pointing at saved evidence.
Nothing downstream changes — the index, retrieval, citations and evaluation are
identical.

---

## Tech & keywords

RAG · retrieval-augmented generation · hybrid search · BM25 · vector database ·
Qdrant · embeddings · sentence-transformers · reciprocal rank fusion · reranking ·
cross-encoder · grounding · citations · hallucination control · ReAct agent ·
tool use · RAGAS · evaluation harness · FastAPI · Docker · computer vision ·
YOLO · multi-object tracking · multimodal.

## Roadmap

- [ ] Cross-encoder reranker benchmarked against the lexical baseline in the eval table
- [ ] True multimodal retrieval: CLIP frame embeddings alongside event text
- [ ] LLM-as-judge answer scoring wired through the RAGAS adapter in CI
- [ ] Streaming ingestion + incremental indexing

## License

MIT — see [LICENSE](LICENSE).
