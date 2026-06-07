# Architecture

Sentinel-RAG is a retrieval-augmented generation system whose corpus is **video
analytics**: structured events emitted by a computer-vision pipeline (object
detection + multi-object tracking + a zone/rule engine) watching a bank of
warehouse cameras. Natural-language questions are answered with grounded,
cited responses — or an explicit "I don't know".

## End-to-end flow

```mermaid
flowchart TD
    subgraph Ingestion["1 · Ingestion (the multimodal half)"]
        V[Video / camera streams] --> CV[CV pipeline: YOLO detect + track + zone rules]
        CV --> E[Structured Events<br/>type, zone, camera, severity, frame_uri]
        E --> CH[Chunking<br/>NL description + flat metadata]
    end

    subgraph Index["2 · Indexing"]
        CH --> EMB[Embeddings<br/>TF-IDF offline · sentence-transformers prod]
        CH --> BM[BM25 lexical index]
        EMB --> VS[(Vector store<br/>NumPy offline · Qdrant prod)]
    end

    subgraph Retrieve["3 · Retrieval"]
        Q[User question] --> QU[Query understanding<br/>-> metadata filter]
        QU --> R{Hybrid retrieve}
        VS --> R
        BM --> R
        R --> RRF[Reciprocal Rank Fusion]
        RRF --> RR[Reranker<br/>lexical offline · cross-encoder prod]
    end

    subgraph Generate["4 · Generation"]
        RR --> G[Grounded generator<br/>cite sources · abstain if empty]
        G --> A[Answer + Citations]
    end

    subgraph Agent["Agentic orchestration"]
        Q -.-> RT{ReAct router}
        RT -->|count / breakdown| TOOL[Exact aggregation tools]
        RT -->|retrieve| R
        TOOL --> G
    end

    subgraph Eval["5 · Evaluation"]
        A --> EV[Harness: retrieval + answer metrics<br/>baseline vs hybrid vs +rerank]
    end
```

## Why each piece is here (the reviewer checklist)

| Component | What it demonstrates | Where |
|---|---|---|
| Ingestion + chunking | events → retrievable units with rich metadata | `ingestion/` |
| Embeddings + vector DB | named vector store (Qdrant), pluggable embedders | `embeddings/`, `vectorstore/` |
| Retrieval strategy | **hybrid** (BM25 + vector), metadata filtering, **reranking** | `retrieval/`, `index/` |
| Grounded generation | strict citations + **"I don't know"** hallucination control | `generation/` |
| Agentic orchestration | ReAct router decides retrieve vs. exact count | `agent/` |
| Evaluation | measured retrieval + answer quality, config A/B | `eval/` |

## Backend matrix (offline default ↔ production)

| Layer | Offline default (zero setup) | Production switch |
|---|---|---|
| Embeddings | deterministic TF-IDF hashing | `SENTINEL_EMBEDDING_BACKEND=sentence-transformer` |
| Vector store | in-process NumPy | `SENTINEL_VECTOR_BACKEND=qdrant` (+ URL/path) |
| Reranker | IDF-weighted lexical | `SENTINEL_RERANKER=cross-encoder` |
| LLM | extractive (grounded, no model) | `SENTINEL_LLM_PROVIDER=ollama\|openai\|anthropic` |
| CV ingestion | `SyntheticCVPipeline` | `YOLOCVPipeline` (`pip install '.[cv]'`) |

The contract between layers never changes, so any switch is a config flip — the
retrieval semantics, citations and evaluation are identical across backends.

## Retrieval, in detail

1. **Query understanding** turns the question into a metadata filter
   (`zone`, `event_type`, `date`, `severity`, `objects`).
2. **Dense** search runs over the vector store (cosine), honoring the filter.
3. **BM25** runs over the same filtered candidate set (keyword recall).
4. **Reciprocal Rank Fusion** merges the two rankings without score-scale tuning.
5. **Reranking** reorders the fused candidates for precision@k.
6. **Grounding** composes an answer strictly from the top-k, with `[n]`
   citations back to each source frame — or abstains if nothing qualifies.

The evaluation harness runs steps 2 / 2-4 / 2-5 as three configurations so the
marginal value of hybrid search and reranking is **measured**, not assumed.
