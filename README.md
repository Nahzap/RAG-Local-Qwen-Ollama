# Local RAG Stack

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20%2B%20Qwen-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![Weaviate](https://img.shields.io/badge/Vector%20DB-Weaviate-0AD3FF?logo=weaviate&logoColor=black)](https://weaviate.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<p align="center">
  <img src="docs/assets/banner.jpg" alt="Local RAG Stack — Query, Retrieve, Generate" width="100%" />
</p>

A **fully local, open-source RAG environment**: no paid APIs.

| Layer | Choice | Why |
| --- | --- | --- |
| Generation | Ollama + Qwen (7B–9B quantized) | GPU-only inference on ~8 GB VRAM |
| Embeddings | `sentence-transformers` on **CPU** | Keeps VRAM free for the LLM + KV cache |
| Vector store | Weaviate in Docker (`vectorizer: none`) | Vectors computed in Python, persisted locally |
| Lexical search | `rank-bm25` / Weaviate hybrid | Dense + sparse retrieval in one path |

---

## Architecture at a glance

<p align="center">
  <img src="docs/assets/pipeline.jpg" alt="RAG pipeline: Documents → Embed → Index → Search → Prompt → Answer" width="100%" />
</p>

```mermaid
flowchart LR
  Q[User query] --> E[Embed on CPU]
  E --> W[Weaviate hybrid / vector search]
  W --> C[Top-k context]
  C --> L[Ollama Qwen on GPU]
  L --> A[Grounded answer]

  subgraph Hardware split
    CPU[CPU · embeddings]
    GPU[GPU 8 GB · LLM + KV q8_0]
  end

  E -.-> CPU
  L -.-> GPU
```

<p align="center">
  <img src="docs/assets/architecture-vram.jpg" alt="VRAM split: GPU for Ollama, CPU for embeddings" width="720" />
</p>

**Design constraint:** on an 8 GB laptop GPU, embeddings stay on CPU so the full VRAM budget goes to the quantized LLM and its KV cache (`OLLAMA_KV_CACHE_TYPE=q8_0`, `num_ctx` 4096–8192).

---

## Repository layout

```text
rag-local/
├── docker-compose.yml   # Weaviate
├── .env.example         # Runtime config
├── requirements.txt
├── test_stack.py        # End-to-end smoke test
└── src/
    ├── llm_client.py    # Chat against local Ollama
    ├── embeddings.py    # SentenceTransformer on CPU
    └── vector_store.py  # Collections + vector / hybrid search
```

---

## Quick start

```powershell
# 1) VRAM-friendly Ollama settings (Windows) — restart Ollama after setx
setx OLLAMA_FLASH_ATTENTION 1
setx OLLAMA_KV_CACHE_TYPE q8_0

# 2) Pull a model
ollama pull qwen3.5:9b

# 3) Start Weaviate
cd rag-local
copy .env.example .env
docker compose up -d

# 4) Python env + smoke test
cd ..
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python rag-local\test_stack.py
```

`test_stack.py` checks: Weaviate readiness → CPU embeddings → insert/retrieve → LLM answer with retrieved context.

Details: [rag-local/README.md](rag-local/README.md).

---

## What this portfolio piece demonstrates

- End-to-end **local RAG** without cloud LLM bills
- Explicit **CPU/GPU resource split** for 8 GB VRAM machines
- Clean module boundaries: embed → store → retrieve → generate
- Reproducible smoke test for demos and interviews

## License

MIT — see [LICENSE](LICENSE).
