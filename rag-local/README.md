# rag-local

Python modules that wire a local RAG stack: **Ollama (GPU)** for generation, **sentence-transformers (CPU)** for embeddings, **Weaviate** for vector / hybrid search.

## Ollama (Windows)

Set user environment variables, then restart Ollama (`setx` does not affect an already running process):

```powershell
setx OLLAMA_FLASH_ATTENTION 1
setx OLLAMA_KV_CACHE_TYPE q8_0
```

Optional — store model weights on a second drive:

```powershell
setx OLLAMA_MODELS D:\ollama_models
```

`q8_0` KV cache plus `num_ctx` between 4096 and 8192 keeps 7B–9B models inside ~8 GB VRAM instead of spilling into shared memory.

## Model

```powershell
ollama pull qwen3.5:9b
```

Alternatives: `qwen2.5:7b`, `llama3.1:8b`. Update `OLLAMA_MODEL` in `.env` when you switch.

## Weaviate

With Docker Desktop running:

```powershell
cd rag-local
copy .env.example .env
docker compose up -d
```

HTTP `localhost:8080`, gRPC `localhost:50051`. No external vectorizer modules — vectors are provided by Python. Data lives in `weaviate_data/` (gitignored).

## Python

From the repo root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python rag-local\test_stack.py
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## Modules

| Module | Role |
| --- | --- |
| `src/llm_client.py` | Native Ollama `/api/chat` with `num_ctx` and clear errors if the daemon is down |
| `src/embeddings.py` | Forces `device="cpu"` for SentenceTransformer |
| `src/vector_store.py` | Local Weaviate collection, insert, near-vector and hybrid search |
| `test_stack.py` | Full path: connect → embed → index → retrieve → generate |

For Spanish text, set `EMBEDDING_MODEL=intfloat/multilingual-e5-small` and rebuild the index — old vectors are not compatible with a different model.
