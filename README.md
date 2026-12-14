# Local RAG Stack

Entorno **100% local y open-source** para Retrieval-Augmented Generation:

- **LLM** en GPU vía [Ollama](https://ollama.com/) (modelos cuantizados 7B–9B)
- **Embeddings** en CPU con `sentence-transformers` (VRAM libre para el LLM)
- **Vector DB** Weaviate en Docker (`vectorizer: none`, vectores calculados en Python)
- Cliente compatible con la API de OpenAI apuntando a `localhost`

Sin OpenAI, Anthropic ni otras APIs de pago.

## Stack

| Pieza | Rol |
| --- | --- |
| Ollama (`qwen3.5:9b` u otro) | Generación en GPU |
| `sentence-transformers` | Embeddings en CPU |
| Weaviate 1.32 | Búsqueda vectorial / híbrida |
| `rank-bm25` | Búsqueda léxica |

Pensado para GPUs de ~8 GB VRAM (p. ej. RTX 3070 Laptop): `num_ctx` 4096–8192 y KV cache `q8_0`.

## Estructura

```text
rag-local/
├── docker-compose.yml   # Weaviate local
├── .env.example         # Configuración
├── requirements.txt
├── test_stack.py        # Smoke test end-to-end
└── src/
    ├── llm_client.py    # Chat contra Ollama
    ├── embeddings.py    # SentenceTransformer en CPU
    └── vector_store.py  # Colecciones + búsqueda en Weaviate
```

## Requisitos

- Docker Desktop (WSL2 en Windows)
- [Ollama](https://ollama.com/)
- Python 3.10+

## Arranque

```powershell
# 1) Optimización VRAM (Windows) — reinicia Ollama después
setx OLLAMA_FLASH_ATTENTION 1
setx OLLAMA_KV_CACHE_TYPE q8_0

# 2) Modelo
ollama pull qwen3.5:9b

# 3) Weaviate
cd rag-local
copy .env.example .env
docker compose up -d

# 4) Python
cd ..
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r rag-local\requirements.txt
python rag-local\test_stack.py
```

`test_stack.py` valida: Weaviate → embeddings en CPU → insert/retrieve → respuesta del LLM con contexto.

Más detalle: [rag-local/README.md](rag-local/README.md).

## Licencia

MIT — ver [LICENSE](LICENSE).
