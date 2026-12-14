# RAG local

Entorno Python 100% local para laboratorios de RAG. El LLM corre en Ollama (GPU) y los embeddings en CPU, para dejar la VRAM al modelo y a su caché KV.

## 1. Variables de Ollama (Windows)

Defínelas para el usuario y reinicia Ollama después. `setx` no afecta a un proceso que ya esté abierto.

```powershell
setx OLLAMA_FLASH_ATTENTION 1
setx OLLAMA_KV_CACHE_TYPE q8_0
```

Opcional, para guardar los pesos en otro disco:

```powershell
setx OLLAMA_MODELS D:\ollama_models
```

`OLLAMA_KV_CACHE_TYPE=q8_0` y `num_ctx` entre 4096 y 8192 evitan que el contexto de modelos 7B–9B se desborde a memoria compartida en GPUs de 8 GB.

## 2. Modelo

```powershell
ollama pull qwen3.5:9b
```

Alternativas: `qwen2.5:7b`, `llama3.1:8b`. Si cambias de modelo, actualiza `OLLAMA_MODEL` en `.env`.

## 3. Weaviate

Desde `rag-local`, con Docker Desktop en marcha:

```powershell
cd rag-local
copy .env.example .env
docker compose up -d
```

Queda en `http://localhost:8080` (HTTP) y `localhost:50051` (gRPC). No carga módulos de vectorización: los vectores los calcula Python. Los datos persisten en `rag-local/weaviate_data` (ignorado por Git).

## 4. Entorno Python

Desde la raíz del repo:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r rag-local\requirements.txt
python rag-local\test_stack.py
```

Si PowerShell bloquea la activación:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

`test_stack.py` comprueba Weaviate, embeddings en CPU, inserción/recuperación de 3 documentos y una respuesta del LLM local con ese contexto.

## Piezas

| Pieza | Rol |
| --- | --- |
| Ollama (`OLLAMA_MODEL`) | LLM en GPU vía API compatible OpenAI / nativa |
| `sentence-transformers` | Embeddings en CPU (`EMBEDDING_DEVICE=cpu`) |
| Weaviate 1.32 | Base vectorial local, `vectorizer: none` |
| `rank-bm25` | Búsqueda léxica |

Para textos en español, cambia `EMBEDDING_MODEL` a `intfloat/multilingual-e5-small` y reinicia el índice: los vectores viejos no sirven para otro modelo.
