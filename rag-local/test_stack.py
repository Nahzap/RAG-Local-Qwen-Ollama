"""Verifica Weaviate, embeddings en CPU, recuperación y el LLM local."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.embeddings import Embedder
from src.llm_client import LLMClient
from src.vector_store import VectorStore

DOCUMENTS = [
    {
        "title": "Embeddings",
        "text": "Sentence embeddings run on the CPU so the GPU stays free for the language model.",
    },
    {
        "title": "Weaviate",
        "text": "Weaviate stores document vectors locally in Docker and does not call an external vectorizer.",
    },
    {
        "title": "Ollama",
        "text": "Ollama serves qwen2.5 7B on the local GPU with a context window of 8192 tokens.",
    },
]


def main() -> int:
    store = VectorStore()
    try:
        print("== Weaviate ==")
        if not store.is_ready():
            print("FALLO: Weaviate no responde en localhost:8080.")
            print("Levanta el contenedor con: docker compose up -d")
            return 1
        print("conexion: ok")

        print("\n== Embeddings ==")
        embedder = Embedder()
        vectors = embedder.embed([doc["text"] for doc in DOCUMENTS])
        print(f"dispositivo: {embedder.model.device}")
        print(f"dimension: {embedder.dimension}")
        if str(embedder.model.device) != "cpu":
            print("FALLO: el modelo de embeddings no quedó en CPU.")
            return 1
        if embedder.dimension != len(vectors[0]):
            print("FALLO: la dimension no coincide con el vector generado.")
            return 1

        print("\n== Índice ==")
        store.reset_collection()
        payload = [
            {**doc, "vector": vector} for doc, vector in zip(DOCUMENTS, vectors, strict=True)
        ]
        store.insert_documents(payload)
        query = "Where do the sentence embeddings run?"
        query_vector = embedder.embed(query)
        assert isinstance(query_vector, list) and isinstance(query_vector[0], float)

        vector_hits = store.search(query_vector, limit=3)
        hybrid_hits = store.hybrid_search(query, query_vector, limit=3)
        print(f"documentos insertados: {len(DOCUMENTS)}")
        print("busqueda vectorial:")
        for hit in vector_hits:
            print(f"  - {hit['title']} (distance={hit['distance']})")
        print("busqueda hibrida:")
        for hit in hybrid_hits:
            print(f"  - {hit['title']} (score={hit['score']})")
        if not vector_hits or vector_hits[0]["title"] != "Embeddings":
            print("FALLO: la busqueda vectorial no recuperó el documento esperado.")
            return 1

        print("\n== LLM ==")
        context = "\n".join(
            f"- {hit['title']}: {hit['text']}" for hit in vector_hits
        )
        answer = LLMClient().complete(
            "Answer in one or two sentences using only the context.\n"
            f"Question: {query}\n\nContext:\n{context}",
            system="You answer questions about a local RAG stack. Be concise.",
        )
        print(answer)
        print("\nstack: ok")
        return 0
    except RuntimeError as exc:
        print(f"FALLO: {exc}")
        return 1
    except Exception as exc:
        print(f"FALLO: {type(exc).__name__}: {exc}")
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
