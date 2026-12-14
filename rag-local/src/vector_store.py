"""Weaviate local sin vectorizador: los vectores se calculan en Python."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import weaviate
from dotenv import load_dotenv
from weaviate.classes.config import Configure, DataType, Property
from weaviate.classes.query import MetadataQuery
from weaviate.collections.collection import Collection

_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_ROOT / ".env")

COLLECTION_NAME = "RagDocument"


class VectorStore:
    """Colección de prueba con búsqueda vectorial e híbrida."""

    def __init__(self) -> None:
        host = os.getenv("WEAVIATE_HOST", "localhost")
        port = int(os.getenv("WEAVIATE_PORT", "8080"))
        self.client = weaviate.connect_to_local(host=host, port=port)

    def close(self) -> None:
        self.client.close()

    def is_ready(self) -> bool:
        return bool(self.client.is_ready())

    def reset_collection(self) -> Collection:
        if self.client.collections.exists(COLLECTION_NAME):
            self.client.collections.delete(COLLECTION_NAME)
        return self.client.collections.create(
            name=COLLECTION_NAME,
            vector_config=Configure.Vectors.self_provided(),
            properties=[
                Property(name="title", data_type=DataType.TEXT),
                Property(name="text", data_type=DataType.TEXT),
            ],
        )

    def insert_documents(self, documents: list[dict[str, Any]]) -> None:
        collection = self.client.collections.get(COLLECTION_NAME)
        for document in documents:
            collection.data.insert(
                properties={
                    "title": document["title"],
                    "text": document["text"],
                },
                vector=document["vector"],
            )

    def search(self, vector: list[float], *, limit: int = 3) -> list[dict[str, Any]]:
        result = self.client.collections.get(COLLECTION_NAME).query.near_vector(
            near_vector=vector,
            limit=limit,
            return_metadata=MetadataQuery(distance=True),
        )
        return [_as_hit(obj) for obj in result.objects]

    def hybrid_search(
        self,
        query: str,
        vector: list[float],
        *,
        limit: int = 3,
        alpha: float = 0.5,
    ) -> list[dict[str, Any]]:
        result = self.client.collections.get(COLLECTION_NAME).query.hybrid(
            query=query,
            vector=vector,
            alpha=alpha,
            limit=limit,
            return_metadata=MetadataQuery(score=True),
        )
        return [_as_hit(obj) for obj in result.objects]


def _as_hit(obj: Any) -> dict[str, Any]:
    metadata = obj.metadata
    distance = getattr(metadata, "distance", None)
    score = getattr(metadata, "score", None)
    return {
        "title": obj.properties.get("title"),
        "text": obj.properties.get("text"),
        "distance": distance,
        "score": score,
    }
