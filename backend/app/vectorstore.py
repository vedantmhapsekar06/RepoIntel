"""Vector search behind one small interface: Pinecone, or a local NumPy file without a key.

Vector ids are chunk positions; the chunk text itself stays on this machine.
"""

import time
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import get_settings


class VectorStore(Protocol):
    name: str

    def add(self, namespace: str, vectors: np.ndarray, metadata: list[dict]) -> None: ...
    def search(self, namespace: str, vector: np.ndarray, k: int) -> list[tuple[int, float]]: ...
    def delete(self, namespace: str) -> None: ...


class LocalStore:
    name = "local"

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self._load = lru_cache(maxsize=8)(lambda ns: np.load(self._file(ns)))

    def _file(self, namespace: str) -> Path:
        return self.folder / f"{namespace}.npy"

    def add(self, namespace, vectors, metadata):
        np.save(self._file(namespace), vectors)

    def search(self, namespace, vector, k):
        scores = self._load(namespace) @ vector
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]

    def delete(self, namespace):
        self._load.cache_clear()
        self._file(namespace).unlink(missing_ok=True)


class PineconeStore:
    name = "pinecone"

    def __init__(self, client, index_name: str, cloud: str, region: str):
        self.client, self.index_name, self.cloud, self.region = client, index_name, cloud, region
        self._index = None

    def _open(self, dimension: int | None = None):
        if self._index is None:
            if dimension and not self.client.has_index(self.index_name):
                from pinecone import ServerlessSpec

                self.client.create_index(name=self.index_name, dimension=dimension, metric="cosine",
                                         spec=ServerlessSpec(cloud=self.cloud, region=self.region))
            self._index = self.client.Index(self.index_name)
        return self._index

    def add(self, namespace, vectors, metadata):
        index = self._open(vectors.shape[1])
        items = [{"id": str(i), "values": v.tolist(), "metadata": m}
                 for i, (v, m) in enumerate(zip(vectors, metadata))]
        for i in range(0, len(items), 100):
            index.upsert(vectors=items[i:i + 100], namespace=namespace)
        # Writes become searchable a moment later; wait so the first question is not empty.
        for _ in range(30):
            entry = (index.describe_index_stats().namespaces or {}).get(namespace)
            if entry and entry.vector_count >= len(items):
                return
            time.sleep(1)

    def search(self, namespace, vector, k):
        res = self._open().query(vector=vector.tolist(), top_k=k, namespace=namespace)
        return [(int(m.id), float(m.score)) for m in res.matches]

    def delete(self, namespace):
        self._open().delete(delete_all=True, namespace=namespace)


@lru_cache
def get_store(name: str | None = None) -> VectorStore:
    s = get_settings()
    if (name or default_store()) == "pinecone":
        if not s.pinecone_api_key:
            raise RuntimeError("This repository was indexed in Pinecone. Set PINECONE_API_KEY or re-index it.")
        from pinecone import Pinecone

        return PineconeStore(Pinecone(api_key=s.pinecone_api_key), s.pinecone_index, s.pinecone_cloud, s.pinecone_region)
    return LocalStore(s.data_dir / "vectors")


def default_store() -> str:
    return "pinecone" if get_settings().pinecone_api_key else "local"
