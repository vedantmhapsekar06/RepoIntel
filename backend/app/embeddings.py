"""Sentence Transformers wrapper. The model loads on first use and is shared."""

import threading
from collections.abc import Callable

import numpy as np

from .config import get_settings

_lock = threading.Lock()
_model = None


def _get_model():
    global _model
    with _lock:
        if _model is None:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(get_settings().embedding_model)
        return _model


def _encode(texts: list[str]) -> np.ndarray:
    return _get_model().encode(texts, batch_size=32, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def embed_documents(texts: list[str], progress: Callable[[int, int], None] = lambda *_: None) -> np.ndarray:
    # Similar lengths together means less padding, which is much faster on CPU.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out: np.ndarray | None = None
    for i in range(0, len(order), 64):
        batch = order[i:i + 64]
        vectors = _encode([texts[j] for j in batch])
        if out is None:
            out = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
        out[batch] = vectors
        progress(min(i + 64, len(order)), len(order))
    return out if out is not None else np.zeros((0, 1), dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    return _encode([get_settings().embedding_query_prefix + text])[0]
