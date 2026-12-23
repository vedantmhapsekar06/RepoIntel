"""Cross-encoder that reads the question and a piece of code together and scores the match."""

import threading

from .config import get_settings

_lock = threading.Lock()
_model = None


def _get_model():
    global _model
    with _lock:
        if _model is None:
            from sentence_transformers import CrossEncoder

            s = get_settings()
            _model = CrossEncoder(s.rerank_model, max_length=s.rerank_tokens)
        return _model


def score(question: str, texts: list[str]) -> list[float]:
    """Relevance between 0 and 1 for each text."""
    if not texts:
        return []
    return [float(x) for x in _get_model().predict([(question, t) for t in texts], batch_size=16, show_progress_bar=False)]
