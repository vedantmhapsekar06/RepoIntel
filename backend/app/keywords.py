"""BM25 keyword search that understands identifiers.

Vectors blur exact words. This finds them: names, error messages, config keys. `prepare_body`
and `prepareBody` are indexed whole and as "prepare" and "body".
"""

import re
from collections import Counter, defaultdict

import numpy as np

K1, B = 1.2, 0.75
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_STOP = set("""a an and are as at be by can do does for from get gets how i if in into is it its my of on or
that the there this to was what when where which who why will with work works code come comes file function class
method module def self return none true false import""".split())


def _stem(word: str) -> str:
    """Fold common endings so "handles", "handled" and "handling" all meet "handle"."""
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        word = word[:-2] if word.endswith("sses") else word[:-1]
    for end in ("ing", "ed"):
        if word.endswith(end) and len(word) - len(end) >= 4:
            word = word[: -len(end)]
            break
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def tokenize(text: str) -> list[str]:
    out = []
    for word in _WORD.findall(text):
        parts = [p.lower() for p in _PART.findall(word)]
        if len(parts) > 1:
            out.append(word.lower().strip("_"))
        out += [_stem(p) for p in parts if len(p) > 1 and p not in _STOP]
    return out


class KeywordIndex:
    def __init__(self, texts: list[str]):
        counts = [Counter(tokenize(t)) for t in texts]
        lengths = np.array([sum(c.values()) for c in counts], dtype=np.float32)
        norm = K1 * (1 - B + B * lengths / max(float(lengths.mean()) if len(texts) else 1.0, 1.0))
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, c in enumerate(counts):
            for token, n in c.items():
                postings[token].append((i, n))
        self.size = len(texts)
        self.weights: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for token, found in postings.items():
            ids = np.array([i for i, _ in found])
            n = np.array([n for _, n in found], dtype=np.float32)
            idf = np.log(1 + (self.size - len(found) + 0.5) / (len(found) + 0.5))
            self.weights[token] = (ids, idf * n * (K1 + 1) / (n + norm[ids]))

    def rarity(self, token: str) -> float:
        n = len(self.weights[token][0]) if token in self.weights else self.size
        return float(np.log(1 + (self.size - n + 0.5) / (n + 0.5)))

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = np.zeros(self.size, dtype=np.float32)
        for token in set(tokenize(query)):
            if token in self.weights:
                ids, weight = self.weights[token]
                scores[ids] += weight
        top = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]
