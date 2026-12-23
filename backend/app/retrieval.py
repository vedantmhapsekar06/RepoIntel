"""Hybrid retrieval: vector and keyword search find entry points, graph traversal finds what they touch."""

import re
from dataclasses import dataclass, field

import networkx as nx

from . import embeddings, reranker
from .config import get_settings
from .excerpt import excerpt
from .graph import is_test
from .library import Index

VECTOR_K = 24
KEYWORD_K = 24
KEYWORD_WEIGHT = 0.2  # added to a cosine similarity of roughly 0.3 to 0.7
TEST_TRUST = 0.85
DOC_TRUST = 0.7
ABOUT_PROJECT = re.compile(
    r"\b(this|the) (project|repo|repository|library|package|codebase|app)\b.*\b(do|about|for)\b"
    r"|where (should|do|can) i (start|begin)|what is this\b", re.I)
ABOUT_DOCS = re.compile(r"\b(install|installation|documentation|docs|readme|tutorial|getting started)\b", re.I)
README_REASON = "introduces the project"
MAX_SEEDS = 7
MAX_CONNECTED = 9
MAX_CONTEXT_CHARS = 45_000
BEST_SHARE = 0.5  # the most of the budget one source may use
OTHER_SHARE = 0.15

# How much of a node's relevance flows along each relationship: (forwards, backwards).
FLOW = {
    "calls": (0.75, 0.6), "inherits": (0.75, 0.5), "references": (0.5, 0.45),
    "contains": (0.3, 0.45), "imports": (0.2, 0.15),
}
PHRASE = {
    "calls": ("called by {}", "calls {}"),
    "inherits": ("base class of {}", "subclass of {}"),
    "references": ("passed around in {}", "uses {}"),
    "contains": ("defined in {}", "contains {}"),
    "imports": ("imported by {}", "imports {}"),
}


@dataclass
class Source:
    node_id: str
    origin: str  # "match" (vector or name search) or "graph"
    reason: str
    score: float
    start: int = 0
    end: int = 0
    n: int = 0
    chunk: int | None = None
    code: str = field(default="", repr=False)

    def public(self, graph: nx.MultiDiGraph) -> dict:
        d = graph.nodes[self.node_id]
        return {"n": self.n, "id": self.node_id, "origin": self.origin, "reason": self.reason,
                "score": round(self.score, 3), "kind": d["kind"], "name": d["qualname"], "path": d["path"],
                "start": self.start, "end": self.end}


def _name_matches(graph: nx.MultiDiGraph, question: str) -> list[str]:
    """Symbols the question names outright: `Foo.bar`, snake_case, CamelCase, call() or file.py."""
    words = set(re.findall(r"[A-Za-z_][\w./]*", question))
    quoted = set(re.findall(r"`([^`]+)`", question)) | set(re.findall(r"([A-Za-z_][\w.]*)\(", question))
    quoted = {q.strip().rstrip("()") for q in quoted}
    explicit = {w.rstrip("./") for w in words if "_" in w.strip("_") or "." in w.rstrip("./")
                or re.search(r"[a-z][A-Z]", w)} | quoted
    # A lone capitalised word may be a class ("Flask"), but sentence starters rarely are.
    capitalised = {w for w in words if w[:1].isupper()}
    if not explicit and not capitalised:
        return []
    hits = []
    for node, d in graph.nodes(data=True):
        if d["kind"] == "external":
            continue
        if d["name"] in explicit or d["qualname"] in explicit or (d["kind"] == "class" and d["name"] in capitalised):
            hits.append((d["qualname"] not in explicit, is_test(d["path"]), -graph.degree(node), node))
    return [h[-1] for h in sorted(hits)[:4]]


def search(index: Index, store, namespace: str, question: str, previous: str = "",
           budget: int = MAX_CONTEXT_CHARS) -> list[Source]:
    graph = index.graph
    # Short follow-ups ("where is it called?") only make sense with the question before them.
    query = f"{previous}\n{question}" if previous and len(question.split()) <= 10 else question
    about_tests = "test" in question.lower()

    settings = get_settings()
    vector = store.search(namespace, embeddings.embed_query(query), VECTOR_K)
    keyword = index.keywords.search(query, KEYWORD_K) if settings.keyword_search else []
    overview = bool(ABOUT_PROJECT.search(question))
    doc_trust = 1.0 if overview or ABOUT_DOCS.search(question) else DOC_TRUST
    seeds = _candidates(index, vector, keyword, about_tests, doc_trust)
    if settings.rerank:
        best = sorted(seeds.values(), key=lambda s: -s.score)[: settings.rerank_candidates]
        _rerank(index, query, best, about_tests, doc_trust)
        seeds = {s.node_id: s for s in best}
    top = max((s.score for s in seeds.values()), default=1.0)
    pinned = {n: "named in your question" for n in _name_matches(graph, query)}
    if settings.keyword_search:
        pinned |= {n: "contains the text you quoted" for n in _phrase_matches(index, query, about_tests)}
    if overview:
        readmes = [p for p in index.files if p.rsplit("/", 1)[-1].lower().startswith("readme")]
        pinned |= {p: README_REASON for p in sorted(readmes, key=lambda p: (p.count("/"), p))[:1]}
    for node, reason in pinned.items():
        d = graph.nodes[node]
        seeds[node] = Source(node, "match", reason, top + 0.05, d["start"], d["end"])
    matches = sorted(seeds.values(), key=lambda s: -s.score)[:MAX_SEEDS]
    return _with_code(index, query, matches, _expand(graph, matches, about_tests), budget)


def _trust(graph: nx.MultiDiGraph, node: str, about_tests: bool, doc_trust: float = DOC_TRUST) -> float:
    """Tests and changelogs mention everything and explain little; docs are useful but are not the code."""
    path = graph.nodes[node]["path"]
    if is_test(path) and not about_tests:
        return TEST_TRUST
    if path.rsplit("/", 1)[-1].upper().startswith(("CHANGE", "HISTORY", "NEWS")):
        return 0.7
    return doc_trust if graph.nodes[node]["language"] == "Docs" else 1.0


def _candidates(index: Index, vector: list[tuple[int, float]], keyword: list[tuple[int, float]],
                about_tests: bool, doc_trust: float) -> dict[str, Source]:
    """Vector similarity plus a bonus for shared words, best chunk per symbol."""
    seeds: dict[str, Source] = {}
    similar = dict(vector)
    floor = min(similar.values(), default=0.0)  # what a chunk only found by keywords gets for similarity
    words = dict(keyword)
    best_words = max(words.values(), default=1.0)
    for chunk_id in dict.fromkeys([*similar, *words]):
        c = index.chunks[chunk_id]
        node = c["node_id"]
        score = similar.get(chunk_id, floor) + KEYWORD_WEIGHT * words.get(chunk_id, 0.0) / best_words
        score = max(score, 0.01) * _trust(index.graph, node, about_tests, doc_trust)  # expansion needs a positive weight
        if node not in seeds or score > seeds[node].score:
            reason = "similar to your question" if chunk_id in similar else "shares words with your question"
            seeds[node] = Source(node, "match", reason, score, c["start"], c["end"], chunk=chunk_id)
    return seeds


def _phrase_matches(index: Index, question: str, about_tests: bool) -> dict[str, int]:
    """{node: chunk} for code containing a quoted phrase of two or more words, such as an error message."""
    found: dict[str, int] = {}
    for phrase in re.findall(r"[\"“]([^\"”]+)[\"”]", question):
        words = re.findall(r"\w+", phrase.lower())
        if len(words) < 2:
            continue
        # Messages are often split over several string literals, so ignore everything between words.
        pattern = re.compile(r"\W+".join(map(re.escape, words)))
        for i, c in enumerate(index.chunks):
            if _trust(index.graph, c["node_id"], about_tests) == 1.0 and pattern.search(c["text"].lower()):
                found.setdefault(c["node_id"], i)
    return dict(list(found.items())[:3])


def _rerank(index: Index, question: str, sources: list[Source], about_tests: bool, doc_trust: float) -> None:
    """Blend each source's score with the cross-encoder's, in place."""
    weight, top = get_settings().rerank_weight, max((s.score for s in sources), default=1.0)
    texts = [index.chunks[s.chunk]["text"] for s in sources]
    for s, relevance in zip(sources, reranker.score(question, texts)):
        relevance *= _trust(index.graph, s.node_id, about_tests, doc_trust)
        s.score = max((1 - weight) * s.score + weight * top * relevance, 0.01)  # expansion needs a positive weight


def _expand(graph: nx.MultiDiGraph, matches: list[Source], about_tests: bool, hops: int = 2) -> list[Source]:
    """Spread relevance outwards from the matches. Nodes reached from several matches rank higher."""
    chosen = {m.node_id for m in matches}
    total: dict[str, float] = {}
    best: dict[str, tuple[float, str]] = {}
    frontier = {m.node_id: m.score for m in matches}
    for _ in range(hops):
        reached: dict[str, float] = {}
        for node, score in frontier.items():
            links = [(v, k, 0) for _, v, k in graph.out_edges(node, keys=True)]
            links += [(u, k, 1) for u, _, k in graph.in_edges(node, keys=True)]
            for other, kind, direction in links:
                d = graph.nodes[other]
                if d["kind"] == "external" or other in chosen:
                    continue
                fan = graph.in_degree(other) if direction == 0 else graph.out_degree(other)
                value = score * FLOW[kind][direction] / (1 + fan / 40)  # damp hubs that touch everything
                if is_test(d["path"]) and not about_tests:
                    value *= 0.3
                if d["kind"] == "file":
                    value *= 0.5
                reached[other] = max(reached.get(other, 0), value)
                total[other] = total.get(other, 0) + value
                if value > best.get(other, (0, ""))[0]:
                    best[other] = (value, PHRASE[kind][direction].format(graph.nodes[node]["qualname"]))
        frontier = {n: v * 0.5 for n, v in sorted(reached.items(), key=lambda x: -x[1])[:25]}
    ranked = sorted(total.items(), key=lambda x: -x[1])[:MAX_CONNECTED]
    return [Source(n, "graph", best[n][1], score, graph.nodes[n]["start"], graph.nodes[n]["end"]) for n, score in ranked]


def _with_code(index: Index, query: str, matches: list[Source], connected: list[Source], budget: int) -> list[Source]:
    """Attach source code, best first, within `budget` characters. A third is kept for connected code."""
    graph, out, used = index.graph, [], 0
    ids = {s.node_id for s in matches + connected}
    for s in matches + connected:
        # The best match is usually where the answer is, so it may take more.
        limit = min(12_000, int(budget * (OTHER_SHARE if out else BEST_SHARE)))
        d = graph.nodes[s.node_id]
        if d["kind"] == "file" and s.origin == "graph":
            s.start, s.end = 1, min(d["end"], 40)
        elif d["kind"] != "file":  # prefer the whole definition to the window that matched
            s.start, s.end = d["start"], d["end"]
        links = {e["line"] for _, v, e in graph.out_edges(s.node_id, data=True) if v in ids and e.get("line")}
        focus = "" if s.reason == README_REASON else query  # a README explains itself from the top
        s.code = excerpt(index.files[d["path"]], d["path"], s.start, s.end, limit, focus, index.keywords,
                         links, outline=d["kind"] == "class")
        size = len(_block(graph, s)) + 2
        if out and used + size > (budget * 2 // 3 if s.origin == "match" else budget):
            continue
        used += size
        s.n = len(out) + 1
        out.append(s)
    return out


def relationships(graph: nx.MultiDiGraph, sources: list[Source]) -> list[dict]:
    ids = {s.node_id for s in sources}
    return [{"source": u, "target": v, "type": k} for u, v, k in graph.subgraph(ids).edges(keys=True)]


def _callers(graph: nx.MultiDiGraph, node: str, limit: int = 8) -> str:
    found = [(is_test(graph.nodes[u]["path"]), graph.nodes[u]["qualname"], graph.nodes[u]["path"], e.get("line"))
             for u, _, k, e in graph.in_edges(node, keys=True, data=True) if k == "calls"]
    if not found:
        return ""
    names = [f"{name} ({path}:{line})" for _, name, path, line in sorted(found)[:limit]]
    more = f" and {len(found) - limit} more" if len(found) > limit else ""
    return "\nCalled by: " + ", ".join(names) + more


def _block(graph: nx.MultiDiGraph, s: Source) -> str:
    d = graph.nodes[s.node_id]
    callers = _callers(graph, s.node_id) if s.origin == "match" and d["kind"] != "file" else ""
    return f"[{s.n}] {d['kind']} {d['qualname']} — {d['path']}:{s.start}-{s.end} ({s.reason})\n{s.code}{callers}"


def build_context(graph: nx.MultiDiGraph, sources: list[Source]) -> str:
    blocks = [_block(graph, s) for s in sources]
    number = {s.node_id: s.n for s in sources}
    links = [f"[{number[r['source']]}] {r['type']} [{number[r['target']]}]" for r in relationships(graph, sources)]
    return "\n\n".join(blocks) + "\n\nRelationships between these sources:\n" + ("\n".join(links) or "none found")
