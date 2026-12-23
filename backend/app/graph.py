"""Build the NetworkX knowledge graph and the text chunks that get embedded."""

import ast
from collections import Counter
from dataclasses import asdict, dataclass

import networkx as nx

from .ingest import language_of
from .parser import Module, Resolver, Scope, Symbol, parse_module

WINDOW, OVERLAP = 35, 5  # lines; about what the embedding model can read at once
MAX_WINDOWS_PER_FILE = 40


@dataclass
class Chunk:
    node_id: str
    path: str
    start: int
    end: int
    text: str  # what is embedded: a short header plus the code

    def to_dict(self) -> dict:
        return asdict(self)


def build(files: dict[str, str]) -> tuple[nx.MultiDiGraph, list[Chunk], list[str]]:
    """Return the graph, the chunks to embed, and the Python files that failed to parse."""
    graph = nx.MultiDiGraph()
    modules: dict[str, Module] = {}
    failed: list[str] = []

    for path, source in files.items():
        lines = max(1, len(source.splitlines()))
        graph.add_node(path, kind="file", name=path.rsplit("/", 1)[-1], qualname=path, path=path,
                       start=1, end=lines, signature="", doc="", language=language_of(path))
        if path.endswith(".py"):
            mod = parse_module(path, source)
            if mod:
                modules[path] = mod
                graph.nodes[path]["doc"] = mod.doc
            else:
                failed.append(path)

    for mod in modules.values():
        for s in mod.symbols:
            graph.add_node(s.id, kind=s.kind, name=s.name, qualname=s.qualname, path=s.path,
                           start=s.start, end=s.end, signature=s.signature, doc=s.doc, language="Python")
            graph.add_edge(s.owner or s.path, s.id, key="contains")

    resolver = Resolver(modules)
    for mod in modules.values():
        _add_imports(graph, resolver, mod)
        for s in mod.symbols:
            if s.kind == "class":
                for base in resolver.base_ids(s.id):
                    graph.add_edge(s.id, base, key="inherits")
                loose = [n for n in s.node.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
                _add_uses(graph, resolver, s.id, loose, Scope(mod, s.id))
            else:
                # Decorators and defaults are evaluated outside the function's own scope.
                _add_uses(graph, resolver, s.id, s.node.body, resolver.function_scope(s))
                _add_uses(graph, resolver, s.id, [*s.node.decorator_list, s.node.args], Scope(mod, s.owner))
        loose = [n for n in mod.tree.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        _add_uses(graph, resolver, mod.path, loose, Scope(mod))

    chunks = [c for path, source in files.items() for c in _chunk_file(path, source, modules.get(path))]
    return graph, chunks, failed


def _add_imports(graph: nx.MultiDiGraph, resolver: Resolver, mod: Module) -> None:
    for base, level, name in mod.import_list:
        target = resolver.import_target(base, level, name, mod.path)
        if target and target[0] == "file":
            if target[1] != mod.path:
                graph.add_edge(mod.path, target[1], key="imports")
        elif target is None and level == 0:
            package = base.split(".")[0]
            ext = f"ext:{package}"
            if ext not in graph:
                graph.add_node(ext, kind="external", name=package, qualname=package, path="",
                               start=0, end=0, signature="", doc="", language="")
            graph.add_edge(mod.path, ext, key="imports")


def _add_uses(graph, resolver: Resolver, source: str, body: list, scope: Scope) -> None:
    calls, refs = resolver.uses(body, scope)
    for target, line in calls.items():
        if target != source:
            graph.add_edge(source, target, key="calls", line=line)
    for target in refs:
        if target != source and not graph.has_edge(source, target, "calls"):
            graph.add_edge(source, target, key="references")


# -- chunks -------------------------------------------------------------------


def _windows(start: int, end: int):
    while True:
        stop = min(end, start + WINDOW - 1)
        yield start, stop
        if stop >= end:
            return
        start = stop - OVERLAP + 1


def _chunk_file(path: str, source: str, mod: Module | None) -> list[Chunk]:
    lines = source.splitlines()
    if not source.strip():
        return []
    if mod is None:
        spans = list(_windows(1, len(lines)))[:MAX_WINDOWS_PER_FILE]
        return [Chunk(path, path, a, b, f"File: {path}\n" + "\n".join(lines[a - 1:b])) for a, b in spans]

    chunks = []
    for s in mod.symbols:
        chunks += _class_chunk(s, mod) if s.kind == "class" else _function_chunks(s, lines)

    # Whatever sits outside definitions: docstring, imports, constants, script code.
    covered = {i for s in mod.symbols if s.owner is None for i in range(s.start, s.end + 1)}
    loose = [i for i in range(1, len(lines) + 1) if i not in covered and lines[i - 1].strip()]
    outline = ", ".join(s.qualname for s in mod.symbols if s.owner is None)[:600]
    if loose:
        for i in range(0, len(loose), WINDOW):
            part = loose[i:i + WINDOW]
            text = "\n".join(lines[n - 1] for n in part)
            chunks.append(Chunk(path, path, part[0], part[-1], f"Module: {path}\nDefines: {outline}\n{text}"))
    return chunks


def _function_chunks(s: Symbol, lines: list[str]) -> list[Chunk]:
    header = f"File: {s.path}\n{s.kind.capitalize()}: {s.qualname}\n"
    return [Chunk(s.id, s.path, a, b, header + "\n".join(lines[a - 1:b])) for a, b in _windows(s.start, s.end)]


def _class_chunk(s: Symbol, mod: Module) -> list[Chunk]:
    members = [m.signature for m in mod.symbols if m.owner == s.id]
    text = "\n".join([f"File: {s.path}\nClass: {s.qualname}", s.signature, s.doc, *members])
    return [Chunk(s.id, s.path, s.start, s.end, text[:4000])]


# -- summaries ----------------------------------------------------------------


def stats(graph: nx.MultiDiGraph) -> dict:
    kinds = Counter(d["kind"] for _, d in graph.nodes(data=True))
    edges = Counter(k for _, _, k in graph.edges(keys=True))
    languages = Counter(d["language"] for _, d in graph.nodes(data=True) if d["kind"] == "file")
    return {
        "files": kinds["file"], "classes": kinds["class"],
        "functions": kinds["function"] + kinds["method"], "externals": kinds["external"],
        "relationships": sum(edges.values()), "edges": dict(edges),
        "languages": dict(languages.most_common()),
        "hubs": hubs(graph),
    }


def is_test(path: str) -> bool:
    parts = path.lower().split("/")
    return any(p in {"test", "tests", "testing"} for p in parts[:-1]) or parts[-1].startswith(("test_", "conftest"))


def hubs(graph: nx.MultiDiGraph, limit: int = 8) -> list[dict]:
    """The symbols that most other non-test code calls, inherits from or references."""
    counts = Counter()
    for u, v, k in graph.edges(keys=True):
        if k in {"calls", "inherits", "references"} and not is_test(graph.nodes[u]["path"]):
            counts[v] += 1
    ranked = [(n, c) for n, c in counts.most_common() if not is_test(graph.nodes[n]["path"])]
    return [{"id": n, "name": graph.nodes[n]["qualname"], "kind": graph.nodes[n]["kind"], "count": c}
            for n, c in ranked[:limit]]
