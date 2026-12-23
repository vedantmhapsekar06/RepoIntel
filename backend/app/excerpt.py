"""Show the parts of a source that matter, so more sources fit in the prompt.

Docstrings shrink to their first paragraph, classes to an outline, and code that is still too long to
the lines closest to the question. Line numbers stay real and every gap is marked with "…".
"""

import ast
from functools import lru_cache

from .keywords import KeywordIndex, tokenize

GAP = "…"
SPREAD = 4  # how many lines around a relevant one share its relevance
DEF = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


@lru_cache(maxsize=512)
def _skippable(text: str) -> tuple[frozenset[int], dict[int, frozenset[int]]]:
    """Docstring lines after the first paragraph, and for each class (by line) its method bodies."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return frozenset(), {}
    lines, docs, bodies = text.splitlines(), set(), {}
    for node in ast.walk(tree):
        if not isinstance(node, (*DEF, ast.Module)) or not node.body:
            continue
        first = node.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            line = first.lineno + 1
            while line <= first.end_lineno and lines[line - 1].strip():
                line += 1
            docs.update(range(line, first.end_lineno))  # the closing quotes stay
        if isinstance(node, ast.ClassDef):
            hidden = set()
            for item in node.body:
                if isinstance(item, DEF):
                    hidden.update(range(item.body[0].lineno, item.end_lineno + 1))
                    hidden.discard(item.lineno)
            bodies[node.lineno] = frozenset(hidden)
            for decorator in node.decorator_list:
                bodies[decorator.lineno] = bodies[node.lineno]
    return frozenset(docs), bodies


def excerpt(text: str, path: str, start: int, end: int, limit: int, query: str, keywords: KeywordIndex,
            links: set[int] = frozenset(), outline: bool = False) -> str:
    """Numbered lines `start` to `end` of a file in about `limit` characters. `links` are lines to favour."""
    lines = text.splitlines()
    end = min(end, len(lines))
    docs, bodies = _skippable(text) if path.endswith((".py", ".pyi")) else (frozenset(), {})
    hidden = docs | (bodies.get(start, frozenset()) if outline else frozenset())
    shown = {i: f"{i}: {lines[i - 1]}"[:400] for i in range(start, end + 1) if i not in hidden and lines[i - 1].strip()}

    if sum(len(t) + 1 for t in shown.values()) > limit:
        wanted = {t: keywords.rarity(t) for t in set(tokenize(query))}
        value = dict.fromkeys(shown, 0.0)
        for i in shown:
            worth = sum(wanted.get(t, 0.0) for t in set(tokenize(lines[i - 1]))) + (8.0 if i in links else 0.0)
            if worth:
                for j in range(i - SPREAD, i + SPREAD + 1):
                    if j in value:
                        value[j] += worth / (1 + abs(i - j))
        head = list(shown)[:2]  # what this is, before what it does
        keep, used = set(), 0
        for i in head + sorted((i for i in shown if i not in head), key=lambda i: (-value[i], i)):
            if keep and used + len(shown[i]) + 1 > limit:
                break
            keep.add(i)
            used += len(shown[i]) + 1
        shown = {i: t for i, t in shown.items() if i in keep}

    out, last = [], start - 1
    for i, line in shown.items():
        if any(lines[j - 1].strip() for j in range(last + 1, i)):
            out.append(GAP)
        out.append(line)
        last = i
    if any(lines[j - 1].strip() for j in range(last + 1, end + 1)):
        out.append(GAP)
    return "\n".join(out)
