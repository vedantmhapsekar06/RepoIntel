"""Score retrieval on questions with known answers.

    python -m eval.run --name baseline            # run from the backend folder
    python -m eval.run --name x --set rerank=false --budget 45000

An expected entry such as "A|B" counts as found if either is there. "expect" names symbols that must
be among the sources; "show" holds code that must be visible in what the model is actually sent.
Repositories are pinned to a commit. Tune on the "tuning" split; "held-out" is the honest number.
No LLM is involved, so this costs nothing to run.
"""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from app import embeddings, graph as graphs, ingest, retrieval
from app.config import get_settings
from app.library import Index
from app.vectorstore import LocalStore

HERE = Path(__file__).parent


def checkout(work: Path, name: str, url: str, commit: str) -> Path:
    folder = work / "src" / name
    if not folder.exists():
        folder.mkdir(parents=True)
        for args in (["init", "-q"], ["fetch", "-q", "--depth", "1", url, commit], ["checkout", "-q", "FETCH_HEAD"]):
            subprocess.run(["git", "-C", str(folder), "-c", "core.longpaths=true", *args], check=True)
    found = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    if found.stdout.strip() != commit:
        raise SystemExit(f"{folder} is not at {commit}. Delete it and run again.")
    return folder


def load(work: Path, name: str, spec: dict) -> tuple[Index, LocalStore, str]:
    s = get_settings()
    files, _ = ingest.read_sources(checkout(work, name, spec["url"], spec["commit"]), s.max_file_kb, s.max_files)
    graph, chunks, _ = graphs.build(files)
    texts = [c.text for c in chunks]
    key = hashlib.sha256("\0".join([s.embedding_model, *texts]).encode()).hexdigest()[:16]
    store = LocalStore(work / "vectors")
    namespace = f"{name}-{key}"
    if not store._file(namespace).exists():
        store.add(namespace, embeddings.embed_documents(texts), [])
    return Index(graph, [c.to_dict() for c in chunks], files), store, namespace


def score(expect: list[str], names: list[str]) -> dict:
    ranks = [min((names.index(o) + 1 for o in e.split("|") if o in names), default=0) for e in expect]
    hits = [r for r in ranks if r]
    return {"recall": len(hits) / len(expect), "complete": len(hits) == len(expect),
            "rr": 1 / min(hits) if hits else 0.0, "missing": [e for e, r in zip(expect, ranks) if not r]}


def visible(show: list[str], context: str) -> float:
    return sum(any(o in context for o in item.split("|")) for item in show) / len(show)


def summary(rows: list[dict]) -> str:
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    return f"recall {mean('recall'):.1%}  key lines {mean('shown'):.1%}  all found {mean('complete'):.1%}  MRR {mean('rr'):.3f}  ({len(rows)} questions)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="latest")
    ap.add_argument("--repos", default="")
    ap.add_argument("--budget", type=int, default=get_settings().groq_context_chars)
    ap.add_argument("--set", action="append", default=[], metavar="SETTING=VALUE", help="override a setting")
    ap.add_argument("--index-only", action="store_true")
    args = ap.parse_args()
    s = get_settings()
    for item in args.set:
        key, value = item.split("=", 1)
        setattr(s, key, type(getattr(s, key))(json.loads(value)))

    work = s.data_dir / "eval"
    data = json.loads((HERE / "questions.json").read_text("utf-8"))
    rows = []
    for name, spec in data.items():
        if args.repos and name not in args.repos.split(","):
            continue
        index, store, namespace = load(work, name, spec)
        known = {d["qualname"] for _, d in index.graph.nodes(data=True)}
        for item in spec["questions"]:
            for option in "|".join(item["expect"]).split("|"):
                if option not in known:
                    raise SystemExit(f"{name}: expected symbol {option} does not exist")
            wanted = {o for e in item["expect"] for o in e.split("|")}
            code = "\n".join("\n".join(index.files[d["path"]].splitlines()[d["start"] - 1:d["end"]])
                             for _, d in index.graph.nodes(data=True) if d["qualname"] in wanted)
            for snippet in item["show"]:
                if not visible([snippet], code):
                    raise SystemExit(f"{name}: {snippet!r} is not in {wanted}")
        if args.index_only:
            continue
        retrieval.search(index, store, namespace, "warm up", budget=args.budget)
        for item in spec["questions"]:
            t = time.perf_counter()
            sources = retrieval.search(index, store, namespace, item["q"], budget=args.budget)
            names = [index.graph.nodes[x.node_id]["qualname"] for x in sources]
            rows.append({"repo": name, "split": spec["split"], "type": item["type"], "q": item["q"],
                         "seconds": time.perf_counter() - t, "sources": names, "chars": len(context := retrieval.build_context(index.graph, sources)),
                         "shown": visible(item["show"], context)} | score(item["expect"], names))
    if not rows:
        return
    out = work / "results" / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1), "utf-8")
    print(f"== {args.name} (budget {args.budget})")
    for split in ("tuning", "held-out"):
        part = [r for r in rows if r["split"] == split]
        if part:
            print(f"{split:9} {summary(part)}")
    for kind in sorted({r["type"] for r in rows}):
        print(f"  {kind:8} {summary([r for r in rows if r['type'] == kind])}")
    print(f"median {np.median([r['seconds'] for r in rows]):.2f}s per question, "
          f"prompt {np.median([r['chars'] for r in rows]):.0f} chars (max {max(r['chars'] for r in rows)})")


if __name__ == "__main__":
    main()
