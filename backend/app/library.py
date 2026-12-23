"""Indexed repositories: the analysis pipeline, its progress, and what it leaves on disk.

Each analysis writes to a new run folder, and the record switches to it only on success, so
re-indexing never breaks a repository that already works.
"""

import json
import logging
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property

import networkx as nx

from . import embeddings, graph as graphs, ingest, vectorstore
from .config import get_settings
from .keywords import KeywordIndex

log = logging.getLogger("repointel")
STAGES = ["clone", "parse", "embed", "store"]


@dataclass
class Index:
    graph: nx.MultiDiGraph
    chunks: list[dict]
    files: dict[str, str]

    @cached_property
    def keywords(self) -> KeywordIndex:
        return KeywordIndex([c["text"] for c in self.chunks])


class Library:
    def __init__(self):
        self.dir = get_settings().data_dir
        self.records_dir = self.dir / "records"
        self.runs_dir = self.dir / "runs"
        for d in (self.records_dir, self.runs_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="index")
        self._cache: OrderedDict[str, Index] = OrderedDict()
        self._records: dict[str, dict] = {}
        for file in self.records_dir.glob("*.json"):
            record = json.loads(file.read_text("utf-8"))
            if record["status"] in {"queued", "running"}:  # the server stopped mid-analysis
                self._finish_failed(record, "The analysis was interrupted. Run it again.")
            self._records[record["id"]] = record

    # -- records -------------------------------------------------------------

    def list(self) -> list[dict]:
        with self._lock:
            return sorted((dict(r) for r in self._records.values()), key=lambda r: -r["created"])

    def get(self, repo_id: str) -> dict | None:
        with self._lock:
            record = self._records.get(repo_id)
            return dict(record) if record else None

    def _update(self, repo_id: str, save: bool = True, **changes) -> None:
        with self._lock:
            record = self._records[repo_id]
            record.update(changes)
            if save:
                self._save(record)

    def _save(self, record: dict) -> None:
        (self.records_dir / f"{record['id']}.json").write_text(json.dumps(record), "utf-8")

    def _finish_failed(self, record: dict, message: str) -> None:
        record.update(status="ready" if record.get("run") else "failed", error=message)
        self._save(record)

    # -- pipeline ------------------------------------------------------------

    def submit(self, url: str, force: bool = False) -> dict:
        ref = ingest.parse_github_url(url)
        with self._lock:
            record = self._records.get(ref.id)
            if record and (record["status"] in {"queued", "running"} or (record["status"] == "ready" and not force)):
                return dict(record)
            record = record or {"id": ref.id, "owner": ref.owner, "name": ref.name, "url": ref.url, "run": None}
            record.update(status="queued", stage="clone", progress=0.0, error=None, created=time.time())
            self._records[ref.id] = record
            self._save(record)
            self._pool.submit(self._run, ref)
            return dict(record)

    def _run(self, ref: ingest.RepoRef) -> None:
        run = f"{ref.id}-{int(time.time() * 1000):x}"
        folder = self.runs_dir / run
        previous = self.get(ref.id)
        try:
            self._analyse(ref, run, folder)
        except Exception as exc:
            ingest.remove_tree(folder)
            if isinstance(exc, ingest.IngestError):
                message = str(exc)
            else:
                log.exception("Indexing %s failed", ref.id)
                message = f"Analysis failed unexpectedly ({type(exc).__name__}). The server log has details."
            with self._lock:
                self._finish_failed(self._records[ref.id], message)
        else:
            if previous and previous.get("run"):
                self._discard(previous)

    def _analyse(self, ref: ingest.RepoRef, run: str, folder) -> None:
        s = get_settings()
        started = time.time()

        def stage(name: str, progress: float = 0.0, save: bool = False):
            self._update(ref.id, save=save, status="running", stage=name, progress=progress)

        stage("clone", save=True)
        info = ingest.fetch_repo_info(ref, s.max_repo_mb)
        checkout = folder / "checkout"
        commit = ingest.clone_repo(ref, checkout)

        stage("parse")
        files, skipped = ingest.read_sources(checkout, s.max_file_kb, s.max_files)
        if not files:
            raise ingest.IngestError("No source files found in this repository.")
        graph, chunks, failed = graphs.build(files)
        if len(chunks) > s.max_chunks:
            raise ingest.IngestError(
                f"This repository needs {len(chunks)} embeddings; the limit is {s.max_chunks} (MAX_CHUNKS).")

        stage("embed")
        vectors = embeddings.embed_documents([c.text for c in chunks], lambda done, total: stage("embed", done / total))

        stage("store")
        store = vectorstore.get_store()
        store.add(run, vectors, [{"path": c.path, "node_id": c.node_id[:500], "start": c.start, "end": c.end}
                                 for c in chunks])
        index = Index(graph, [c.to_dict() for c in chunks], files)
        payload = {"graph": nx.node_link_data(graph, edges="edges"), "chunks": index.chunks, "files": files}
        (folder / "index.json").write_text(json.dumps(payload), "utf-8")
        ingest.remove_tree(checkout)

        with self._lock:
            self._remember(run, index)
            self._update(ref.id, status="ready", progress=1.0, error=None, run=run, commit=commit, store=store.name, model=s.embedding_model,
                         stats=graphs.stats(graph) | {"chunks": len(chunks), "skipped": skipped, "unparsed": len(failed)},
                         seconds=round(time.time() - started, 1), indexed=time.time(), **info)

    # -- data ------------------------------------------------------------------

    def _remember(self, run: str, index: Index) -> None:
        self._cache[run] = index
        self._cache.move_to_end(run)
        while len(self._cache) > 4:
            self._cache.popitem(last=False)

    def load(self, record: dict) -> Index:
        run = record["run"]
        with self._lock:
            if run not in self._cache:
                raw = json.loads((self.runs_dir / run / "index.json").read_text("utf-8"))
                self._remember(run, Index(nx.node_link_graph(raw["graph"], edges="edges"), raw["chunks"], raw["files"]))
            self._cache.move_to_end(run)
            return self._cache[run]

    def _discard(self, record: dict) -> None:
        with self._lock:
            self._cache.pop(record["run"], None)
        try:
            vectorstore.get_store(record.get("store")).delete(record["run"])
            ingest.remove_tree(self.runs_dir / record["run"])
        except Exception:
            log.exception("Could not fully remove %s", record["run"])

    def delete(self, repo_id: str) -> bool:
        """Remove a repository. Returns False while it is being analysed."""
        with self._lock:
            record = self._records[repo_id]
            if record["status"] in {"queued", "running"}:
                return False
            del self._records[repo_id]
            (self.records_dir / f"{repo_id}.json").unlink(missing_ok=True)
        if record.get("run"):
            self._discard(record)
        return True
