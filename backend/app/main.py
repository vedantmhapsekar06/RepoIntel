import json
import logging
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import embeddings, llm, retrieval, vectorstore
from .config import ROOT, get_settings
from .graph import is_test
from .ingest import IngestError
from .library import STAGES, Index, Library

log = logging.getLogger("repointel")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.library = Library()
    # Loading the model takes several seconds; do it now rather than during the first question.
    threading.Thread(target=embeddings.embed_query, args=("warm up",), daemon=True).start()
    yield


app = FastAPI(title="RepoIntel", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=2000)  # leaves text/event-stream alone


class AnalyseRequest(BaseModel):
    url: str = Field(max_length=300)
    force: bool = False


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=40_000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[Turn] = Field(default=[], max_length=50)


def library(request: Request) -> Library:
    return request.app.state.library


def get_record(request: Request, repo_id: str) -> dict:
    record = library(request).get(repo_id)
    if not record:
        raise HTTPException(404, "That repository has not been analysed.")
    return record


def get_index(request: Request, repo_id: str) -> tuple[dict, Index]:
    record = get_record(request, repo_id)
    if not record.get("run"):
        raise HTTPException(409, "That repository is not ready yet.")
    return record, library(request).load(record)


def node_summary(index: Index, node_id: str) -> dict:
    d = index.graph.nodes[node_id]
    return {"id": node_id, "kind": d["kind"], "name": d["name"], "qualname": d["qualname"], "path": d["path"],
            "start": d["start"], "end": d["end"]}


@app.get("/api/config")
def config():
    s = get_settings()
    return {"llm": bool(s.llm), "model": f"{s.llm.model} on {s.llm.name}" if s.llm else "",
            "store": vectorstore.default_store(), "embedding_model": s.embedding_model, "stages": STAGES}


@app.get("/api/repos")
def list_repos(request: Request):
    return library(request).list()


@app.post("/api/repos", status_code=202)
def analyse(body: AnalyseRequest, request: Request):
    try:
        return library(request).submit(body.url, body.force)
    except IngestError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/repos/{repo_id}")
def repo(repo_id: str, request: Request):
    return get_record(request, repo_id)


@app.delete("/api/repos/{repo_id}", status_code=204)
def delete_repo(repo_id: str, request: Request):
    get_record(request, repo_id)
    if not library(request).delete(repo_id):
        raise HTTPException(409, "Wait for the analysis to finish before removing this repository.")


@app.get("/api/repos/{repo_id}/graph")
def graph(repo_id: str, request: Request, level: Literal["files", "symbols"] = "symbols",
          tests: bool = False, limit: int = 500):
    """The part of the graph worth drawing: the best-connected nodes, up to `limit`."""
    _, index = get_index(request, repo_id)
    g = index.graph
    kinds = {"file"} if level == "files" else {"file", "class", "function", "method"}
    nodes = [n for n, d in g.nodes(data=True) if d["kind"] in kinds and (tests or not is_test(d["path"]))
             and (d["language"] not in {"Docs", "Config"})]
    total = len(nodes)
    keep = set(sorted(nodes, key=lambda n: -g.degree(n))[:max(1, min(limit, 2000))])
    links: dict[tuple[str, str, str], int] = {}
    if level == "files":
        for u, v, k in g.edges(keys=True):  # roll symbol relationships up to their files
            a, b = g.nodes[u]["path"], g.nodes[v]["path"]
            if k != "contains" and a != b and a in keep and b in keep:
                kind = "imports" if k == "imports" else "calls"
                links[a, b, kind] = links.get((a, b, kind), 0) + 1
    else:
        links = {(u, v, k): 1 for u, v, k in g.subgraph(keep).edges(keys=True)}
    return {"nodes": [node_summary(index, n) | {"degree": g.degree(n)} for n in keep],
            "links": [{"source": u, "target": v, "type": k, "weight": w} for (u, v, k), w in links.items()],
            "total": total}


@app.get("/api/repos/{repo_id}/files")
def files(repo_id: str, request: Request):
    """Every indexed file with the classes and functions it defines."""
    _, index = get_index(request, repo_id)
    out = {p: {"path": p, "symbols": []} for p in index.files}
    for n, d in index.graph.nodes(data=True):
        if d["kind"] in {"class", "function", "method"}:
            out[d["path"]]["symbols"].append(node_summary(index, n))
    return list(out.values())


@app.get("/api/repos/{repo_id}/file")
def file(repo_id: str, path: str, request: Request):
    _, index = get_index(request, repo_id)
    if path not in index.files:
        raise HTTPException(404, "That file is not in the index.")
    return {"path": path, "content": index.files[path], "language": index.graph.nodes[path]["language"]}


@app.get("/api/repos/{repo_id}/node")
def node(repo_id: str, id: str, request: Request):
    _, index = get_index(request, repo_id)
    g = index.graph
    if id not in g:
        raise HTTPException(404, "That symbol is not in the graph.")
    d = g.nodes[id]
    return node_summary(index, id) | {
        "signature": d["signature"], "doc": d["doc"][:1500],
        "outgoing": [{"type": k, "node": node_summary(index, v)} for _, v, k in g.out_edges(id, keys=True)],
        "incoming": [{"type": k, "node": node_summary(index, u)} for u, _, k in g.in_edges(id, keys=True)],
    }


@app.post("/api/repos/{repo_id}/ask")
def ask(repo_id: str, body: AskRequest, request: Request):
    """Server-sent events: `sources` first, then `token`s, then `done` (or `error` / `notice`)."""
    record, index = get_index(request, repo_id)
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Ask a question first.")
    history = [t.model_dump() for t in body.history[-6:]]
    previous = next((t["content"] for t in reversed(history) if t["role"] == "user"), "")

    def event(name: str, data) -> str:
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"

    def run():
        try:
            service = get_settings().llm
            if record["model"] != get_settings().embedding_model:
                raise RuntimeError("The embedding model has changed since this repository was analysed. Update it first.")
            store = vectorstore.get_store(record["store"])
            sources = retrieval.search(index, store, record["run"], question, previous,
                                       service.context_chars if service else retrieval.MAX_CONTEXT_CHARS)
            yield event("sources", {"sources": [s.public(index.graph) for s in sources],
                                    "links": retrieval.relationships(index.graph, sources)})
            if not service:
                yield event("notice", "No LLM key is set, so there is no written answer. These are the parts "
                                      "of the code that match. Add GROQ_API_KEY or OPENROUTER_API_KEY to .env and "
                                      "restart the server.")
            else:
                messages = llm.build_messages(f"{record['owner']}/{record['name']}", question,
                                              retrieval.build_context(index.graph, sources),
                                              llm.trim_history(history, service.history_chars))
                for text in llm.stream_answer(service, messages):
                    yield event("token", text)
            yield event("done", {})
        except (llm.LLMError, RuntimeError) as exc:
            yield event("error", str(exc))
        except Exception:
            log.exception("Question failed")
            yield event("error", "Something went wrong while searching the code. The server log has details.")

    return StreamingResponse(run(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


dist = ROOT / "frontend" / "dist"
if dist.exists():  # after `npm run build`, one server runs the whole app
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
