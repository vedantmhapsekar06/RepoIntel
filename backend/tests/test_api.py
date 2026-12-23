import json
import time
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import ingest, llm, vectorstore
from app.config import get_settings
from app.main import app


@pytest.fixture
def remote(monkeypatch, files):
    """Stand in for GitHub: "cloning" writes the fixture files."""
    def clone(ref, dest):
        if ref.name == "missing":
            raise ingest.IngestError("GitHub has no public repository at that address.")
        for path, text in files.items():
            (dest / path).parent.mkdir(parents=True, exist_ok=True)
            (dest / path).write_text(text, "utf-8")
        return "abc123"

    monkeypatch.setattr(ingest, "clone_repo", clone)
    monkeypatch.setattr(ingest, "fetch_repo_info", lambda ref, mb: {"description": "A shop", "stars": 3})
    return files


@pytest.fixture
def client(remote):
    with TestClient(app) as c:
        yield c


def analyse(client, url="acme/shop", **kw):
    repo_id = client.post("/api/repos", json={"url": url, **kw}).json()["id"]
    for _ in range(200):
        record = client.get(f"/api/repos/{repo_id}").json()
        if record["status"] in {"ready", "failed"}:
            return record
        time.sleep(0.02)
    raise AssertionError("analysis did not finish")


def ask(client, question, **kw):
    res = client.post("/api/repos/acme__shop/ask", json={"question": question, **kw})
    assert res.status_code == 200, res.text
    events = []
    for block in res.text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def test_analyse_then_browse(client):
    record = analyse(client)
    assert record["status"] == "ready", record
    assert record["stats"]["classes"] == 4 and record["stats"]["unparsed"] == 1
    assert record["commit"] == "abc123" and record["store"] == "local"

    g = client.get("/api/repos/acme__shop/graph").json()
    ids = {n["id"] for n in g["nodes"]}
    assert "shop/orders.py::OrderService" in ids and not any("test" in i for i in ids)
    assert all(l["source"] in ids and l["target"] in ids for l in g["links"])
    fg = client.get("/api/repos/acme__shop/graph?level=files").json()
    assert {"source": "shop/orders.py", "target": "shop/pricing.py", "type": "calls", "weight": 1} in fg["links"]

    node = client.get("/api/repos/acme__shop/node", params={"id": "shop/pricing.py::tax"}).json()
    assert "shop/pricing.py::total_price" in {e["node"]["id"] for e in node["incoming"]}
    assert "def tax" in client.get("/api/repos/acme__shop/file", params={"path": "shop/pricing.py"}).json()["content"]
    assert client.get("/api/repos/acme__shop/file", params={"path": "../../.env"}).status_code == 404


def test_question_combines_vector_and_graph(client):
    analyse(client)
    events = ask(client, "what does total_price do?")
    assert [e[0] for e in events] == ["sources", "notice", "done"]  # no key: evidence only
    sources = events[0][1]["sources"]
    assert sources[0]["name"] == "total_price" and sources[0]["reason"] == "named in your question"
    assert [s["n"] for s in sources] == list(range(1, len(sources) + 1))
    assert any(s["origin"] == "graph" for s in sources)
    assert any(l["type"] == "calls" for l in events[0][1]["links"])


def openrouter(monkeypatch, handler):
    monkeypatch.setattr(get_settings(), "openrouter_api_key", "test")
    real = llm.stream_answer
    monkeypatch.setattr(llm, "stream_answer", lambda s, m: real(s, m, httpx.MockTransport(handler)))


def test_answer_is_streamed_with_context_and_history(client, monkeypatch):
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        parts = [": OPENROUTER PROCESSING", ""] + [
            "data: " + json.dumps({"choices": [{"delta": {"content": t}}]}) for t in ("It adds ", "tax [1].")]
        return httpx.Response(200, text="\n\n".join([*parts, "data: [DONE]"]))

    analyse(client)
    openrouter(monkeypatch, handler)
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    events = ask(client, "what does total_price do?", history=history)
    assert "".join(d for n, d in events if n == "token") == "It adds tax [1]."
    assert [m["role"] for m in seen["messages"]] == ["system", "user", "assistant", "user"]
    assert "[1] function total_price — shop/pricing.py:6-8" in seen["messages"][-1]["content"]
    assert "Called by: OrderService.checkout (shop/orders.py:18)" in seen["messages"][-1]["content"]
    assert seen["stream"] is True


def test_llm_errors_reach_the_user(client, monkeypatch):
    analyse(client)
    openrouter(monkeypatch, lambda r: httpx.Response(401, json={}))
    name, data = ask(client, "tax?")[-1]
    assert name == "error" and "OPENROUTER_API_KEY" in data


def test_groq_request_fits_the_free_plan(client, remote, monkeypatch):
    body = "\n".join(f"    total_{i} = tax(cart[{i}]) + total_price(cart)  # step {i} of the checkout" for i in range(150))
    for n in range(12):
        remote[f"big{n}.py"] = f"from shop.pricing import tax, total_price\n\n\ndef checkout_{n}(cart):\n{body}\n"
    analyse(client)
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content), url=str(request.url))
        return httpx.Response(429, headers={"retry-after": "7"}, json={})

    openrouter(monkeypatch, handler)
    monkeypatch.setattr(get_settings(), "openrouter_api_key", "")
    monkeypatch.setattr(get_settings(), "groq_api_key", "test")
    history = [{"role": r, "content": "x" * 2000} for r in ("user", "assistant", "user", "assistant")]
    events = ask(client, "how does checkout use total_price and tax?", history=history)
    assert events[-1][0] == "error" and "Groq rate limit" in events[-1][1] and "7 seconds" in events[-1][1]
    assert seen["url"].startswith("https://api.groq.com/") and seen["reasoning_effort"] == "low"
    assert [m["role"] for m in seen["messages"]] == ["system", "user", "assistant", "user"]  # only the latest pair
    assert len(seen["messages"][2]["content"]) < 600  # shortened to fit
    # Code runs at about three characters per token.
    assert sum(len(m["content"]) for m in seen["messages"]) / 3 + seen["max_tokens"] < 8000
    assert {s["origin"] for s in events[0][1]["sources"]} == {"match", "graph"}


def test_failures_reindex_and_delete(client, remote):
    assert client.post("/api/repos", json={"url": "https://evil.com/a/b"}).status_code == 422
    failed = analyse(client, "acme/missing")
    assert failed["status"] == "failed" and "no public repository" in failed["error"]
    assert client.get("/api/repos/acme__missing/graph").status_code == 409

    first = analyse(client)
    assert analyse(client)["run"] == first["run"]  # cached
    remote["extra.py"] = "def extra(): pass\n"
    second = analyse(client, force=True)
    assert second["run"] != first["run"] and second["stats"]["files"] == first["stats"]["files"] + 1

    remote.clear()  # a failed re-index keeps the working one
    third = analyse(client, force=True)
    assert third["status"] == "ready" and third["error"] and third["run"] == second["run"]
    assert ask(client, "extra")[0][1]["sources"]

    assert client.delete("/api/repos/acme__shop").status_code == 204
    assert client.get("/api/repos/acme__shop").status_code == 404


def test_index_survives_restart(remote):
    with TestClient(app) as c:
        analyse(c)
    with TestClient(app) as c:
        assert c.get("/api/repos/acme__shop").json()["status"] == "ready"
        assert ask(c, "tax")[0][1]["sources"]


class FakePinecone:
    """Mimics the parts of the Pinecone client that PineconeStore uses."""

    def __init__(self):
        self.spaces, self.created = {}, None

    def has_index(self, name): return self.created is not None
    def create_index(self, **kw): self.created = kw
    def Index(self, name): return self

    def upsert(self, vectors, namespace):
        assert len(vectors) <= 100
        self.spaces.setdefault(namespace, {}).update({v["id"]: v["values"] for v in vectors})

    def describe_index_stats(self):
        return SimpleNamespace(namespaces={k: SimpleNamespace(vector_count=len(v)) for k, v in self.spaces.items()})

    def query(self, vector, top_k, namespace):
        hits = sorted(((float(np.dot(v, vector)), i) for i, v in self.spaces[namespace].items()), reverse=True)
        return SimpleNamespace(matches=[SimpleNamespace(id=i, score=s) for s, i in hits[:top_k]])

    def delete(self, delete_all, namespace): self.spaces.pop(namespace)


def test_pinecone_and_local_stores_agree(tmp_path):
    vectors = np.random.default_rng(0).normal(size=(230, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    fake = FakePinecone()
    pine, local = vectorstore.PineconeStore(fake, "x", "aws", "us-east-1"), vectorstore.LocalStore(tmp_path)
    for store in (pine, local):
        store.add("ns", vectors, [{}] * 230)
    assert fake.created["dimension"] == 8 and fake.created["metric"] == "cosine"
    assert [i for i, _ in pine.search("ns", vectors[5], 6)] == [i for i, _ in local.search("ns", vectors[5], 6)]
    pine.delete("ns")
    assert not fake.spaces
