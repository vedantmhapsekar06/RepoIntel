import pytest

from app import embeddings, graph as graphs, reranker, retrieval
from app.config import get_settings
from app.keywords import KeywordIndex, tokenize
from app.library import Index
from app.vectorstore import LocalStore


@pytest.fixture
def find(files, tmp_path):
    files["shop/errors.py"] = (
        "class CartError(Exception): pass\n\n\n"
        "def fail(cart):\n    raise CartError(\n        \"The cart is empty,\"\n        \" add an item first.\"\n    )\n"
    )
    graph, chunks, _ = graphs.build(files)
    store = LocalStore(tmp_path / "v")
    store.add("t", embeddings.embed_documents([c.text for c in chunks]), [])
    index = Index(graph, [c.to_dict() for c in chunks], files)
    return lambda q: [(graph.nodes[s.node_id]["qualname"], s.reason) for s in retrieval.search(index, store, "t", q)]


def test_tokenize_splits_identifiers():
    assert tokenize("prepareBody") == ["preparebody", "prepar", "body"]  # endings are folded
    assert tokenize("_find_handler") == ["find_handler", "find", "handler"]
    for forms in ("handle handles handled handling", "redirect redirects redirected redirecting", "address addresses"):
        assert len(set(tokenize(forms))) == 1, forms


def test_rare_words_outweigh_common_ones():
    index = KeywordIndex(["cart cart cart total", "cart total", "cart discount total", "cart total total"])
    assert index.search("cart discount", 4)[0][0] == 2
    assert index.search("nothing matches", 4) == []
    assert KeywordIndex([]).search("cart", 4) == []


def test_quoted_message_is_found_across_split_strings(find):
    assert find('Where does "cart is empty, add an item" come from?')[0] == ("fail", "contains the text you quoted")


def test_overview_questions_start_from_the_readme(find):
    assert find("What does this project do?")[0] == ("README.md", "introduces the project")
    assert ("README.md", "introduces the project") not in find("How is tax worked out?")


def test_reranker_can_change_the_order(find, monkeypatch):
    before = [n for n, _ in find("how is the amount validated and sent")]
    monkeypatch.setattr(get_settings(), "rerank", True)
    monkeypatch.setattr(get_settings(), "rerank_weight", 1.0)
    monkeypatch.setattr(get_settings(), "rerank_candidates", 50)
    monkeypatch.setattr(reranker, "score", lambda q, texts: [float("Mailer.send" in t) for t in texts])
    after = [n for n, _ in find("how is the amount validated and sent")]
    assert after[0] == "Mailer.send" != before[0]
