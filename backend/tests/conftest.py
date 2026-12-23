import re
import zlib

import numpy as np
import pytest

from app import embeddings, vectorstore
from app.config import get_settings

FILES = {
    "README.md": "# Shop\nA tiny shop used for tests.\n",
    "shop/__init__.py": "from .orders import OrderService\n",
    "shop/base.py": '''
class Repository:
    """Stores rows."""

    def save(self, row):
        return self.validate(row)

    def validate(self, row):
        return row
''',
    "shop/orders.py": '''
import requests
from .base import Repository
from . import pricing as p


class OrderRepository(Repository):
    def validate(self, row):
        return super().validate(row)


class OrderService:
    def __init__(self, repo: OrderRepository):
        self.repo = repo
        self.mailer = Mailer()

    def checkout(self, cart):
        total = p.total_price(cart)
        self.repo.save(total)
        self.mailer.send("ok")
        requests.post("x")
        return total


class Mailer:
    def send(self, text): ...


def make_service() -> OrderService:
    return OrderService(OrderRepository())
''',
    "shop/pricing.py": '''
def tax(amount):
    return amount * 0.2


def total_price(cart):
    amount = sum(cart)
    return amount + tax(amount)
''',
    "main.py": '''
from shop import OrderService
from shop.orders import make_service
from shop.pricing import tax


def run(tax):
    service = make_service()
    service.checkout([1])
    return tax(1)


def handler(svc: "OrderService | None", callback):
    callback(1)


def register():
    handler(None, run)


if __name__ == "__main__":
    run(1)
''',
    "broken.py": "def nope(:\n",
    "tests/test_pricing.py": "from shop.pricing import tax\n\n\ndef test_tax():\n    assert tax(1)\n",
}


@pytest.fixture
def files():
    return dict(FILES)


def fake_encode(texts):
    """Bag of words, so texts that share words are similar."""
    out = np.zeros((len(texts), 256), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            out[i, zlib.crc32(word.encode()) % 256] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """No test touches the real data folder, .env keys, model or network."""
    s = get_settings()
    monkeypatch.setattr(s, "data_dir", tmp_path)
    monkeypatch.setattr(s, "openrouter_api_key", "")
    monkeypatch.setattr(s, "groq_api_key", "")
    monkeypatch.setattr(s, "pinecone_api_key", "")
    monkeypatch.setattr(embeddings, "_encode", fake_encode)
    vectorstore.get_store.cache_clear()
    yield
    vectorstore.get_store.cache_clear()
