from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class LLM:
    """The chat service that writes answers. Both speak the OpenAI chat completions format."""

    name: str
    model: str
    key: str
    url: str
    max_tokens: int
    context_chars: int  # code sent per question
    history_chars: int  # earlier conversation sent per question
    extra: dict = field(default_factory=dict)

    @property
    def env(self) -> str:
        return self.name.upper()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore", env_ignore_empty=True)

    # LLM: OpenRouter, or Groq if only its key is set. Without either, the app still shows evidence.
    openrouter_api_key: str = ""
    openrouter_model: str = "anthropic/claude-haiku-5.5"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_max_tokens: int = 4000
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    # Sized so a whole request fits the free plan's 8,000 tokens per minute. Raise on a paid plan.
    groq_max_tokens: int = 2000
    groq_context_chars: int = 13_500

    # Vector store. Without a Pinecone key, vectors are kept in a local NumPy file.
    pinecone_api_key: str = ""
    pinecone_index: str = "repointel"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_query_prefix: str = ""  # some models, such as BGE, want an instruction here

    # Search quality. Measure changes with `python -m eval.run`.
    keyword_search: bool = True
    rerank: bool = False  # slower and, in our tests, no better; see eval/README.md
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_tokens: int = 256
    rerank_candidates: int = 10
    rerank_weight: float = 0.5  # 0 keeps the search order, 1 trusts the reranker alone

    data_dir: Path = ROOT / "data"
    max_repo_mb: int = 300
    max_file_kb: int = 400
    max_files: int = 4000
    max_chunks: int = 12000

    @property
    def llm(self) -> LLM | None:
        if self.openrouter_api_key:
            return LLM("OpenRouter", self.openrouter_model, self.openrouter_api_key, self.openrouter_base_url,
                       self.llm_max_tokens, context_chars=45_000, history_chars=60_000)
        if self.groq_api_key:
            # Reasoning counts towards the output limit, so keep it short.
            extra = {"reasoning_effort": "low"} if "gpt-oss" in self.groq_model else {}
            return LLM("Groq", self.groq_model, self.groq_api_key, self.groq_base_url, self.groq_max_tokens,
                       self.groq_context_chars, history_chars=2_500, extra=extra)
        return None


@lru_cache
def get_settings() -> Settings:
    return Settings()
