# RepoIntel

Paste a GitHub repository URL, then ask how the code works. RepoIntel answers with citations that open the exact lines, and draws how the pieces it used connect.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/answer-dark.png">
  <img src="docs/answer.png" alt="RepoIntel answering a question about pallets/itsdangerous: file tree on the left, a graph of the functions used in the middle, and the written answer on the right">
</picture>

Each answer draws the code it used. Ringed nodes matched the question; the rest were reached through the graph.

**Citations open the exact lines**, with what the function calls and what calls it:

![The code view with TimestampSigner.unsign highlighted beside its callers and calls](docs/code.png)

**Start from any public repository:**

![The home page with a box for a GitHub URL and a list of analyzed repositories](docs/home.png)

## Run it

You need Python 3.11+, Node 20+ and Git. On Windows:

```powershell
.\start.ps1
```

Then open http://127.0.0.1:8000. The first run installs dependencies and downloads the embedding model (about 90 MB).

If PowerShell blocks the script, use `powershell -ExecutionPolicy Bypass -File start.ps1`.

### Keys

Put these in `.env` (see `.env.example`) and restart:

| Key | Without it |
| --- | --- |
| `GROQ_API_KEY` or `OPENROUTER_API_KEY` | Questions return the matching code and graph, but no written answer |
| `PINECONE_API_KEY` | Vectors are searched locally in a NumPy file |

Groq has a free plan limited to 8,000 tokens a minute, so RepoIntel sends it less code per question; raise `GROQ_CONTEXT_CHARS` on a paid plan. OpenRouter is used if both keys are set, and `GROQ_MODEL` or `OPENROUTER_MODEL` picks the model. With keys set, the code excerpts used for each answer go to that service, and vectors plus file paths and symbol names go to Pinecone.

## How it works

**Analysis**

1. GitPython makes a shallow clone. The checkout is deleted once indexed.
2. Python's `ast` module extracts functions, classes, imports and calls. Calls are resolved through imports, re-exports, `self`, inheritance, type annotations and simple assignments. A call that can't be resolved is left out, not guessed.
3. NetworkX stores the graph: `contains`, `imports`, `calls`, `inherits` and `references` edges.
4. Sentence Transformers (`all-MiniLM-L6-v2`) embeds each function, class and file section.
5. Pinecone stores the vectors, with one namespace per analysis.

**Questions**

1. Vector search and BM25 keyword search find the closest code. Symbols named in the question, and code containing a phrase you put in quotes, are added directly.
2. Relevance spreads two hops through the graph, weighted by relationship. Nodes reached from several matches rank higher, and hubs that touch everything are damped.
3. Each source is cut to what matters: docstrings to their first paragraph, classes to an outline, long functions to the lines closest to the question.
4. Both sets become numbered sources, and the model must cite them. The answer streams in.

## Accuracy

60 questions on six pinned repositories, each labelled with the functions and the key lines that answer it. Settings were tuned on four of them. marshmallow and HTTPie are held out:

| Held-out questions (20), Groq prompt size | Whole functions | Focused excerpts |
| --- | --- | --- |
| Expected functions found | 70.8% | 77.5% |
| Key lines visible to the model | 72.5% | 82.5% |

This measures whether the right code reaches the model, not the wording of the answer. See [backend/eval](backend/eval/README.md) for the method, all results and how to rerun it.

## Limits

- The graph is Python only. Other languages and docs are searchable as text, but have no functions or calls in the graph.
- Static analysis misses dynamic behaviour such as `getattr`, monkeypatching and most untyped parameters.
- Public repositories only, up to 300 MB and 12,000 chunks by default.
- There are no user accounts. The server listens on your computer only; don't expose it as is.

## Development

```powershell
backend\.venv\Scripts\python -m pip install -r backend\requirements-dev.txt
backend\.venv\Scripts\python -m uvicorn app.main:app --app-dir backend --reload
npm --prefix frontend run dev
```

`start.ps1` serves the built frontend, so run `npm --prefix frontend run build` after changing it.

Run the last two in separate terminals and open http://localhost:5173. Tests run with `cd backend; .venv\Scripts\python -m pytest`, and need no keys or network.

| File in `backend/app` | Job |
| --- | --- |
| `ingest.py` | URL checks, cloning, file selection |
| `parser.py` | AST extraction and call resolution |
| `graph.py` | Knowledge graph and chunks |
| `embeddings.py`, `vectorstore.py` | Vectors: Pinecone or local |
| `keywords.py`, `reranker.py` | BM25 search; optional reranker (`RERANK=true`) |
| `excerpt.py` | Shortens sources to the relevant lines |
| `retrieval.py` | Combined search plus graph traversal |
| `llm.py` | Answers from Groq or OpenRouter |
| `library.py` | Analysis jobs and storage |
| `main.py` | HTTP API |
