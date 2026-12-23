# Retrieval test set

`questions.json` holds 60 questions about six repositories, pinned to a commit. Each lists the functions or classes that answer it (`expect`) and the lines that hold the answer (`show`), written from the source. The script checks that they exist. "A|B" accepts either.

```powershell
cd backend
.venv\Scripts\python -m eval.run --name latest                 # Groq prompt size
.venv\Scripts\python -m eval.run --name latest --budget 45000  # OpenRouter prompt size
.venv\Scripts\python -m eval.run --name x --set rerank=true    # try a setting
```

The first run downloads the repositories and embeds them, which takes a few minutes. No LLM is called. Per-question results go to `data/eval/results`.

- **Recall**: share of the expected code that is among the sources sent to the model.
- **Key lines**: share of the answering lines visible in the text sent to the model.
- **All found**: questions where every expected piece is there.
- **MRR**: 1 divided by the position of the first expected source, averaged.

## Results, 23 December 2026: focused excerpts

Both columns use vector and keyword search. "Whole functions" sends code from the top until it runs out of room.

| | Whole functions | Focused excerpts (default) |
| --- | --- | --- |
| **Groq prompt size** | recall / key lines / all found | recall / key lines / all found |
| Tuning (Flask, itsdangerous, Requests, Click) | 82.5% / 76.2% / 75% | 93.8% / 91.2% / 90% |
| Held-out (marshmallow, HTTPie) | 70.8% / 72.5% / 60% | 77.5% / 82.5% / 70% |
| **OpenRouter prompt size** | | |
| Tuning | 93.8% / 93.8% / 90% | 93.8% / 91.2% / 90% |
| Held-out | 80.0% / 82.5% / 75% | 80.0% / 82.5% / 75% |

Prompts stayed the same length on Groq (median 13,400 characters, was 13,500) and got 8% shorter on OpenRouter. No Groq question lost key lines. One OpenRouter question did: search misses `ScriptInfo.load_app`, which used to be visible by luck inside its class listing.

`GROQ_CONTEXT_CHARS` now counts source headers and caller lists too, so 13,500 is about the same prompt as 12,000 was before.

Groq prompts now find nearly as much as large ones, so what is still missing is missed by search, not cut for space.

## Earlier: keyword search and the reranker

Measured with 40 questions, when Requests and Click were still held out and code was sent as whole functions.

| | Tuning (Flask, itsdangerous) | Held-out (Requests, Click) |
| --- | --- | --- |
| **Groq prompt size (12,000 characters)** | recall / all found / MRR | recall / all found / MRR |
| Vector only | 72.5% / 65% / 0.376 | 77.5% / 70% / 0.445 |
| Vector + keyword (default) | 87.5% / 85% / 0.458 | 77.5% / 65% / 0.654 |
| **OpenRouter prompt size (45,000 characters)** | | |
| Vector only | 90.0% / 85% / 0.389 | 87.5% / 85% / 0.450 |
| Vector + keyword (default) | 97.5% / 95% / 0.486 | 90.0% / 85% / 0.658 |

**The reranker is off by default.** `bge-reranker-base` did not beat keyword search on recall in any of 48 tuning combinations. On the held-out questions it scored 80% / 70% / 0.686, one question better, for about 2.7 seconds more per question on a CPU. It was measured before the last word-ending fix.

## Read these with care

- With 20 held-out questions, one question moves "all found" by 5 points. Small differences mean little.
- The held-out scores have now been seen. Tuning against them would make them meaningless; add new repositories instead.
- The expected answers are code, so the set does not reward finding documentation.
- All six are well-written Python projects. Expect lower scores on less tidy code.
