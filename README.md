# GOV.UK guidance assistant (RAG demo)

A small retrieval-augmented generation (RAG) assistant. It answers questions using
only public GOV.UK guidance, shows its sources, and says "I do not know" when the
documents do not cover the question. Built end to end as a portfolio project.
Demo only, not legal advice. Source: GOV.UK, used under the Open Government Licence v3.0.

## How it works
1. `src/ingest.py` downloads the pages in `data/urls.txt`, cleans them and splits them into chunks.
2. `src/retrieve.py` finds the chunks closest to the question (TF-IDF search).
3. `src/answer.py` asks a language model to answer **only** from those chunks and cite them.
   Without a model configured it shows the best passage, so the app always runs.
4. `app.py` is a Streamlit page. `src/evaluate.py` measures quality.

## Responsible AI choices
- Answers cite sources; weak matches are refused instead of guessed.
- Passages are treated as untrusted text (a prompt-injection defence), and input length is capped.
- API keys live in `.env`, which is git-ignored.

## Run it
```
pip install -r requirements-dev.txt
python -m src.ingest
streamlit run app.py
python -m src.evaluate
pytest
```
Optional language model: copy `.env.example` to `.env` and set `LLM_BACKEND` to `ollama` (free, local) or `openai`.

## Evaluation
30 hand-checked questions (25 the guidance answers, 5 off-topic) in `data/eval_questions.csv`, run with `python -m src.evaluate` and no language model.

| Version | Right page retrieved | Answer has the expected fact | Off-topic refused |
|---|---|---|---|
| Baseline (best passage) | 96% | 72% | 80% |
| Best 3 sentences | 96% | 68% (worse, not kept) | 80% |
| Best 3 passages (current) | 96% | 84% | 80% |

What I learned: retrieval is strong, but the answer step loses facts. Showing more context helped, while a shorter, sentence-level answer made it worse. One off-topic question still slips through because its match score sits just above the refusal cutoff. Raising the cutoff would also block some correct answers, so it is a precision-recall trade-off. I tuned on the same 30 questions, so a fresh test set would give a fairer estimate.

## Agent mode and Docker
`src/agent.py` adds a small tool-using agent built with LangChain. It has two tools: `search_guidance` (the retriever) and `check_salary` (compares a salary with the GOV.UK general and new-entrant minimums, using `data/thresholds.json`). With `LLM_BACKEND=openai` or `ollama`, the model decides which tool to call. With no model, a rule-based router calls the same tools, so tests and the demo run without a key. The agent loop is tested with a fake chat model (`tests/test_agent.py`).

```
docker build -t govuk-rag-assistant .
docker run -p 8501:8501 govuk-rag-assistant
```
CI builds the Docker image on every push.

**API:** `src/api.py` serves the assistant as a FastAPI service with `POST /ask`, `POST /agent` and `GET /health`.
```
uvicorn src.api:app --port 8000
```
Then open http://localhost:8000/docs to try it.

## Limitations and next steps
TF-IDF search misses paraphrases; next steps are embeddings with hybrid search, a language model for concise answers, a separate unseen test set, and a simple agent tool.
