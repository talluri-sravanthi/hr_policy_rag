# HR Policy Assistant (RAG)

Answers employee questions from HR policy PDFs with retrieval-augmented generation, guardrails, MFA login and Phoenix tracing.

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt
copy .env.example .env                               # fill in LLM_API_KEY etc.
python -m app.ingest                                 # index the PDFs in data/policies
uvicorn app.api:app --reload
```
Phoenix UI: `python -m phoenix.server.main serve` then open http://localhost:6006

## Flow
`guard_input -> retrieve -> generate -> check_output` (LangGraph, `app/graph.py`)

## Tests
```bash
pytest -q
```
