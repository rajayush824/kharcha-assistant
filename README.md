# Kharcha Assistant

Ask questions about your spending in plain English: "How much did I spend on food last month?", "Why was October higher than September?", "Who are my top 5 merchants?"

> Personal learning project for practicing FastAPI, PostgreSQL, Redis, LLM tool calling and RAG. It is not deployed and not for commercial use. The demo runs on generated sample data, and no real bank data is stored in this repo.

## How it works

1. **Import:** a bank-statement CSV is loaded into Postgres. The demo uses data from `app/transactions/generator.py`.
2. **Categorise:** keyword rules handle known merchants. The LLM handles unknown ones, and its answers are cached in Redis.
3. **Ask:** a chat agent with tools for spending by category, month comparison and top merchants. It runs on Gemini or on a free local model through Ollama, from the terminal or over HTTP, where `POST /agent/ask` streams each step as it happens.
4. **Tax Q&A:** answers from a public Income Tax document using RAG, with the source quoted.

## Run it

1. `cp .env.example .env`, then fill in the values.
2. `docker compose up -d` starts Postgres (with pgvector) and Redis.
3. `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
4. `alembic upgrade head` creates the tables.
5. `python -m app.transactions.generator` creates `data/sample_transactions.csv`.
6. `python -m app.transactions.ingest data/sample_transactions.csv` loads it into Postgres. Running it again adds nothing.
7. `python -m app.transactions.categorise_unknown` asks Gemini to categorise the merchants the keyword rules didn't know, caching each answer in Redis. Needs `GEMINI_API_KEY` in `.env` (free key from Google AI Studio; use it with the demo data only).
8. `python -m app.agent.chat "Where did my money go in October?"` asks the agent. Keep the question in quotes. It uses Gemini by default; to use a free local model instead, [install Ollama](https://ollama.com/download), run `ollama pull qwen3.5:4b` and `ollama serve`, then add `--provider ollama` (or set `LLM_PROVIDER=ollama` in `.env`).
9. `uvicorn app.main:app --reload`, then open http://localhost:8000/docs and call `/health/ready`. To watch the agent's steps arrive one by one (`-N` stops curl from holding them back):
   `curl -N -X POST localhost:8000/agent/ask -H 'Content-Type: application/json' -d '{"question": "Where did my money go in October?"}'`
   The model comes from `LLM_PROVIDER` in `.env` (or put `LLM_PROVIDER=ollama` in front of the uvicorn command).
10. `pytest`. No API key needed: Gemini and Ollama are replaced by fakes. Tests marked `integration` need steps 2 and 4; without Postgres and Redis they are skipped.

## Weekend 1: data, Postgres, FastAPI

- [ ] Generate the sample data and read through the CSV
- [x] `alembic init -t async alembic`, then point `alembic/env.py` at `Base.metadata`
- [x] Design the tables in `app/transactions/models.py`
- [x] Write the import with keyword categories in `app/transactions/ingest.py`, making it safe to run twice
- [x] Write the spending endpoints in `app/transactions/router.py`, with the SQL by hand

## Weekend 2: LLM and Redis

- [x] Use the LLM to categorise unknown merchants, and cache each answer in Redis
- [x] Write the chat agent loop with 3 tools: spending by category, compare months, top merchants
- [x] Run the same agent on a free local model through Ollama, without changing the loop
- [x] Ask it from the terminal: `python -m app.agent.chat`
- [x] Stream the answer from a `POST /agent/ask` endpoint
- [ ] Rebuild the agent in LangGraph, traced with Langfuse

## Weekend 3: RAG

- [ ] Answer tax questions from one public Income Tax PDF, quoting the source
- [ ] Write 10 test questions with expected answers
- [ ] Add a demo GIF to this README

## What I'd add next

Parsers for real bank statement formats, an Account Aggregator sandbox connector, and a Flutter app.
