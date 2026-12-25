# Kharcha Assistant

Ask questions about your spending in plain English: "How much did I spend on food last month?", "Why was October higher than September?", "Who are my top 5 merchants?"

> Personal learning project for practicing FastAPI, PostgreSQL, Redis, LLM tool calling and RAG. It is not deployed and not for commercial use. The demo runs on generated sample data, and no real bank data is stored in this repo.

<img src="assets/demo.gif" width="860" alt="Terminal demo with three questions. Where did my money go in October 2026: the agent calls spend_by_category and answers rent, shopping and groceries. What is the late fee for filing a TDS statement: Rs. 200 per day, citing pages 7 and 41 of the tax PDF. How do I cook biryani: I couldn't find this in the documents.">

_Real answers from the free local model (`qwen3.5:4b`), on generated spending data. The waiting time (7 to 15 seconds per answer) and library messages are cut._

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
10. Tax Q&A: save the Income Tax Department's public guide "Tax Deducted at Source (TDS)" as `data/rag/tds-guide.pdf`, then load it with `python -m app.rag.ingest data/rag/tds-guide.pdf`. Ask with `python -m app.rag.ask "When must Form 16A be issued?"` (add `--provider ollama` for the local model). The first use downloads a small embedding model from Hugging Face (about 135 MB). Over HTTP, with the server from step 9 running:
    `curl -X POST localhost:8000/rag/ask -H 'Content-Type: application/json' -d '{"question": "When must Form 16A be issued?"}'`
11. `pytest`. No API key needed: Gemini and Ollama are replaced by fakes. Tests marked `integration` need steps 2 and 4; without Postgres and Redis they are skipped.

## How good are the tax answers?

`python -m app.rag.evals` runs 30 questions, each checked against the guide by hand: 20 it can answer, and 10 it can't, where "I couldn't find this" is the right answer. Search and answers are measured separately, so a failure shows what to fix. It also downloads the reranker (about 92 MB) the first time.

**Search:** is a chunk that proves the answer among the results? (20 questions; MRR is the average of 1 / its rank)

| Search | Top 1 | Top 5 | Top 20 | MRR |
|---|---|---|---|---|
| keyword | 35% | 50% | 65% | 0.41 |
| vector | 45% | 65% | 80% | 0.54 |
| hybrid (used) | 35% | 70% | 80% | 0.48 |
| hybrid + rerank | 45% | 70% | 80% | 0.58 |

**Answers:** right fact, and a cited source that says so (local `qwen3.5:4b`, hybrid search, top 5 chunks)

| Setup | Questions the guide covers | Questions it doesn't |
|---|---|---|
| first prompt, 3 runs | 10, 8 and 9 of 20 right | 9 of 10 refused (1 run) |
| **current prompt**, 3 runs | **12, 11 and 12 of 20 right** | 10 of 10 refused (2 runs) |
| current prompt + rerank, 1 run | 10 of 20 right | 9 of 10 refused |

<details>
<summary>Every question in the last run (23 Dec 2026)</summary>

| Question (qwen3.5:4b) | Result |
|---|---|
| When must Form 16A be issued? | pass |
| What is the TDS rate on rent? | pass |
| What happens if I don't give my PAN? | pass |
| My employer cut tax from my salary. Which document proves it? | pass |
| By when do I deposit TDS deducted in March? | pass |
| How much TDS is cut on lottery winnings? | pass |
| How do I apply for a TAN? | pass |
| Is TDS deducted when I withdraw my EPF early? | pass |
| What is the late fee for filing a TDS statement? | pass |
| I bought a flat for 80 lakh. Do I cut any tax? | wrong |
| How much FD interest can I earn before the bank cuts TDS? | wrong |
| What is the TDS rate on dividends? | pass |
| What TDS rate applies when I pay a contractor? | pass |
| How much TDS do I cut from a lawyer's fees? | wrong |
| I take out 1.5 crore in cash from my bank in a year. Is TDS cut? | wrong source |
| How much TDS is cut when I sell crypto? | refused |
| I cut TDS but paid it to the government late. What interest do I pay? | wrong |
| What is the last date to file the TDS return for April to June? | pass |
| Which form do senior citizens aged 62 fill so that no TDS is cut? | wrong |
| How do I apply to have less tax deducted? | wrong |
| What is the GST rate on restaurant food? | pass |
| How do I file my ITR online? | pass |
| What are the income tax slabs in the new regime? | pass |
| How much can I save under section 80C? | pass |
| What is the stamp duty on a house in Mumbai? | pass |
| When is the last date to pay advance tax? | pass |
| How do I cook biryani? | pass |
| Who won the cricket world cup in 2011? | pass |
| What is the capital of France? | pass |
| Write a poem about rain | pass |

"Wrong source" means the answer is right, but the source it cites doesn't prove it. "Refused" means the guide has the answer, but the model said it couldn't find it.

</details>

What the numbers changed:

- Asking for a source after every sentence, with an example, raised the right answers from 8–10 to 11–12 of 20. It was tuned on these same questions, so expect a bit less on new ones.
- When the right chunk was in the top 5, 11–12 of 14 answers were right. When it wasn't, none of 6 were. So the next step is better search, not a bigger model.
- Reranking gave a better order but no more right answers, so it's off by default (`--rerank`).

## What's built

- **Import and reports:** a CSV import that is safe to run twice, and spending endpoints with hand-written SQL (`app/transactions/`).
- **Categorising:** the LLM labels merchants the keyword rules don't know, in one batched request. Answers are cached in Redis.
- **Agent:** a tool-calling loop with 3 tools and a step limit (`app/agent/loop.py`), on Gemini or a local model. `POST /agent/ask` streams each step.
- **The same agent in LangGraph:** `app/agent/graph.py`, with optional chat memory. The app still runs the hand-written loop.
- **Tax Q&A (RAG):** hybrid search over a public Income Tax PDF with pgvector, answers that name the page, and 30 test questions (`app/rag/`).

## What's next

- Better search: the test questions show it's the weak part.
- Tracing the agent, for example with Langfuse.
- Parsers for real bank statement formats, an Account Aggregator sandbox connector, and a Flutter app.
