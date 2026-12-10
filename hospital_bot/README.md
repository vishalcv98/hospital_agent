# Hospital bot web app

The admin and doctor bots from `hospital_bot.ipynb`, in a small Flask app you can chat with in the browser.

| File | What it does |
|---|---|
| `bots.py` | loads the data, searches Pinecone, defines the tools and the two bots |
| `app.py` | the Flask server: `/` shows the chat page, `/ask` asks a bot |
| `templates/index.html` | the chat page (plain HTML, CSS and JavaScript) |
| `evaluate_bots.py` | tests the admin bot on 10 questions with known answers; scores go to LangSmith |
| `studio.py` + `langgraph.json` | only for LangGraph Studio (see the end) |

## Run it

First do the setup steps in the main `README.md` (packages, `.env`, unzip the data). Then:

1. Run `../hospital_bot.ipynb` **once**: it fills the Pinecone index `hospital-bot` that this app searches.
2. Check `../.env` (the `.env` in the main folder) has `OPENAI_API_KEY` and `PINECONE_API_KEY`.
3. From this folder:

```bash
python app.py
```

4. Open http://127.0.0.1:5000

## New tools (suggested by the class)

| Bot | Tool | Answers questions like |
|---|---|---|
| Admin | `stays_by_month(year, department)` | *"Emergency stays each month in 2024? Any surge?"* |
| Admin | `top_medications(year, top)` | *"Which 10 drugs were dispensed most in 2025?"* |
| Admin | `medication_by_month(generic_name, year)` | *"How much oxycodone did we dispense each month?"* (stock planning) |
| Admin | `unusual_bills(department)` | *"Any bills worth reviewing?"*: bills at least 5× their department's average |
| Doctor | `controlled_substance_history(patient_id)` | *"Controlled-substance history for P00514?"*: facts only, the doctor judges |

## How the page works

- **Admin bot / Doctor bot** buttons switch bots. Each switch starts a new chat.
- Every chat has its own `thread_id`, so the bot **remembers** earlier questions (*"And in 2023?"*).
- Under each answer: the 🔧 tools the bot used and what that answer cost.
- Memory is kept in the server's memory: restarting `app.py` forgets all chats.
- **Your OpenAI API key (optional)**: a student can paste their own key, so the LLM calls are billed to them.
  Blank = the key in `.env`. Same agent, prompt, tools and memory; only the key changes
  (`use_student_key` in `bots.py` swaps it in before each LLM call). The key stays in that browser tab,
  is never saved on the server, and does not appear in LangSmith traces.
  Pinecone searches still use your keys (a tiny fraction of a cent).

## Optional: see every step in LangSmith

LangSmith (smith.langchain.com) records each question: the prompts sent to the model, every tool call with its
arguments and returned data, tokens, cost and time. **No code is needed**: add these lines to `../.env` and restart:

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=hospital-bot
```

Traces are named "admin bot" or "doctor bot" (the `run_name` in `bots.ask()`).
To switch it off, set `LANGSMITH_TRACING=false`. Note: traces include all data the tools return, so only use
it with synthetic or properly protected data.

## Optional: watch the agent step by step in LangGraph Studio

Studio shows each bot as a graph (model ⇄ tools) and runs the whole agent, with the real tools,
one step at a time. It does not use the Flask app.

```bash
pip install "langgraph-cli[inmem]"     # once
python -m langgraph_cli dev            # from this folder; opens Studio in the browser
```

- Pick **admin_bot** or **doctor_bot** at the top, type a question, and click each step to see its messages.
- `langgraph.json` tells Studio where the bots are (`studio.py`) and where the keys are (`../.env`).
- `studio.py` builds the same bots as `bots.py`, without our memory: Studio keeps its own.
- Needs a (free) LangSmith login in the browser. Press Ctrl+C in the terminal to stop it.

## Optional: test the admin bot (LangSmith evaluation)

```bash
python evaluate_bots.py                      # 10 questions, about half a cent
python evaluate_bots.py "admin prompt v2"    # after a change, run again with a new name
```

- **Dataset** `admin-bot-tests`: 10 questions with answers checked in pandas (uploaded on the first run).
- **Evaluators** (two small Python functions, no LLM): `correct_answer` (is the right number or name in the
  reply?) and `used_a_tool` (did the bot look it up instead of guessing?).
- The scores are saved in LangSmith: **Datasets & Experiments → admin-bot-tests**,
  where you can put two runs side by side and see which questions got better or worse.
