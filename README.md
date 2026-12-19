# LLM teaching notebooks

Short, runnable notebooks for learners, ending in a hospital chatbot app (LangChain agents + Pinecone RAG + Flask).

| Notebook | What it teaches |
|---|---|
| `11_working_with_llms_conversation.ipynb` | A chatbot with the OpenAI SDK: chat loop, memory, roles and parameters, streaming, error handling, token counting |
| `12_working_with_llms_other_modalities.ipynb` | Images, text-to-speech, speech-to-text and vision (Groq, with an OpenAI fallback) |
| `pydantic_why_its_useful.ipynb` | What Pydantic is and why it's useful: checked data instead of plain dicts |
| `function_calling_basics.ipynb` | How an OpenAI model asks **our** Python functions for answers (function calling), first with a hand-written tool schema, then with Pydantic |
| `function_calling_langchain.ipynb` | The same two tools (average and profile lookup), but LangChain writes the schemas and runs the tool loop for us |
| `pinecone_rag_basics.ipynb` | Uploads every innings description into a Pinecone index, searches it by meaning, builds a simple RAG, and compares whole descriptions with LangChain chunks |
| `faiss_rag_basics.ipynb` | The same search and RAG with **FAISS** + LangChain instead of Pinecone: no account or upload, one line each to build and search, filters and `fetch_k`, saving the index, chunking in 2 lines, and when to pick FAISS or Pinecone |
| `langgraph_react_agent.ipynb` | LangGraph's building blocks (`TypedDict` state, nodes, edges, conditional edges) on a tiny graph, then a two-agent hospital graph (admin + doctor) with shared memory, a bill workflow that mixes code steps with model decisions, a plan-and-execute agent, a Reflexion agent (write, check, rewrite), and saved answers (SQLite + FAISS) that are checked before asking the bots |
| `answer_cache.py` | Sets up the saved answers for Part 6 of `langgraph_react_agent.ipynb`: SQLite for exact matches, FAISS for similar questions, with about 30 starter questions |
| `hospital_bot.ipynb` | Two hospital chatbots (admin and doctor) with LangChain + Pinecone: RAG, pandas tools, evaluation, memory and reranking |
| `distillation_basics.ipynb` | Distillation: gpt-4o teaches a tiny local model to route hospital questions (admin or doctor), compared on accuracy, speed and cost |
| `distillation_generative_colab.ipynb` | Generative distillation (open in **Google Colab**, T4 GPU): gpt-4o writes 40 patient answers, and a small open model (Qwen2.5-0.5B) is trained on them until it answers the same way without instructions; student vs teacher on quality, speed and cost |
| `lora_finetuning_colab.ipynb` | LoRA fine-tuning (open in **Google Colab**, T4 GPU): teaches a small open model (Qwen2.5-0.5B) our hospital answer format by training under 1% of its weights, then saves and reloads the 18 MB adapter |
| `prompt_caching.ipynb` | Prompt caching with the hospital doctor directory as a long, fixed prompt: what gets cached, what it saves, what breaks the cache, and the trade-offs. **Self-contained:** learners can run it in Colab or Jupyter with just their own OpenAI key |
| `batch_api.ipynb` | The Batch API: 20 discharge summaries turned into handover notes in one batch at half price, compared with sending them one by one, and when (not) to use it |
| `hospital_bot/` | The same two bots as a Flask web app, plus LangSmith evaluation, speed tests and LangGraph Studio (see `hospital_bot/README.md`) |

Suggested order: 11, 12, Pydantic, function calling (by hand, then with LangChain), Pinecone, then the hospital bot
(which combines everything).

---

## Get it running

You need **Python 3.10 or newer** and these accounts:

| Key | Needed for | Get it at |
|---|---|---|
| `OPENAI_API_KEY` | every notebook | platform.openai.com (add a little credit) |
| `PINECONE_API_KEY` | Pinecone and hospital bot | app.pinecone.io (free plan is enough) |
| `GROQ_API_KEY` | optional: notebook 12, segment 5 | console.groq.com (free) |
| `LANGSMITH_API_KEY` | optional: tracing and evaluation | smith.langchain.com (free) |

> **Windows:** if `python` opens the Microsoft Store or says "Python was not found", use `py` instead of `python`
> in every command below.

### 1. Download the code

```bash
git clone https://github.com/vishalcv98/hospital_agent.git
cd hospital_agent
```

### 2. Create a virtual environment and install the packages

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Mac / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> If PowerShell refuses to run `Activate.ps1`, run this once, then try again:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### 3. Add your API keys

Copy the example file, then open `.env` and paste in your keys:

Windows:
```powershell
copy .env.example .env
```

Mac / Linux:
```bash
cp .env.example .env
```

`.env` is listed in `.gitignore`, so your keys are never committed.

### 4. Unzip the hospital data

The repo includes only `data/doctor_bot_dataset.zip`. Unzip it into `data/hospital/`:

Windows:
```powershell
Expand-Archive data\doctor_bot_dataset.zip -DestinationPath data\hospital
```

Mac / Linux:
```bash
unzip data/doctor_bot_dataset.zip -d data/hospital
```

### 5. Run the notebooks

Open the folder in **VS Code**, open a notebook, pick the `.venv` Python as the kernel, and click **Run All**.
Or in the browser:

```bash
jupyter notebook
```

**Run `hospital_bot.ipynb` once before using the hospital app:** it creates the Pinecone index `hospital-bot`
and uploads about 30,000 text chunks (several minutes; the embeddings cost well under $1).

---

## Run the hospital bot app

From the `hospital_bot` folder (virtual environment active, `hospital_bot.ipynb` already run once):

```bash
cd hospital_bot
python app.py
```

Open **http://127.0.0.1:5000**. Press **Ctrl+C** to stop.

### Optional: share it with a class (free, temporary)

Keep `app.py` running, then in a **second terminal** start a Cloudflare tunnel:

```bash
winget install --id Cloudflare.cloudflared        # Windows, once (Mac: brew install cloudflared)
cloudflared tunnel --url http://localhost:5000
```

It prints a public link like `https://random-words.trycloudflare.com`. Share that link. It works only while
your computer is on and both terminals are running, and it changes every time you start the tunnel.
Anyone with the link uses **your** OpenAI key, so set a monthly spending limit in your OpenAI account first
(students can also paste their own key on the page).

### Optional: tests and tools

All from the `hospital_bot` folder:

| What | Command | Needs |
|---|---|---|
| Speed test: each answer under 10 seconds | `python -m pytest test_speed.py -v -s` | – |
| Accuracy test: 10 admin questions, scores in LangSmith | `python evaluate_bots.py` | LangSmith keys in `.env` |
| Watch the agent step by step in LangGraph Studio | `pip install "langgraph-cli[inmem]"` once, then `python -m langgraph_cli dev` | LangSmith login in the browser |

To record every question in LangSmith, set these in `.env` (see `.env.example`) and restart the app:

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=hospital-bot
```

---

## Data

| File | In this repo? | What's in it |
|---|---|---|
| `data/doctor_bot_dataset.zip` | ✅ yes | Synthetic hospital dataset for `hospital_bot.ipynb` and the app (unzip into `data/hospital/`, see its `README.md`) |
| `data/virat_kohli_international_innings.csv` | ❌ no | One row per international innings (666 rows, 2008 to Nov 2026), with a text `description` of each |
| `data/innings_notes_sources.csv` | ❌ no | Source links for the researched news in the `description` column |
| `data/kohli_profile.csv` | ❌ no | Basic personal facts, one per row (`field`, `detail`) |

The Kohli files are used by the function-calling and Pinecone notebooks; add them to `data/` yourself to run those.
