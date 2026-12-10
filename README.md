# Function calling basics: Virat Kohli examples

Short notebooks for learners.

| Notebook | What it teaches |
|---|---|
| `pydantic_why_its_useful.ipynb` | What Pydantic is and why it's useful: checked data instead of plain dicts |
| `function_calling_basics.ipynb` | How an OpenAI model asks **our** Python functions for answers (function calling), first with a hand-written tool schema, then with Pydantic |
| `function_calling_langchain.ipynb` | The same two tools (average and profile lookup), but LangChain writes the schemas and runs the tool loop for us |
| `hospital_bot.ipynb` | Two hospital chatbots (admin and doctor) with LangChain + Pinecone: chunked notes and NIH Q&A in Pinecone (RAG), pandas aggregate tools, and the LLM routing between them |
| `pinecone_rag_basics.ipynb` | Uploads every innings description into a Pinecone index, searches it by meaning, builds a simple RAG, and compares whole descriptions with LangChain chunks |

Suggested order: Pydantic, then function calling (by hand, then with LangChain), then Pinecone, then the hospital bot (which combines everything).

## Data

This repo includes only `data/doctor_bot_dataset.zip`. Unzip it into `data/hospital/` before running the
hospital bot. The other CSV files below are not included.

| File | What's in it |
|---|---|
| `data/virat_kohli_international_innings.csv` | One row per international innings (666 rows, 2008 to Nov 2026), with a text `description` of each |
| `data/innings_notes_sources.csv` | Source links for the researched news in the `description` column |
| `data/kohli_profile.csv` | Basic personal facts, one per row (`field`, `detail`) |
| `data/hospital/` | Synthetic hospital dataset for `hospital_bot.ipynb` (unzipped from `doctor_bot_dataset.zip`; see its own `README.md`) |

## Setup

```bash
pip install -r requirements.txt
```

Put your API keys in a file called `.env` in this folder (copy `.env.example`; the notebooks read it automatically):

```
OPENAI_API_KEY=sk-...
PINECONE_API_KEY=...
```

Then open a notebook and click **Run All**.
