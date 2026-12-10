"""The two bots for LangGraph Studio (run:  python -m langgraph_cli dev  in this folder).

Same tools and prompts as bots.py. The only difference: no checkpointer here,
because Studio keeps the conversation memory itself.

langgraph.json (next to this file) tells Studio where to find these bots.
JSON files can't hold comments, so here is what each line means:

    "dependencies": ["."]
        Folders with our Python code. "." = this folder (hospital_bot), so `import bots` works.

    "graphs": {
        "admin_bot":  "./studio.py:admin_bot",
        "doctor_bot": "./studio.py:doctor_bot"
    }
        The bots Studio shows in its dropdown.
        Left side = the name you see in Studio. Right side = "file:variable" to load.
        e.g. "./studio.py:admin_bot" -> the variable admin_bot in this file.

    "env": "../.env"
        The file with the keys (OpenAI, Pinecone, LangSmith). "../" = one folder up, i.e. llms/.env
"""
from langchain.agents import create_agent

from bots import ADMIN_PROMPT, DOCTOR_PROMPT, admin_tools, doctor_tools

admin_bot = create_agent("openai:gpt-4o-mini", tools=admin_tools, system_prompt=ADMIN_PROMPT)
doctor_bot = create_agent("openai:gpt-4o-mini", tools=doctor_tools, system_prompt=DOCTOR_PROMPT)
