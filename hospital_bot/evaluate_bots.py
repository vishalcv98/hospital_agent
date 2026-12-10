"""Test the admin bot on 10 questions with known answers, and record the scores in LangSmith.

Run (from this folder):
    python evaluate_bots.py                      # experiment name: "admin bot"
    python evaluate_bots.py "admin prompt v2"    # give each run a name, e.g. after changing ADMIN_PROMPT

Needs LANGSMITH_API_KEY in llms/.env. Costs about half a cent per run (10 questions).
Results: smith.langchain.com -> Datasets & Experiments -> admin-bot-tests (runs side by side).
"""
import re
import sys
import uuid

from langsmith import Client

import bots          # the same bots the Flask app uses

DATASET = "admin-bot-tests"

# ---------------------------------------------------------------- 1. Test questions + the right answers
# Every answer was checked with pandas on the CSVs in data/hospital.
# "must_contain": the answer must include this (numbers without commas: "1,640" in the answer counts as "1640")
TESTS = [
    ("How many stays were there in 2024?",                                  "1640"),
    ("How many stays were there in 2023?",                                  "1627"),
    ("Which department had the most stays in 2022?",                        "Emergency Medicine"),
    ("How many Emergency Medicine stays were there in January 2024?",       "56"),
    ("How many 30-day readmissions were there in 2024?",                    "48"),
    ("Which physician handled the most stays overall?",                     "Sheldon Hoeger"),
    ("Which medication was dispensed most in 2025?",                        "aspirin"),
    ("How many oxycodone dispenses were there in 2024 in total?",           "2468"),
    ("Which stay has the most unusual bill? Give its admission id.",        "ADM000026"),
    ("Are the room charges in the bills real?",                             "illustrative"),
]

client = Client()

# Upload the questions to LangSmith once. If the dataset already exists, it is used as it is.
# (Changed TESTS? Delete the dataset in LangSmith, or change DATASET, so it is uploaded again.)
if not client.has_dataset(dataset_name=DATASET):
    dataset = client.create_dataset(DATASET, description="Admin bot questions with answers checked in pandas")
    client.create_examples(
        dataset_id=dataset.id,
        examples=[{"inputs": {"question": q}, "outputs": {"must_contain": a}} for q, a in TESTS],
    )


# ---------------------------------------------------------------- 2. What we test: the admin bot
def run_admin_bot(inputs):
    """Ask one test question. A new thread_id each time, so questions don't see each other (no memory)."""
    reply = bots.ask("admin", inputs["question"], thread_id=str(uuid.uuid4()))
    return {"answer": reply["answer"], "tools": [t["name"] for t in reply["tools"]]}


# ---------------------------------------------------------------- 3. Evaluators: each gives one score per question
def correct_answer(outputs, reference_outputs):
    """Is the right answer in the bot's reply?"""
    # In plain English: "Drop the commas, then look for the expected answer as a whole word or number."
    # e.g. expected "1640", reply "In 2024 there were 1,640 stays." -> "...1640 stays." -> True
    #      expected "56",   reply "There were 156 stays."            -> False ("156" is not "56")
    answer = outputs["answer"].replace(",", "").replace(".", "")  # drop commas and periods, so "1,640" counts as "1640"
    expected = reference_outputs["must_contain"]
    return re.search(rf"\b{re.escape(expected)}\b", answer, re.IGNORECASE) is not None


def used_a_tool(outputs):
    """Did the bot look the answer up? (ADMIN_PROMPT says: use the tools for every number, never guess.)"""
    # e.g. tools ["count_stays"] -> True;  tools [] -> False (the model answered from its own head)
    return len(outputs["tools"]) > 0


# ---------------------------------------------------------------- 4. Run: every question -> bot -> scores
experiment_name = sys.argv[1] if len(sys.argv) > 1 else "admin bot"

# The scores are saved in LangSmith: Datasets & Experiments -> admin-bot-tests
client.evaluate(
    run_admin_bot,
    data=DATASET,
    evaluators=[correct_answer, used_a_tool],
    experiment_prefix=experiment_name,       # LangSmith adds a short id, e.g. "admin bot-3f9c1a2b"
    max_concurrency=4,                       # ask 4 questions at a time
)
