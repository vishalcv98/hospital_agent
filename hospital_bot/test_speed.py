"""Speed tests: each question must be answered in under 10 seconds.

Run (from this folder):   py -m pytest test_speed.py -v
Costs about 1/5 of a cent (4 questions). Loading the data at the start is not counted.
"""
import time
import uuid

import pytest

import bots

MAX_SECONDS = 10

QUESTIONS = [
    ("admin", "How many stays were there in 2024?"),
    ("admin", "Which medication was dispensed most in 2025?"),
    ("doctor", "What are the treatment options for asthma?"),
    ("doctor", "Summarise patient P00001."),
]


# In plain English: "Run this test once for every (bot, question) pair in QUESTIONS."
# e.g. pytest shows 4 tests: test_answer_is_fast[admin-How many stays were there in 2024?] ...
@pytest.mark.parametrize("bot_name, question", QUESTIONS)
def test_answer_is_fast(bot_name, question):
    start = time.perf_counter()
    reply = bots.ask(bot_name, question, thread_id=str(uuid.uuid4()))   # new thread: no memory between tests
    seconds = time.perf_counter() - start

    print(f"{seconds:.1f}s  {question}")                                 # shown with:  pytest -s
    assert reply["answer"], "the bot gave an empty answer"
    assert seconds < MAX_SECONDS, f"took {seconds:.1f}s (limit {MAX_SECONDS}s)"
