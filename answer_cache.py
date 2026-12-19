"""Saved answers for repeated questions, used in Part 6 of langgraph_react_agent.ipynb.

  SQLite (answers.db)      holds every question with its answer. Finds EXACT matches.
  FAISS  (answers_faiss/)  holds only the questions, as vectors.  Finds SIMILAR questions.

Run this file to create both, with about 30 starter questions (it also resets them):
    py answer_cache.py
"""
import sqlite3
import warnings
from contextlib import closing
from pathlib import Path

warnings.filterwarnings("ignore", message="`langchain-community` is being sunset")

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")                  # OPENAI_API_KEY, for the embeddings

DB = HERE / "answers.db"                    # SQLite: one file on disk
INDEX = str(HERE / "answers_faiss")         # FAISS: one folder on disk
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# The questions we start with, in two groups. To add your own: add a line here and run this file again.
# Hospital numbers: worked out from data/hospital/admissions.csv
HOSPITAL = {
    "How many stays were there in 2024?": "1,640 stays.",
    "How many stays were there in 2023?": "1,627 stays.",
    "Which department had the most stays in 2024?": "Emergency Medicine, with 505 stays.",
    "Which department had the fewest stays in 2024?": "General Surgery, with 12 stays.",
    "How many stays did Oncology have in 2024?": "131 stays.",
    "How many stays were for asthma in 2024?": "37 stays (not counting 14 more for childhood asthma).",
    "How many stays were for childhood asthma in 2024?": "14 stays.",
    "Which department had the longest average stay in 2024?": "Intensive Care, with 9.0 days on average.",
    "How much did the hospital bill in total in 2024?": "$19,980,306.",
    "How much did insurance pay in total in 2024?": "$15,863,872 of the $19,980,306 billed.",
    "How much did patients pay themselves in 2024?": "$4,116,435 of the $19,980,306 billed.",
    "Which department billed the most in 2024?": "Oncology, with $7,893,280 billed.",
    "Which department billed the least in 2024?": "General Surgery, with $118,079 billed.",
    "What was the hospital's overall readmission rate in 2024?": "2.9% of all stays were readmitted within 30 days.",
    "What was Oncology's readmission rate in 2024?": "28.2% of Oncology's stays were readmitted within 30 days.",
    "What was Cardiac Surgery's readmission rate in 2024?": "18.5% of Cardiac Surgery's stays were readmitted within 30 days.",
    "How many patients died in the hospital in 2024?": "10 patients.",
    "Which insurance covered the most stays in 2024?": "Medicare, with 450 stays.",
}

# General medical questions: short versions of the NIH pages the doctor bot searches
MEDICAL = {
    "What is asthma?": "A long-term lung disease that inflames and narrows the airways. It causes wheezing, chest tightness, "
                       "shortness of breath and coughing. "
                       "Source: http://www.nhlbi.nih.gov/health/health-topics/topics/asthma",
    "What are the symptoms of asthma?": "Coughing (often worse at night or early in the morning), wheezing, chest tightness and "
                                        "shortness of breath. "
                                        "Source: http://www.nhlbi.nih.gov/health/health-topics/topics/asthma",
    "What is childhood asthma?": "Asthma in children. Children have smaller airways than adults, which makes asthma especially "
                                 "serious for them. Source: https://www.nlm.nih.gov/medlineplus/asthmainchildren.html",
    "What is gout?": "A painful form of arthritis that makes joints swollen, red, hot and stiff. "
                     "Source: https://www.nlm.nih.gov/medlineplus/gout.html",
    "What causes gout?": "Too much uric acid in the blood. It can form needle-like crystals in the joints. "
                         "Source: http://nihseniorhealth.gov/gout/toc.html",
    "What is diabetes?": "A disease in which your blood glucose (blood sugar) is too high. Insulin is the hormone that helps "
                         "glucose get into your cells. Source: http://nihseniorhealth.gov/diabetes/toc.html",
    "What is high blood pressure?": "Blood pressure that rises and stays high over time. It makes the heart work too hard and can "
                                    "harm the arteries, heart, kidneys, brain and eyes. "
                                    "Source: http://nihseniorhealth.gov/highbloodpressure/toc.html",
    "What is heart failure?": "A condition in which the heart can't pump enough blood to meet the body's needs. It does not mean the "
                              "heart has stopped. Source: http://www.nhlbi.nih.gov/health/health-topics/topics/hf",
    "What is a stroke?": "It happens when blood flow to part of the brain is blocked, or a blood vessel in the brain bursts. Brain "
                         "cells start to die within minutes, so it needs emergency care. "
                         "Source: http://www.nhlbi.nih.gov/health/health-topics/topics/stroke",
    "What is pneumonia?": "An infection in one or both lungs, caused by bacteria, viruses or fungi. It can cause a cough with phlegm, "
                          "fever, chills and trouble breathing. "
                          "Source: http://www.nhlbi.nih.gov/health/health-topics/topics/pnu",
    "What is COPD?": "Chronic obstructive pulmonary disease: the airways of the lungs become damaged over time, which makes it harder "
                     "to breathe. There is no cure. Source: http://nihseniorhealth.gov/copd/toc.html",
    "What is anemia?": "A condition in which the blood has too few red blood cells or not enough hemoglobin, so the body doesn't get "
                       "enough oxygen. It can make you tired or weak. "
                       "Source: http://www.nhlbi.nih.gov/health/health-topics/topics/anemia",
    "What is osteoporosis?": "A disease that thins and weakens the bones until they break easily, most often in the hip, spine and "
                             "wrist. Source: http://nihseniorhealth.gov/osteoporosis/toc.html",
    "What is a migraine?": "Repeated attacks of throbbing or pulsing pain, often on one side of the head, with nausea or sensitivity to "
                           "light and sound. Source: https://www.nlm.nih.gov/medlineplus/migraine.html",
    "What is sepsis?": "A serious illness in which the body has an overwhelming immune response to a bacterial infection. "
                       "Source: https://www.nlm.nih.gov/medlineplus/sepsis.html",
}

STARTERS = {**HOSPITAL, **MEDICAL}


def clean(question):
    # In plain English: "Ignore capitals, extra spaces and the question mark."
    # e.g. "  What is ASTHMA? " -> "what is asthma"
    return " ".join(question.lower().split()).rstrip("?!. ")


def setup_cache():
    """Create both stores with the starter questions. Anything saved before is removed."""
    with closing(sqlite3.connect(DB)) as db:
        db.execute("DROP TABLE IF EXISTS answers")
        db.execute("CREATE TABLE answers (question TEXT PRIMARY KEY, answer TEXT)")
        db.executemany("INSERT INTO answers VALUES (?, ?)", [(clean(q), a) for q, a in STARTERS.items()])
        db.commit()
    FAISS.from_texts(list(STARTERS), embeddings).save_local(INDEX)
    print(f"{len(STARTERS)} starter questions saved in {DB.name} and {Path(INDEX).name}/")


def open_index():
    # allow_dangerous_deserialization: FAISS saves a pickle file, so only open an index you made yourself
    return FAISS.load_local(INDEX, embeddings, allow_dangerous_deserialization=True)


def find_exact(question):
    """SQLite: the saved answer to exactly this question, or None."""
    with closing(sqlite3.connect(DB)) as db:
        row = db.execute("SELECT answer FROM answers WHERE question = ?", (clean(question),)).fetchone()
    return row[0] if row else None


def find_similar(question, k=3):
    """FAISS: the k saved questions closest in meaning, closest first. Closest does NOT mean the same!"""
    return [doc.page_content for doc in open_index().similarity_search(question, k=k)]


def save_answer(question, answer):
    """Save a new question and its answer in both stores."""
    with closing(sqlite3.connect(DB)) as db:
        db.execute("INSERT OR REPLACE INTO answers VALUES (?, ?)", (clean(question), answer))
        db.commit()
    index = open_index()
    index.add_texts([question])
    index.save_local(INDEX)


if __name__ == "__main__":
    setup_cache()
