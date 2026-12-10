"""The two hospital bots (admin and doctor): data, Pinecone search, tools and agents.

Same design as hospital_bot.ipynb, plus new tools suggested by the class:
  admin:  stays_by_month (surge detection), top_medications + medication_by_month (drug stock planning),
          unusual_bills (bills to review)
  doctor: controlled_substance_history (facts for the doctor to judge)

Run hospital_bot.ipynb once first: it uploads the text into the Pinecone index this file searches.
"""
import warnings
warnings.filterwarnings("ignore", message="Core Pydantic V1")   # hide a harmless LangChain warning on Python 3.14

from pathlib import Path
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.checkpoint.memory import InMemorySaver
from pinecone import Pinecone

HERE = Path(__file__).resolve().parent            # .../llms/hospital_bot
DATA = HERE.parent / "data" / "hospital"          # .../llms/data/hospital

# Reads llms/.env: OPENAI_API_KEY, PINECONE_API_KEY, and (optional) the LangSmith settings.
# LangSmith needs no code: if .env has LANGSMITH_TRACING=true, LANGSMITH_API_KEY and LANGSMITH_PROJECT,
# LangChain records every bot.invoke() (model calls, tool calls, tokens, time) on smith.langchain.com.
load_dotenv(HERE.parent / ".env")

# ---------------------------------------------------------------- Data
admissions  = pd.read_csv(DATA / "admissions.csv")             # one row per hospital stay
patients    = pd.read_csv(DATA / "patients.csv")               # one row per patient
diagnoses   = pd.read_csv(DATA / "admission_diagnoses.csv")
procedures  = pd.read_csv(DATA / "admission_procedures.csv")
medications = pd.read_csv(DATA / "medications.csv", low_memory=False)
conditions  = pd.read_csv(DATA / "patient_conditions.csv")
allergies   = pd.read_csv(DATA / "allergies.csv")

# Extra columns for grouping. e.g. "2024-03-15 10:20" -> year 2024, month "2024-03"
admissions["year"] = admissions["admit_datetime"].str[:4].astype(int)
admissions["month"] = admissions["admit_datetime"].str[:7]
medications["year"] = medications["start_date"].str[:4].astype(int)
medications["month"] = medications["start_date"].str[:7]

# ---------------------------------------------------------------- Pinecone search (RAG)
pc = Pinecone()
INDEX_NAME = "hospital-bot"
if not pc.has_index(INDEX_NAME):
    raise SystemExit("Pinecone index 'hospital-bot' not found. Run hospital_bot.ipynb once to create and fill it.")
index = pc.Index(INDEX_NAME)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


def search(namespace, question, filter=None):
    results = index.query(
        namespace=namespace,
        vector=embeddings.embed_query(question),
        top_k=4,
        filter=filter,
        include_metadata=True,
    )
    return [match.metadata for match in results.matches]


# ================================================================ Admin tools
GroupBy = Literal["department", "year", "insurance", "admission_type", "discharge_status", "reason_for_admission"]


@tool
def count_stays(group_by: GroupBy, year: int | None = None) -> list:
    """Number of hospital stays per group (e.g. per department), most first. Optionally only one year (2021-2025)."""
    df = admissions
    if year:
        df = df[df["year"] == year]
    counts = df.groupby(group_by).size().sort_values(ascending=False).head(20)
    return counts.reset_index(name="stays").to_dict("records")


@tool
def length_of_stay(group_by: GroupBy, year: int | None = None) -> list:
    """Average length of stay (hours and days) and total bed-days per group. Optionally only one year.
    ED visits usually last a few hours, so use hours for them."""
    df = admissions
    if year:
        df = df[df["year"] == year]
    table = df.groupby(group_by).agg(
        stays=("admission_id", "count"),
        avg_hours=("length_of_stay_hours", "mean"),
        avg_days=("length_of_stay_days", "mean"),
        bed_days=("length_of_stay_days", "sum"),
    )
    return table.round(1).reset_index().to_dict("records")


@tool
def billing(group_by: GroupBy, year: int | None = None) -> list:
    """Money per group: total billed, paid by insurance, paid by patients, plus a TOTAL row. Optionally only one year.
    Room charges inside the bill are illustrative ($1,800/day ward, $4,500/day ICU)."""
    df = admissions
    if year:
        df = df[df["year"] == year]
    table = df.groupby(group_by).agg(
        stays=("admission_id", "count"),
        total_billed=("bill_amount", "sum"),
        insurance_paid=("insurance_paid", "sum"),
        patient_paid=("patient_paid", "sum"),
    )
    table.loc["TOTAL"] = table.sum()          # so the model never adds numbers up itself
    return table.round(0).reset_index().to_dict("records")


@tool
def readmissions_and_deaths(group_by: GroupBy, year: int | None = None) -> list:
    """30-day readmissions and deaths in hospital per group, as counts and readmission %. Optionally only one year."""
    df = admissions
    if year:
        df = df[df["year"] == year]
    df = df.assign(readmitted=df["readmitted_within_30_days"] == "Yes",
                   died=df["discharge_status"] == "Died in hospital")
    table = df.groupby(group_by).agg(
        stays=("admission_id", "count"),
        readmitted=("readmitted", "sum"),
        deaths=("died", "sum"),
    )
    table["readmit_pct"] = (table["readmitted"] / table["stays"] * 100).round(1)
    return table.reset_index().to_dict("records")


@tool
def physician_workload(department: str | None = None) -> list:
    """Number of stays each physician handled, busiest first. Optionally only one department, e.g. 'Orthopedics'."""
    df = admissions
    if department:
        df = df[df["department"] == department]
    counts = df.groupby(["attending_physician", "department"]).size().sort_values(ascending=False)
    return counts.reset_index(name="stays").to_dict("records")


@tool
def get_admission(admission_id: str) -> dict:
    """Everything about one hospital stay: its full row. e.g. 'ADM000001'."""
    row = admissions[admissions["admission_id"] == admission_id]
    if row.empty:
        return {"error": f"No stay with id {admission_id}"}
    return row.iloc[0].to_dict()


@tool
def get_patient(patient_id: str) -> dict:
    """One patient's full row (name, birth date, city, insurance...) and the full rows of all their stays. e.g. 'P00001'."""
    patient = patients[patients["patient_id"] == patient_id]
    if patient.empty:
        return {"error": f"No patient with id {patient_id}"}
    stays = admissions[admissions["patient_id"] == patient_id]
    return {"patient": patient.iloc[0].to_dict(), "stays": stays.to_dict("records")}


@tool
def search_data_dictionary(question: str) -> list:
    """Search the data dictionary: what a column means, where it came from, and whether it's real,
    derived or illustrative. Use it for questions about the data itself."""
    return search("data-dictionary", question)


# ---------------------------------------------------------------- NEW admin tools (class suggestions)
@tool
def stays_by_month(year: int, department: str | None = None) -> list:
    """Number of stays in each month of one year (2021-2025), to spot trends and surges.
    Optionally only one department, e.g. 'Emergency Medicine'. Includes the change from the month before."""
    df = admissions[admissions["year"] == year]
    if department:
        df = df[df["department"] == department]

    table = df.groupby("month").size().reset_index(name="stays")
    # In plain English: "How many more (or fewer) stays than the month before?"
    # e.g. Emergency Medicine 2024: January 56 stays, February 39 -> change = -17
    table["change_from_previous_month"] = table["stays"].diff().fillna(0).astype(int)
    return table.to_dict("records")


@tool
def top_medications(year: int, top: int = 10) -> list:
    """The medications dispensed most in one year (2019-2026): number of dispenses and total cost, most first.
    Use it to plan which drugs to keep in stock."""
    df = medications[medications["year"] == year]
    table = df.groupby("generic_name").agg(dispenses=("dispenses", "sum"), total_cost=("total_cost", "sum"))
    table = table.sort_values("dispenses", ascending=False).head(top)
    return table.round(0).reset_index().to_dict("records")


@tool
def medication_by_month(generic_name: str, year: int) -> dict:
    """How much of one drug was dispensed in each month of one year (2019-2026), with cost and a TOTAL.
    Use it to plan stock for a time frame. Matches by name, e.g. 'oxycodone' also finds 'acetaminophen / oxycodone'."""
    df = medications[(medications["year"] == year) &
                     medications["generic_name"].str.contains(generic_name, case=False, regex=False)]
    if df.empty:
        return {"error": f"No '{generic_name}' dispensed in {year}"}

    table = df.groupby("month").agg(dispenses=("dispenses", "sum"), total_cost=("total_cost", "sum"))
    table.loc["TOTAL"] = table.sum()          # so the model never adds numbers up itself
    return {
        "matched_drugs": sorted(df["generic_name"].unique().tolist()),
        "by_month": table.round(0).reset_index().to_dict("records"),
    }


@tool
def unusual_bills(department: str | None = None) -> list:
    """Stays billed at least 5 times their department's average bill: candidates for a billing review
    (not proof of fraud). Highest first, at most 15. Optionally only one department."""
    df = admissions
    if department:
        df = df[df["department"] == department]

    # In plain English: "Compare every bill with the average bill of its own department."
    # e.g. Oncology's average bill is about $64,400, so a $442,502 Oncology bill is 6.9 times the average
    department_average = df.groupby("department")["bill_amount"].transform("mean")
    df = df.assign(times_department_average=(df["bill_amount"] / department_average).round(1))

    flagged = df[df["times_department_average"] >= 5].sort_values("times_department_average", ascending=False)
    columns = ["admission_id", "patient_id", "department", "reason_for_admission", "length_of_stay_days",
               "icu_days", "bill_amount", "times_department_average"]
    return flagged[columns].head(15).to_dict("records")


admin_tools = [count_stays, length_of_stay, billing, readmissions_and_deaths, physician_workload,
               get_admission, get_patient, search_data_dictionary,
               stays_by_month, top_medications, medication_by_month, unusual_bills]


# ================================================================ Doctor tools
@tool
def condition_outcomes(reason: str) -> dict:
    """How patients admitted for a condition did at this hospital: stays, average age, average length of stay,
    readmissions, deaths and how they left. Use the medical term, e.g. 'myocardial infarction' (not 'heart attack')."""
    stays = admissions[admissions["reason_for_admission"].str.contains(reason, case=False, regex=False)]
    if stays.empty:
        return {"error": f"No stays with a reason containing '{reason}'"}
    return {
        "matched_reasons": stays["reason_for_admission"].value_counts().to_dict(),
        "stays": len(stays),
        "average_age": round(stays["age_at_admission"].mean(), 1),
        "average_hours_in_hospital": round(stays["length_of_stay_hours"].mean(), 1),
        "icu_stays": int((stays["icu_stay"] == "Yes").sum()),
        "readmitted_within_30_days": int((stays["readmitted_within_30_days"] == "Yes").sum()),
        "how_they_left": stays["discharge_status"].value_counts().to_dict(),
    }


@tool
def condition_treatments(reason: str) -> dict:
    """The 10 medications and 10 procedures most often given during stays for a condition,
    as the number of stays they were used in. Use the medical term, e.g. 'myocardial infarction'."""
    stays = admissions[admissions["reason_for_admission"].str.contains(reason, case=False, regex=False)]
    stay_ids = stays["admission_id"]
    meds = medications[medications["admission_id"].isin(stay_ids)]
    procs = procedures[procedures["admission_id"].isin(stay_ids)]
    top_meds = meds.groupby("generic_name")["admission_id"].nunique().nlargest(10)
    top_procs = procs.groupby("procedure")["admission_id"].nunique().nlargest(10)
    return {"stays": len(stays), "top_medications": top_meds.to_dict(), "top_procedures": top_procs.to_dict()}


@tool
def get_patient_record(patient_id: str) -> dict:
    """A patient's clinical record: their full row, active problems, allergies, active medications
    and the full rows of all their stays. e.g. 'P00001'."""
    patient = patients[patients["patient_id"] == patient_id]
    if patient.empty:
        return {"error": f"No patient with id {patient_id}"}
    their_conditions = conditions[(conditions["patient_id"] == patient_id) & (conditions["status"] == "Active")]
    their_allergies = allergies[allergies["patient_id"] == patient_id]
    their_meds = medications[(medications["patient_id"] == patient_id) & (medications["status"] == "Active")]
    their_stays = admissions[admissions["patient_id"] == patient_id]
    return {
        "patient": patient.iloc[0].to_dict(),
        "active_conditions": their_conditions["condition"].tolist(),
        "allergies": their_allergies["allergen"].tolist(),
        "active_medications": their_meds["medication"].tolist(),
        "stays": their_stays.to_dict("records"),
    }


@tool
def get_admission_details(admission_id: str) -> dict:
    """One stay in full: its row, diagnoses, procedures and the medications given during it. e.g. 'ADM000001'."""
    stay = admissions[admissions["admission_id"] == admission_id]
    if stay.empty:
        return {"error": f"No stay with id {admission_id}"}
    return {
        "admission": stay.iloc[0].to_dict(),
        "diagnoses": diagnoses[diagnoses["admission_id"] == admission_id]["diagnosis"].tolist(),
        "procedures": procedures[procedures["admission_id"] == admission_id]["procedure"].tolist(),
        "medications_given": medications[medications["admission_id"] == admission_id]["medication"].unique().tolist(),
    }


@tool
def search_medical_knowledge(question: str) -> list:
    """Search NIH medical information: what a condition is, symptoms, causes, treatment, outlook.
    Each result has a source_url to cite."""
    return search("medical-kb", question)


@tool
def search_clinical_notes(question: str, patient_id: str | None = None, admission_id: str | None = None) -> list:
    """Search doctors' notes (ED notes, discharge and death summaries) by meaning.
    Optionally only one patient's notes, or one stay's notes."""
    filter = {}
    if patient_id:
        filter["patient_id"] = patient_id
    if admission_id:
        filter["admission_id"] = admission_id
    return search("clinical-notes", question, filter=filter or None)


# ---------------------------------------------------------------- NEW doctor tools (class suggestions)
# Opioids, benzodiazepines and stimulants that appear in medications.csv
CONTROLLED = ["oxycodone", "hydrocodone", "fentanyl", "codeine", "tramadol", "morphine", "meperidine",
              "methadone", "buprenorphine", "diazepam", "clonazepam", "lorazepam", "alprazolam", "methylphenidate"]


@tool
def controlled_substance_history(patient_id: str) -> dict:
    """Facts for a doctor to review: a patient's prescriptions of controlled substances (opioids, benzodiazepines,
    stimulants) and their number of emergency visits. It does NOT judge the patient; the doctor does."""
    if patients[patients["patient_id"] == patient_id].empty:
        return {"error": f"No patient with id {patient_id}"}

    # In plain English: "This patient's prescriptions whose drug name contains any of the CONTROLLED words."
    # e.g. "acetaminophen / hydrocodone bitartrate" contains "hydrocodone" -> included
    theirs = medications[medications["patient_id"] == patient_id]
    pattern = "|".join(CONTROLLED)
    controlled = theirs[theirs["generic_name"].str.contains(pattern, case=False, na=False)]
    their_stays = admissions[admissions["patient_id"] == patient_id]

    # One row per drug, not per prescription: some patients have over 1,000 prescriptions (too many tokens)
    # e.g. P00514: {"generic_name": "acetaminophen / oxycodone hydrochloride", "prescriptions": 304,
    #               "dispenses": 912, "first": "2016-11-29", "last": "2026-12-01"}
    by_drug = controlled.groupby("generic_name").agg(
        prescriptions=("start_date", "count"),
        dispenses=("dispenses", "sum"),
        first=("start_date", "min"),
        last=("start_date", "max"),
    )
    return {
        "patient_id": patient_id,
        "controlled_prescriptions": len(controlled),
        "by_drug": by_drug.reset_index().to_dict("records"),
        "active_now": controlled[controlled["status"] == "Active"]["medication"].tolist(),
        "emergency_visits": int((their_stays["admission_type"] == "Emergency").sum()),
        "all_stays": len(their_stays),
    }


doctor_tools = [condition_outcomes, condition_treatments, get_patient_record, get_admission_details,
                search_medical_knowledge, search_clinical_notes,
                controlled_substance_history]


# ================================================================ The bots
ADMIN_PROMPT = (
    "You help administrators of Synthetica General Hospital (synthetic data: stays 2021-2025, medications 2019-2026). "
    "Use the tools for every number; never guess or add numbers up yourself. Keep answers short. "
    "Use stays_by_month for trends and surges, top_medications and medication_by_month for drug stock planning, "
    "and unusual_bills for billing reviews (call them 'worth a review', never 'fraud'). "
    "You have no access to clinical notes or medical records. If there is any question outside the hospital data, say you don't know."
)

DOCTOR_PROMPT = (
    "You support doctors at Synthetica General Hospital (synthetic data, stays 2021-2025). "
    "Use the hospital tools for patients and hospital statistics, search_medical_knowledge for general medical "
    "questions (cite the source_url), and search_clinical_notes for doctors' notes. Be concise. "
    "Searches return only 4 results. If the question uses everyday words, first search with them; if the results "
    "point to a likely condition, search again with that condition's medical name and answer from that second search. "
    "controlled_substance_history gives facts only: never call a patient an addict or drug-seeking; leave judgement "
    "to the doctor."
)

@wrap_model_call
def use_student_key(request, handler):
    """Runs before every LLM call. If the student typed their own OpenAI key, this call uses it."""
    # In plain English: "Same agent, same prompt, same tools, same memory; only the key that pays for this call changes."
    # e.g. context={"api_key": "sk-proj-..."} -> this call is billed to the student
    #      context={"api_key": None}          -> keep the model built at startup (your key from .env)
    key = (request.runtime.context or {}).get("api_key")
    if key:
        request = request.override(model=ChatOpenAI(model="gpt-4o-mini", api_key=key))
    return handler(request)


# checkpointer = memory: each chat (thread_id) remembers its earlier questions
# middleware   = use_student_key runs before every LLM call (see above)
admin_bot = create_agent("openai:gpt-4o-mini", tools=admin_tools, system_prompt=ADMIN_PROMPT,
                         checkpointer=InMemorySaver(), middleware=[use_student_key])
doctor_bot = create_agent("openai:gpt-4o-mini", tools=doctor_tools, system_prompt=DOCTOR_PROMPT,
                          checkpointer=InMemorySaver(), middleware=[use_student_key])
BOTS = {"admin": admin_bot, "doctor": doctor_bot}

# gpt-4o-mini prices, US dollars per 1 million tokens (check openai.com/api/pricing)
PRICE_INPUT = 0.15
PRICE_OUTPUT = 0.60


def ask(bot_name, question, thread_id, api_key=None):
    """Ask one bot a question inside one conversation. Returns the answer, the tools used and the cost.

    api_key: the student's own OpenAI key, or None to use yours from .env. It is used for this question only
    and never saved. (Pinecone searches still embed the question with your key: a tiny fraction of a cent.)
    """
    result = BOTS[bot_name].invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"configurable": {"thread_id": thread_id},
                "run_name": f"{bot_name} bot"},       # the trace's name in LangSmith, e.g. "admin bot"
        context={"api_key": api_key},                 # read by use_student_key before each LLM call
    )

    # With memory, result["messages"] holds the WHOLE conversation.
    # Keep only this turn: everything from the last user question onwards.
    messages = result["messages"]
    last_question = max(i for i, m in enumerate(messages) if m.type == "human")
    this_turn = messages[last_question:]

    tools_used = []
    tokens_in = 0
    tokens_out = 0
    for message in this_turn:
        for call in getattr(message, "tool_calls", []):
            tools_used.append({"name": call["name"], "args": call["args"]})
        usage = getattr(message, "usage_metadata", None)
        if usage:
            tokens_in += usage["input_tokens"]
            tokens_out += usage["output_tokens"]

    cost = tokens_in / 1_000_000 * PRICE_INPUT + tokens_out / 1_000_000 * PRICE_OUTPUT
    return {
        "answer": messages[-1].content,
        "tools": tools_used,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost": round(cost, 6),
    }
