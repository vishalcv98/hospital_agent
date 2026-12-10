"""A small web app for the two hospital bots.

Run:   python app.py
Open:  http://127.0.0.1:5000
"""
import openai
from flask import Flask, jsonify, render_template, request

import bots          # loads the data, connects to Pinecone and builds the two bots (takes a few seconds)

app = Flask(__name__)


@app.route("/")
def home():
    # The chat page: templates/index.html
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    # In plain English: "The page sends {bot, question, thread_id, api_key}; we ask that bot and send back its reply."
    # e.g. {"bot": "admin", "question": "And in 2023?", "thread_id": "3f9c...", "api_key": ""}
    data = request.get_json()
    bot_name = data.get("bot")
    question = (data.get("question") or "").strip()
    thread_id = data.get("thread_id")
    api_key = (data.get("api_key") or "").strip() or None    # blank box -> None -> your key from .env

    if bot_name not in bots.BOTS or not question or not thread_id:
        return jsonify({"error": "Send a bot ('admin' or 'doctor'), a question and a thread_id."}), 400

    try:
        reply = bots.ask(bot_name, question, thread_id, api_key)
    except openai.AuthenticationError:    # e.g. a typo in the student's key
        return jsonify({"error": "OpenAI did not accept that API key. Check it, or clear the box to use the class key."}), 401
    except openai.RateLimitError:         # e.g. a key with no credit left, or too many questions in one minute
        return jsonify({"error": "OpenAI says this key is out of credit or over its rate limit. Wait a minute, or clear the key box."}), 429
    except Exception as error:            # e.g. OpenAI or Pinecone not reachable
        return jsonify({"error": str(error)}), 500
    return jsonify(reply)


if __name__ == "__main__":
    app.run(port=5000, debug=False)       # debug=False: the auto-reloader would load all the data twice
