"""Ad copy duel: a writer and a critic loop until the headline is good, then a human approves.

Run:  .venv/bin/python playground/langgraph/duel.py "noise-cancelling headphones for students"
"""
import json
import os
import sys
import uuid
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from google import genai
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

PASS_SCORE = 8
MAX_TRIES = 3
LOG_PATH = Path(__file__).parent / "runs.jsonl"


class State(TypedDict):
    product: str
    headline: str
    score: int
    feedback: str      # critic's line, or the human's note after a reject
    attempts: int      # drafts in this round; reset to 0 when the human rejects
    total_drafts: int  # drafts in the whole run; never reset
    status: str        # "pending", "approved" or "rejected"


class Review(BaseModel):
    """The critic's structured output."""
    score: int
    feedback: str


# --- Routers: read the state, return the next node. They never change the state. ---

def after_critic(state: State) -> str:
    if state["score"] >= PASS_SCORE or state["attempts"] >= MAX_TRIES:
        return "approve"
    return "writer"


def after_approve(state: State) -> str:
    return END if state["status"] == "approved" else "writer"


# --- Graph ---

def build_graph(write, critique):
    """write(product, headline, feedback) -> str. critique(product, headline) -> Review.

    The two LLM calls are passed in, so tests can use fakes.
    """

    def writer(state: State) -> dict:
        headline = write(state["product"], state["headline"], state["feedback"])
        return {
            "headline": headline,
            "attempts": state["attempts"] + 1,
            "total_drafts": state["total_drafts"] + 1,
        }

    def critic(state: State) -> dict:
        review = critique(state["product"], state["headline"])
        print(f"  try {state['attempts']}: {state['headline']!r} -> {review.score}/10 ({review.feedback})")
        return {"score": review.score, "feedback": review.feedback}

    def approve(state: State) -> dict:
        # On resume this node restarts from the top, so nothing goes before interrupt().
        answer = interrupt({"headline": state["headline"], "score": state["score"]})
        if answer["approved"]:
            return {"status": "approved"}
        return {"status": "rejected", "feedback": answer["note"], "attempts": 0}

    builder = StateGraph(State)
    builder.add_node("writer", writer)
    builder.add_node("critic", critic)
    builder.add_node("approve", approve)
    builder.add_edge(START, "writer")
    builder.add_edge("writer", "critic")
    builder.add_conditional_edges("critic", after_critic, ["approve", "writer"])
    builder.add_conditional_edges("approve", after_approve, [END, "writer"])
    return builder.compile(checkpointer=InMemorySaver())


def initial_state(product: str) -> State:
    return {"product": product, "headline": "", "score": 0, "feedback": "",
            "attempts": 0, "total_drafts": 0, "status": "pending"}


# --- Real LLM (Gemini) ---

def gemini_fns(client, model="gemini-3.5-flash-lite"):
    def write(product, headline, feedback):
        prompt = f"Write one short ad headline for: {product}. Reply with the headline only."
        if headline:
            prompt += (f"\nYour last headline was: {headline}\nFeedback on it: {feedback}\n"
                       "Write a new headline that follows this feedback exactly, even if it goes against your own taste.")
        return client.models.generate_content(model=model, contents=prompt).text.strip()

    def critique(product, headline):
        prompt = (f"You are a strict ad critic. Product: {product}\nHeadline: {headline}\n"
                  "Score the headline from 1 to 10 and give one line of feedback.")
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config={"response_mime_type": "application/json", "response_schema": Review},
        )
        return response.parsed  # a Review object

    return write, critique


# --- Run it ---

def log_run(state: State, path=LOG_PATH):
    row = {
        "product": state["product"],
        "final_round_attempts": state["attempts"],
        "total_drafts": state["total_drafts"],
        "final_score": state["score"],
        "headline": state["headline"],
    }
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def main():
    load_dotenv(".env")
    product = " ".join(sys.argv[1:]) or "noise-cancelling headphones for students"
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    graph = build_graph(*gemini_fns(client))
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = graph.invoke(initial_state(product), config)
    while "__interrupt__" in result:
        shown = result["__interrupt__"][0].value
        print(f"\nHeadline: {shown['headline']}  (critic: {shown['score']}/10)")
        note = input("Enter to approve, or type a note to reject: ").strip()
        answer = {"approved": True} if not note else {"approved": False, "note": note}
        result = graph.invoke(Command(resume=answer), config)

    print("Logged:", log_run(result))


if __name__ == "__main__":
    main()
