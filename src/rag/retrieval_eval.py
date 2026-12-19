"""Retrieval eval: for each question, are the chunks that answer it in the top 3?
No LLM and no agent. A question that needs two chunks is a hit only if BOTH are in the top 3.

Run:  .venv/bin/python -m src.rag.retrieval_eval
"""
import json
import os
from dataclasses import dataclass

from dotenv import load_dotenv

from src.rag.embedder import GeminiEmbedder
from src.rag.retriever import Retriever
from src.rag.search_docs import load_chunks

FIELDS, GLOSSARY = "avazu_fields.md", "ad_glossary.md"
K = 3


@dataclass(frozen=True)
class RetrievalQuestion:
    text: str
    expected: tuple  # ((source, title), ...) every one must be in the top K


QUESTIONS = [
    # direct: uses the doc's own words
    RetrievalQuestion("What is the C14 column?", ((FIELDS, "anonymised fields C1 and C14 to C21"),)),
    RetrievalQuestion("What does CPM stand for?", ((GLOSSARY, "CPM"),)),
    # indirect: different words than the doc
    RetrievalQuestion("How much does an advertiser pay when someone taps an ad?", ((GLOSSARY, "CPC"),)),
    RetrievalQuestion("Which column tells me when an ad was shown, and in what format?", ((FIELDS, "hour"),)),
    RetrievalQuestion("What share of people who tap an ad go on to buy or install?", ((GLOSSARY, "CVR"),)),
    RetrievalQuestion("Is device_ip a real IP address?", ((FIELDS, "device columns"),)),
    RetrievalQuestion("Where on the page was the ad displayed?", ((FIELDS, "banner_pos"),)),
    RetrievalQuestion("Is a placement the same thing as a website?", ((GLOSSARY, "Placement"),)),
    # needs two chunks
    RetrievalQuestion("Is the click rate the same as CTR, and which column gives me it?",
                      ((GLOSSARY, "CTR"), (FIELDS, "click"))),
    RetrievalQuestion("Can I work out CPA from this table?",
                      ((GLOSSARY, "CPA"), (FIELDS, "revenue, cost and conversions"))),
]


def is_hit(question: RetrievalQuestion, hits) -> bool:
    found = {(h.chunk.source, h.chunk.title) for h in hits}
    return all(pair in found for pair in question.expected)


def evaluate(retriever, questions=QUESTIONS, k: int = K) -> list[dict]:
    rows = []
    for q in questions:
        hits = retriever.search(q.text, k)
        rows.append({"question": q.text, "hit": is_hit(q, hits),
                     "expected": [t for _, t in q.expected],
                     "top": [{"title": h.chunk.title, "score": round(h.score, 3)} for h in hits]})
    return rows


def main() -> None:
    load_dotenv(".env")
    from google import genai
    embedder = GeminiEmbedder(genai.Client(api_key=os.environ["GEMINI_API_KEY"]))
    rows = evaluate(Retriever(load_chunks(), embedder))
    for r in rows:
        print(f"[{'HIT ' if r['hit'] else 'MISS'}] {r['question']}")
        print(f"       expected: {r['expected']}")
        print(f"       top {K}:    {[(t['title'], t['score']) for t in r['top']]}")
    hits = sum(r["hit"] for r in rows)
    print(f"\nhit@{K}: {hits}/{len(rows)}")
    os.makedirs("results", exist_ok=True)
    with open("results/retrieval_eval.json", "w") as f:
        json.dump({"hit_at_k": hits, "total": len(rows), "k": K, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
