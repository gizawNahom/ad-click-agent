"""search_docs tool: the agent asks, the retriever answers with the closest doc chunks."""
import os

from google import genai

from src.rag.chunker import chunk_markdown
from src.rag.embedder import GeminiEmbedder
from src.rag.retriever import Retriever

DOC_FILES = ("avazu_fields.md", "ad_glossary.md")


class SearchDocsTool:
    name = "search_docs"
    description = (
        "Search the documentation: what the Avazu columns mean (including which are anonymised and "
        "which data does not exist) and a glossary of ad metrics (CTR, CPM, CPC, CVR...). "
        "Returns the 3 closest chunks, best first, each with a similarity score."
    )
    parameters = {
        "properties": {"query": {"type": "string", "description": "What you want to know, in plain words"}},
        "required": ["query"],
    }

    def __init__(self, retriever: Retriever, k: int = 3):
        self.retriever = retriever
        self.k = k

    def run(self, args: dict) -> dict:
        hits = self.retriever.search(args["query"], self.k)
        return {"chunks": [{"source": h.chunk.source, "text": h.chunk.text, "score": round(h.score, 3)} for h in hits]}


def load_chunks(docs_dir: str = "docs"):
    chunks = []
    for name in DOC_FILES:
        with open(os.path.join(docs_dir, name)) as f:
            chunks += chunk_markdown(name, f.read())
    return chunks


def build_search_docs(embedder=None, docs_dir: str = "docs", cache_path: str = "cache/embeddings.json") -> SearchDocsTool:
    embedder = embedder or GeminiEmbedder(genai.Client(api_key=os.environ["GEMINI_API_KEY"]))
    return SearchDocsTool(Retriever(load_chunks(docs_dir), embedder, cache_path))
