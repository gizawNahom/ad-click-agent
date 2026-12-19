"""Gemini embeddings. Turns text into a vector (a list of numbers) so we can compare meaning."""
from google.genai import types

MODEL = "gemini-embedding-001"  # text only; gemini-embedding-2 merges a list into ONE vector


class GeminiEmbedder:
    def __init__(self, client, model: str = MODEL):
        self.client = client
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        config = types.EmbedContentConfig(task_type=task_type)
        result = self.client.models.embed_content(model=self.model, contents=texts, config=config)
        return [e.values for e in result.embeddings]
