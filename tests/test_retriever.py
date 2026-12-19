import pytest

from src.rag.chunker import Chunk
from src.rag.retriever import Retriever

CHUNKS = [Chunk("f.md", "cats", "cats"), Chunk("f.md", "dogs", "dogs"), Chunk("f.md", "cars", "cars")]
VECTORS = {"cats": [1.0, 0.0, 0.0], "dogs": [0.0, 1.0, 0.0], "cars": [0.0, 0.0, 1.0],
           "kitten": [3.0, 1.0, 0.0]}  # points mostly towards cats; length 3.2 is ignored


class FakeEmbedder:
    """Looks vectors up in a table. Counts calls so tests can see when the cache is used."""

    def __init__(self):
        self.document_calls = []

    def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        return [VECTORS[t] for t in texts]

    def embed_query(self, text):
        return VECTORS[text]


def test_search_returns_best_first_with_cosine_scores(tmp_path):
    retriever = Retriever(CHUNKS, FakeEmbedder(), str(tmp_path / "c.json"))
    hits = retriever.search("kitten", k=2)
    assert [h.chunk.title for h in hits] == ["cats", "dogs"]
    assert hits[0].score == pytest.approx(3 / (10 ** 0.5))  # dot 3, lengths 1 and sqrt(10)
    assert hits[1].score == pytest.approx(1 / (10 ** 0.5))


def test_second_start_reads_the_cache_and_does_not_embed_again(tmp_path):
    path = str(tmp_path / "c.json")
    Retriever(CHUNKS, FakeEmbedder(), path)
    second = FakeEmbedder()
    Retriever(CHUNKS, second, path)
    assert second.document_calls == []


def test_only_a_changed_chunk_is_embedded_again(tmp_path):
    path = str(tmp_path / "c.json")
    Retriever(CHUNKS[:2], FakeEmbedder(), path)
    embedder = FakeEmbedder()
    Retriever(CHUNKS, embedder, path)  # "cars" is new
    assert embedder.document_calls == [["cars"]]
