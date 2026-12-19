from src.rag.chunker import Chunk
from src.rag.retrieval_eval import QUESTIONS, RetrievalQuestion, evaluate, is_hit
from src.rag.retriever import Hit, Retriever
from src.rag.search_docs import load_chunks


def hits(*titles):
    return [Hit(Chunk("f.md", t, t), 0.5) for t in titles]


def test_one_expected_chunk_in_the_top_is_a_hit():
    assert is_hit(RetrievalQuestion("q", (("f.md", "a"),)), hits("b", "a"))


def test_two_expected_chunks_need_both():
    q = RetrievalQuestion("q", (("f.md", "a"), ("f.md", "b")))
    assert is_hit(q, hits("a", "b", "c"))
    assert not is_hit(q, hits("a", "c"))


def test_same_title_in_another_file_does_not_count():
    assert not is_hit(RetrievalQuestion("q", (("other.md", "a"),)), hits("a"))


def test_every_expected_chunk_exists_in_the_real_docs():
    real = {(c.source, c.title) for c in load_chunks()}
    assert len(QUESTIONS) == 10
    for q in QUESTIONS:
        assert set(q.expected) <= real, q


def test_evaluate_reports_hit_and_the_top_titles(tmp_path):
    class Fake:
        def embed_documents(self, texts):
            return [[1.0, 0.0] if t.startswith("a") else [0.0, 1.0] for t in texts]

        def embed_query(self, text):
            return [1.0, 0.0]

    retriever = Retriever([Chunk("f.md", "a", "a"), Chunk("f.md", "b", "b")], Fake(), str(tmp_path / "c.json"))
    rows = evaluate(retriever, [RetrievalQuestion("q", (("f.md", "a"),))], k=1)
    assert rows[0]["hit"] and rows[0]["top"][0]["title"] == "a"
