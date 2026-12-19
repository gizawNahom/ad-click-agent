from src.rag.chunker import Chunk, chunk_markdown

DOC = "# Title\nintro\n\n## click\nIs 1 if clicked.\n\n## hour\nYYMMDDHH.\n"


def test_one_chunk_per_section_and_the_intro_is_dropped():
    assert chunk_markdown("f.md", DOC) == [
        Chunk("f.md", "click", "click\nIs 1 if clicked."),
        Chunk("f.md", "hour", "hour\nYYMMDDHH."),
    ]


def test_real_docs_chunk_and_every_chunk_has_text():
    for name in ("avazu_fields.md", "ad_glossary.md"):
        chunks = chunk_markdown(name, open(f"docs/{name}").read())
        assert len(chunks) >= 5
        assert all(c.text.strip() != c.title for c in chunks)  # a body exists, not only a heading
