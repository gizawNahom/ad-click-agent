"""Splits a markdown doc into chunks: one chunk per '## ' section."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    source: str  # file name, e.g. "avazu_fields.md"
    title: str  # the '## ' heading
    text: str  # heading plus body, so the chunk names its own subject


def chunk_markdown(source: str, markdown: str) -> list[Chunk]:
    chunks = []
    for section in markdown.split("\n## ")[1:]:  # [0] is the '# ' title and intro: not a chunk
        title, _, body = section.partition("\n")
        chunks.append(Chunk(source, title.strip(), f"{title.strip()}\n{body.strip()}"))
    return chunks
