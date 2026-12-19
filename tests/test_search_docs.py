from src.agent.app import Agent
from src.agent.domain import Reply, ToolCall
from src.rag.chunker import Chunk
from src.rag.retriever import Retriever
from src.rag.search_docs import SearchDocsTool, load_chunks

CHUNKS = [Chunk("a.md", "cats", "cats\nmeow"), Chunk("b.md", "dogs", "dogs\nwoof")]


class FakeEmbedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] if t.startswith("cats") else [0.0, 1.0] for t in texts]

    def embed_query(self, text):
        return [1.0, 0.1]


def make_tool(tmp_path, k=2):
    return SearchDocsTool(Retriever(CHUNKS, FakeEmbedder(), str(tmp_path / "c.json")), k)


def test_run_returns_chunks_best_first_with_source_text_and_score(tmp_path):
    result = make_tool(tmp_path).run({"query": "kitten"})
    assert [c["source"] for c in result["chunks"]] == ["a.md", "b.md"]
    assert result["chunks"][0]["text"] == "cats\nmeow"
    assert result["chunks"][0]["score"] > result["chunks"][1]["score"]


def test_k_limits_how_many_chunks_come_back(tmp_path):
    assert len(make_tool(tmp_path, k=1).run({"query": "kitten"})["chunks"]) == 1


def test_the_agent_can_call_it_like_any_other_tool(tmp_path):
    class Script:
        def __init__(self):
            self.replies = [Reply(tool_call=ToolCall("search_docs", {"query": "kitten"})), Reply(text="done")]
            self.last = None

        def generate(self, messages, tools):
            self.last = messages
            return self.replies.pop(0)

    llm = Script()
    assert Agent(llm, [make_tool(tmp_path)], "SYS").ask("q") == "done"
    assert llm.last[-1].result["chunks"][0]["source"] == "a.md"


def test_real_docs_load():
    assert len(load_chunks()) == 18
