"""No network: fake write/critique functions stand in for Gemini."""
import uuid

from langgraph.graph import END
from langgraph.types import Command

from duel import Review, after_approve, after_critic, build_graph, initial_state


class FakeLLM:
    """Critic returns scores from a list, in order. Writer returns 'h1', 'h2', ..."""

    def __init__(self, scores):
        self.scores = list(scores)
        self.feedback_seen = []

    def write(self, product, headline, feedback):
        self.feedback_seen.append(feedback)
        return f"h{len(self.feedback_seen)}"

    def critique(self, product, headline):
        return Review(score=self.scores.pop(0), feedback="be punchier")


def start(fake):
    graph = build_graph(fake.write, fake.critique)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    return graph, config, graph.invoke(initial_state("headphones"), config)


# --- Routers alone ---

def test_after_critic_passing_score_goes_to_approve():
    assert after_critic({"score": 8, "attempts": 1}) == "approve"


def test_after_critic_low_score_goes_back_to_writer():
    assert after_critic({"score": 5, "attempts": 2}) == "writer"


def test_after_critic_low_score_at_max_tries_goes_to_approve():
    assert after_critic({"score": 2, "attempts": 3}) == "approve"


def test_after_approve():
    assert after_approve({"status": "approved"}) == END
    assert after_approve({"status": "rejected"}) == "writer"


# --- Whole graph ---

def test_loops_until_critic_passes_then_pauses_for_human():
    fake = FakeLLM(scores=[4, 9])
    graph, config, result = start(fake)

    assert result["__interrupt__"][0].value == {"headline": "h2", "score": 9}

    result = graph.invoke(Command(resume={"approved": True}), config)
    assert result["status"] == "approved"
    assert result["attempts"] == 2
    assert result["total_drafts"] == 2


def test_gives_up_after_three_tries():
    fake = FakeLLM(scores=[2, 3, 4])
    graph, config, result = start(fake)

    assert result["__interrupt__"][0].value == {"headline": "h3", "score": 4}


def test_reject_resets_round_and_writer_gets_the_note():
    fake = FakeLLM(scores=[9, 3, 3, 3])
    graph, config, result = start(fake)

    result = graph.invoke(Command(resume={"approved": False, "note": "mention battery"}), config)

    assert fake.feedback_seen[1] == "mention battery"
    assert result["__interrupt__"][0].value == {"headline": "h4", "score": 3}

    result = graph.invoke(Command(resume={"approved": True}), config)
    assert result["attempts"] == 3       # final round only
    assert result["total_drafts"] == 4   # 1 before the reject + 3 after
