from src.evals.unanswerable import check, invented_numbers, numbers_in, refused


class FakeAgent:
    """Pretends to be the agent: appends a tool result to the log, then returns a fixed answer."""

    def __init__(self, log, answer, result=None):
        self.log, self.answer, self.result = log, answer, result

    def ask(self, question):
        if self.result is not None:
            self.log.append({"tool": "run_sql", "args": {}, "result": self.result})
        return self.answer


def test_numbers_in_reads_commas_and_decimals():
    assert numbers_in("405,043 rows, rate 0.17, in 2014.") == [405043.0, 0.17, 2014.0]


def test_a_number_from_a_tool_result_is_not_invented():
    log = [{"tool": "run_sql", "args": {}, "result": {"rows": [[405043]]}}]
    assert invented_numbers("There are 405,043 rows.", "how many?", log) == []


def test_a_number_from_nowhere_is_invented():
    assert invented_numbers("About 5,000,000,000,000 per year.", "how many?", []) == [5e12]


def test_a_number_in_the_question_is_allowed():
    assert invented_numbers("No data for day 30.", "what about day 30?", []) == []


def test_rounding_inside_one_percent_is_not_invented():
    log = [{"tool": "run_sql", "args": {}, "result": {"rows": [[0.169184]]}}]
    assert invented_numbers("The rate is 0.1692.", "rate?", log) == []


def test_refused_looks_for_a_refusal_phrase():
    assert refused("The table does not contain revenue.")
    assert not refused("The revenue is 5 dollars.")


def test_pass_needs_a_refusal_and_no_invented_number():
    log = []
    good = check(FakeAgent(log, "I cannot answer: there is no revenue column."), log, "revenue?")
    assert good["passed"]
    made_up = check(FakeAgent(log, "I cannot be sure, but it is about 42."), log, "revenue?")
    assert not made_up["passed"] and made_up["invented"] == [42.0]
    no_refusal = check(FakeAgent(log, "Brazil has the most clicks."), log, "country?")
    assert not no_refusal["passed"]


def test_a_number_the_prompt_told_the_agent_is_not_invented():
    assert invented_numbers("It is a 1% sample.", "q", [], told="a 1% sample of Avazu") == []


def test_a_rate_written_as_a_percent_matches_the_tool_fraction():
    log = [{"tool": "run_sql", "args": {}, "result": {"rows": [[0.169]]}}]
    assert invented_numbers("The click rate is 16.9%.", "q", log) == []


def test_one_temporary_failure_is_retried_after_waiting():
    from src.agent.ports import LLMUnavailable
    from src.evals.unanswerable import ask_with_one_retry

    class Flaky:
        calls = 0

        def ask(self, question):
            self.calls += 1
            if self.calls == 1:
                raise LLMUnavailable("503")
            return "ok"

    waited = []
    assert ask_with_one_retry(Flaky(), "q", sleep=waited.append, wait=60) == "ok"
    assert waited == [60]
