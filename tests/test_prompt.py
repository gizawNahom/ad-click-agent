from src.agent.prompt import SYSTEM_PROMPT


def test_prompt_states_the_decided_rules():
    for text in ["site_id", "at least 100 impressions", "14103000", "0.693", "YYMMDDHH"]:
        assert text in SYSTEM_PROMPT
