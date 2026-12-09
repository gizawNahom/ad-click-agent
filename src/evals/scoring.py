"""Pure scoring rules. No LLM, no database."""


def numbers_match(expected: float, actual: float, tolerance: float = 0.01) -> bool:
    """Relative tolerance. Expected 0 needs an exact 0 (no relative gap exists)."""
    if expected == 0:
        return actual == 0
    return abs(actual - expected) <= tolerance * abs(expected)


def rankings_match(expected_groups: list[set], actual: list) -> bool:
    """expected_groups: best first; items in one set are tied, so their order is free.
    Example: [{"a"}, {"b", "c"}] accepts ["a","b","c"] and ["a","c","b"], not ["b","a","c"].
    """
    position = 0
    for group in expected_groups:
        chunk = actual[position : position + len(group)]
        if set(chunk) != group:
            return False
        position += len(group)
    return position == len(actual)
