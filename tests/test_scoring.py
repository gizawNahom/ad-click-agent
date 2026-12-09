from src.evals.scoring import numbers_match, rankings_match


def test_number_within_one_percent_of_expected():
    assert numbers_match(0.1692, 0.1700)
    assert not numbers_match(0.1692, 0.171)


def test_number_expected_zero_needs_exact_zero():
    assert numbers_match(0, 0)
    assert not numbers_match(0, 0.0004)


def test_ranking_order_matters_between_groups():
    assert rankings_match([{"a"}, {"b"}], ["a", "b"])
    assert not rankings_match([{"a"}, {"b"}], ["b", "a"])


def test_ranking_order_is_free_inside_a_tie():
    assert rankings_match([{"a"}, {"b", "c"}], ["a", "c", "b"])


def test_ranking_wrong_length_or_item_fails():
    assert not rankings_match([{"a"}, {"b"}], ["a"])
    assert not rankings_match([{"a"}], ["a", "b"])
    assert not rankings_match([{"a"}, {"b"}], ["a", "x"])
