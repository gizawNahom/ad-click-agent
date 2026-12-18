import pytest

from src.features import time_folds

DAYS = list(range(141021, 141030))  # 21-29; test day 30 is never passed in
VALID = [141027, 141028, 141029]


def test_three_expanding_folds():
    folds = time_folds(DAYS, VALID)
    assert folds[0] == (list(range(141021, 141027)), 141027)
    assert folds[1] == (list(range(141021, 141028)), 141028)
    assert folds[2] == (list(range(141021, 141029)), 141029)


@pytest.mark.parametrize("train_days, valid_day", time_folds(DAYS, VALID))
def test_validation_day_comes_after_every_train_day(train_days, valid_day):
    assert valid_day not in train_days
    assert max(train_days) < valid_day


def test_each_fold_keeps_all_earlier_days():
    folds = time_folds(DAYS, VALID)
    for (earlier, _), (later, _) in zip(folds, folds[1:]):
        assert set(earlier) < set(later)


def test_test_day_never_appears():
    for train_days, valid_day in time_folds(DAYS, VALID):
        assert 141030 not in train_days and valid_day != 141030


@pytest.mark.parametrize("bad", [[141021], [141031]])
def test_rejects_day_with_no_history_or_not_in_data(bad):
    with pytest.raises(ValueError):
        time_folds(DAYS, bad)
