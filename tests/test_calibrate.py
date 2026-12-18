import numpy as np

from src.calibrate import apply_platt, fit_platt


def test_platt_pulls_an_overconfident_model_back_to_the_true_rate():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.05, 0.3, 20000)
    y = (rng.uniform(size=true_p.size) < true_p).astype(int)
    too_high = np.clip(true_p + 0.05, 0, 1)  # model overpredicts by 5 points, like ours does

    fixed = apply_platt(fit_platt(too_high, y), too_high)

    assert abs(too_high.mean() - y.mean()) > 0.04
    assert abs(fixed.mean() - y.mean()) < 0.005


def test_platt_keeps_the_ranking():
    p = np.array([0.1, 0.2, 0.3, 0.4])
    platt = fit_platt(np.tile(p, 50), np.tile([0, 0, 1, 1], 50))
    assert np.all(np.diff(apply_platt(platt, p)) > 0)  # same order, so AUC cannot change
