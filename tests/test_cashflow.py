import numpy as np
from student_1.cashflow_forecast import (
    forecast_naive,
    forecast_seasonal_naive,
    forecast_ets,
    metrics,
    SEASON,
)


def _train():
    t = np.arange(30)
    return 100_000 + 2_000 * t + 10_000 * np.sin(t * 2 * np.pi / SEASON)


def test_naive_repeats_last_value():
    train = _train()
    out = forecast_naive(train, 6)
    assert len(out) == 6
    assert np.all(out == train[-1])


def test_seasonal_naive_repeats_last_season():
    train = _train()
    out = forecast_seasonal_naive(train, 6)
    assert np.allclose(out, train[-SEASON:-SEASON + 6])


def test_ets_returns_horizon_without_nans():
    out = forecast_ets(_train(), 6)
    assert len(out) == 6
    assert not np.isnan(out).any()


def test_ets_falls_back_to_naive_on_short_series():
    short = np.array([100.0, 110.0, 120.0, 130.0, 140.0])  # 12 se kam, fitting fail hogi
    out = forecast_ets(short, 6)
    assert np.all(out == short[-1])


def test_metrics_perfect_forecast_is_zero():
    actual = _train()[:6]
    m = metrics(actual, actual)
    assert m["mae"] == 0 and m["rmse"] == 0


def test_rmse_at_least_mae():
    actual = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0])
    pred = actual + np.array([10, -50, 30, 0, -20, 80])
    m = metrics(actual, pred)
    assert m["rmse"] >= m["mae"] >= 0
