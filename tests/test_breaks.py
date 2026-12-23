"""Tests for rightbasis.breaks. Offline and seeded.

A detected break only means something if the date was not chosen by the analyst, so the
first tests ask detection to find a planted break without being told where it is, and not
to invent one in a stationary series.
"""

import numpy as np
import pandas as pd
import pytest

from rightbasis import breaks as bk

N = 2520
IDX = pd.date_range("2016-01-01", periods=N, freq="B")
MID = IDX[N // 2]


def planted_shift(rs):
    """A real edge (Sharpe about 2.5) for the first half, pure noise for the second."""
    return pd.Series(np.r_[rs.normal(0.0016, 0.01, N // 2),
                           rs.normal(0.0000, 0.01, N - N // 2)], index=IDX)


@pytest.fixture(scope="module")
def data():
    # One generator drawn in a fixed order, so every series is reproducible.
    rs = np.random.RandomState(11)
    planted = planted_shift(rs)
    stationary = pd.Series(rs.normal(0.0005, 0.01, N), index=IDX)
    short = pd.Series(rs.normal(0, 1, 50))
    bench = pd.Series(rs.normal(0.0004, 0.009, N), index=IDX)
    beta_shift = pd.Series(
        np.r_[0.2 * bench.values[:N // 2] + rs.normal(0, 0.005, N // 2),
              1.5 * bench.values[N // 2:] + rs.normal(0, 0.005, N - N // 2)], index=IDX)
    return dict(planted=planted, stationary=stationary, short=short, bench=bench,
                beta_shift=beta_shift)


# --- detection -------------------------------------------------------------------------
def test_planted_regime_change_is_detected(data):
    assert len(bk.detect_breaks(data["planted"], min_size=252)) >= 1


# Break location is high-variance, so these look at many seeds and not one draw.
@pytest.fixture(scope="module")
def many_runs():
    hits, errs = 0, []
    for k in range(12):
        y = planted_shift(np.random.RandomState(1000 + k))
        found = bk.detect_breaks(y, min_size=252)
        if found:
            hits += 1
            errs.append(min(abs(y.index.get_loc(d) - N // 2) for d in found))
    return hits, errs


def test_large_regime_change_is_detected_in_most_runs(many_runs):
    assert many_runs[0] >= 10


def test_median_date_error_is_under_nine_months(many_runs):
    errs = many_runs[1]
    assert errs and np.median(errs) < 200


def test_stationary_series_yields_no_breaks(data):
    assert bk.detect_breaks(data["stationary"], min_size=252) == []


def test_too_short_series_returns_no_breaks(data):
    assert bk.detect_breaks(data["short"]) == []


def test_smoothed_input_manufactures_false_breaks(data):
    # Why to pass raw returns: overlapping windows make even an IID series look piecewise
    # constant.
    s = data["stationary"]
    rolling = (s.rolling(252).mean() / s.rolling(252).std() * np.sqrt(252)).dropna()
    assert (len(bk.detect_breaks(rolling, min_size=120))
            > len(bk.detect_breaks(s, min_size=252)))


# --- Chow test -------------------------------------------------------------------------
def test_chow_detects_the_mean_shift(data):
    assert bk.chow_test(data["planted"], MID)["pvalue"] < 0.05


def test_chow_does_not_fire_on_a_stable_series(data):
    assert bk.chow_test(data["stationary"], MID)["pvalue"] > 0.05


@pytest.fixture(scope="module")
def beta_chow(data):
    return bk.chow_test(data["beta_shift"], MID, x=data["bench"])


def test_chow_catches_a_beta_shift(beta_chow):
    assert beta_chow["pvalue"] < 0.01


def test_chow_reports_both_sample_sizes(beta_chow):
    assert beta_chow["n_before"] > 0 and beta_chow["n_after"] > 0


def test_chow_refuses_a_break_with_too_little_data_on_one_side(data):
    edge = bk.chow_test(data["planted"], IDX[3])
    assert not np.isfinite(edge["pvalue"]) or "note" in edge


# --- attribution -----------------------------------------------------------------------
@pytest.fixture(scope="module")
def attribution(data):
    return bk.regime_attribution(data["planted"], [MID])


def test_attribution_splits_into_regimes(attribution):
    assert len(attribution) == 2


def test_winning_regime_carries_the_growth(attribution):
    assert attribution["share_of_growth"].max() > 0.7


def test_regime_sharpes_differ_materially(attribution):
    assert abs(attribution["sharpe"].iloc[0] - attribution["sharpe"].iloc[1]) > 1.0


def test_attribution_counts_the_break_day_once(attribution):
    # The break day opens the second regime, the same side chow_test puts it on.
    assert list(attribution["days"]) == [N // 2, N - N // 2]
    assert attribution["end"].iloc[0] == str(IDX[N // 2 - 1].date())
    assert attribution["start"].iloc[1] == str(MID.date())
