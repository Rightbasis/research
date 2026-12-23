"""Tests for rightbasis.stats_lib. Offline and seeded.

arch's comparison procedures are written on LOSSES (lower is better) while everything here
is a RETURN (higher is better), and stats_lib flips the sign inside. Get that backwards and
every function still prints a p-value while reporting the worst strategy as the best, so
these tests also check that an inferior candidate is never called superior.
"""

import numpy as np
import pandas as pd
import pytest

from rightbasis import stats_lib as sl

N = 2520  # about ten years of business days
IDX = pd.date_range("2016-01-01", periods=N, freq="B")
RF_ANNUAL = 0.015
RF_DAILY = RF_ANNUAL / 252.0


def series(mu, sigma=0.01, seed=0):
    return pd.Series(np.random.RandomState(seed).normal(mu, sigma, N), index=IDX)


@pytest.fixture(scope="module")
def r():
    return series(0.0004, seed=1)


@pytest.fixture(scope="module")
def noise_and_bench():
    """Twenty strategies of pure noise and a benchmark, all from one generator."""
    rs = np.random.RandomState(7)
    noise = pd.DataFrame({f"v{i}": rs.normal(0.0003, 0.01, N) for i in range(20)}, index=IDX)
    bench = pd.Series(rs.normal(0.0003, 0.01, N), index=IDX)
    return noise, bench


@pytest.fixture(scope="module")
def strong():
    return series(0.0016, seed=3)


@pytest.fixture(scope="module")
def weak():
    return series(-0.0010, seed=4)


@pytest.fixture(scope="module")
def flat():
    return series(0.0002, seed=5)


# --- Sharpe basics ---------------------------------------------------------------------
def test_annualised_sharpe_is_in_a_sane_range(r):
    assert 0.2 < sl.sharpe(r) < 1.2


def test_annualised_is_per_period_times_root_252(r):
    assert abs(sl.sharpe(r, annualised=False) * np.sqrt(252) - sl.sharpe(r)) < 1e-9


def test_sharpe_of_a_constant_series_is_nan():
    assert np.isnan(sl.sharpe(pd.Series([0.01] * 50)))


# --- noise produces impressive-looking winners -----------------------------------------
def test_best_of_twenty_noise_strategies_looks_good(noise_and_bench):
    noise, _ = noise_and_bench
    assert max(sl.sharpe(noise[c]) for c in noise) > 0.8


@pytest.fixture(scope="module")
def noise_spa(noise_and_bench):
    noise, bench = noise_and_bench
    return sl.spa_test(bench, noise, reps=250)


def test_spa_does_not_crown_a_noise_winner(noise_spa):
    assert noise_spa["consistent"] > 0.10


def test_spa_reports_the_candidate_count_it_corrected_for(noise_spa):
    assert noise_spa["n_candidates"] == 20


# --- sign convention -------------------------------------------------------------------
def test_spa_detects_a_genuinely_superior_candidate(flat, strong):
    assert sl.spa_test(flat, pd.DataFrame({"strong": strong}), reps=250)["consistent"] < 0.10


def test_spa_never_crowns_an_inferior_candidate(flat, weak):
    assert sl.spa_test(flat, pd.DataFrame({"weak": weak}), reps=250)["consistent"] > 0.10


@pytest.fixture(scope="module")
def stepm_names(flat, strong, weak):
    return sl.superior_models(flat, pd.DataFrame({"strong": strong, "weak": weak}), reps=250)


def test_stepm_names_the_superior_model(stepm_names):
    assert "strong" in stepm_names


def test_stepm_excludes_the_inferior_model(stepm_names):
    assert "weak" not in stepm_names


# --- Model Confidence Set --------------------------------------------------------------
@pytest.fixture(scope="module")
def mcs_three(flat, strong, weak):
    return sl.model_confidence_set(
        pd.DataFrame({"strong": strong, "flat": flat, "weak": weak}), reps=250)


def test_mcs_keeps_the_best_model(mcs_three):
    assert "strong" in mcs_three["included"]


def test_mcs_drops_a_dominated_model(mcs_three):
    assert "weak" in mcs_three["excluded"]


@pytest.fixture(scope="module")
def tied_pair():
    return series(0.0006, seed=11), series(0.0006, seed=12)


def test_mcs_keeps_both_of_two_tied_strategies(tied_pair):
    a, b = tied_pair
    tied = sl.model_confidence_set(pd.DataFrame({"a": a, "b": b}), reps=250)
    assert len(tied["included"]) == 2


def test_mcs_includes_a_model_whose_pvalue_equals_size():
    # Close means, so the elimination p-values fall strictly between 0 and 1.
    models = pd.DataFrame({"a": series(0.0008, seed=21), "b": series(0.0005, seed=22),
                           "c": series(0.0002, seed=23)})
    pvalues = sl.model_confidence_set(models, reps=250)["pvalues"]
    name, p = next((k, v) for k, v in pvalues.items() if 0.0 < v < 1.0)
    at_p = sl.model_confidence_set(models, size=p, reps=250)
    assert at_p["pvalues"][name] == p
    assert name in at_p["included"] and name not in at_p["excluded"]


# --- confidence intervals --------------------------------------------------------------
@pytest.fixture(scope="module")
def r_ci(r):
    return sl.sharpe_ci(r, reps=300)


def test_ci_brackets_the_point_estimate(r_ci):
    point, lo, hi = r_ci
    assert lo < point < hi


def test_ci_on_ten_years_of_daily_data_is_wide(r_ci):
    _, lo, hi = r_ci
    assert hi - lo > 0.5


def test_ci_of_a_zero_edge_series_contains_zero():
    _, lo, hi = sl.sharpe_ci(series(0.0, seed=9), reps=300)
    assert lo < 0 < hi


def test_bootstrap_width_agrees_with_the_normal_approximation(r, r_ci):
    # Lo (2002), for independent normal returns: se = sqrt((1 + s^2 / 2) / n), s per period.
    _, lo, hi = r_ci
    s = sl.sharpe(r, annualised=False)
    se = np.sqrt((1 + s ** 2 / 2) / len(r)) * np.sqrt(252)
    assert abs(2 * 1.96 * se - (hi - lo)) < 0.6


# --- deflating for the size of the search ----------------------------------------------
@pytest.fixture(scope="module")
def dsr_5_and_500(r, noise_and_bench):
    noise, _ = noise_and_bench
    sh = [sl.sharpe(noise[c]) for c in noise]
    return (sl.deflated_sharpe(r, n_trials=5, all_trial_sharpes=sh),
            sl.deflated_sharpe(r, n_trials=500, all_trial_sharpes=sh))


def test_dsr_falls_as_the_trial_count_rises(dsr_5_and_500):
    d5, d500 = dsr_5_and_500
    assert d500 < d5


def test_dsr_is_a_probability(dsr_5_and_500):
    assert all(0.0 <= d <= 1.0 for d in dsr_5_and_500)


def test_expected_max_sharpe_rises_with_trials():
    assert sl.expected_max_sharpe(100, 0.01) > sl.expected_max_sharpe(5, 0.01)


def test_expected_max_sharpe_is_zero_for_one_trial():
    assert sl.expected_max_sharpe(1, 0.01) == 0.0


def test_dsr_demands_a_variance_estimate(r):
    with pytest.raises(ValueError):
        sl.deflated_sharpe(r, n_trials=10)


def test_zero_variance_series_is_refused_and_named():
    # Without the guard a constant column gets a Sharpe near -6e15, and in a table of many
    # candidates that is just the biggest cell.
    panel = pd.DataFrame({"live": [0.01, -0.02, 0.03] * 10, "flat": [0.0] * 30})
    with pytest.raises(ValueError, match="flat"):
        sl.sharpe_losses(panel)


def test_dsr_refuses_a_single_trial_sharpe_and_says_why(r):
    with pytest.raises(ValueError, match=">= 2"):
        sl.deflated_sharpe(r, n_trials=4, all_trial_sharpes=[0.5])


# --- PSR -------------------------------------------------------------------------------
def test_psr_is_high_for_a_strong_series(strong):
    assert sl.probabilistic_sharpe(strong, benchmark_sr=0.0) > 0.95


def test_psr_is_low_for_a_negative_series(weak):
    assert sl.probabilistic_sharpe(weak, benchmark_sr=0.0) < 0.05


def test_psr_falls_as_the_benchmark_rises(r):
    assert sl.probabilistic_sharpe(r, 2.0) < sl.probabilistic_sharpe(r, 0.0)


# --- criterion: the loss function is the hypothesis ------------------------------------
@pytest.fixture(scope="module")
def panel():
    """hi_ret earns more per day at five times the vol: it wins on mean return and loses
    on Sharpe. A test that cannot tell the two apart is answering the wrong question."""
    rng = np.random.default_rng(11)
    n = 3000
    idx = pd.date_range("2010-01-01", periods=n, freq="B")
    hi_ret = pd.Series(rng.normal(0.00060, 0.0200, n), index=idx, name="hi_ret")
    hi_shp = pd.Series(rng.normal(0.00045, 0.0040, n), index=idx, name="hi_shp")
    noise = pd.DataFrame({"n%d" % i: rng.normal(0.0, 0.004, n) for i in range(3)}, index=idx)
    a = pd.Series(rng.normal(0.0006, 0.010, n), index=idx)
    b = pd.Series(rng.normal(0.0002, 0.010, n), index=idx)
    return dict(idx=idx, n=n, hi_ret=hi_ret, hi_shp=hi_shp, noise=noise, a=a, b=b,
                both=pd.concat([hi_ret, hi_shp], axis=1))


def test_criterion_fixture_inverts_mean_and_sharpe(panel):
    hi_ret, hi_shp = panel["hi_ret"], panel["hi_shp"]
    assert hi_ret.mean() > hi_shp.mean()
    assert sl.sharpe(hi_ret) < sl.sharpe(hi_shp)


@pytest.mark.parametrize("rf", [0.0, 0.02], ids=["no_rf", "with_rf"])
def test_sharpe_losses_reproduce_the_sharpe(panel, rf):
    both = panel["both"]
    losses = sl.sharpe_losses(both, risk_free=rf)
    for c in both.columns:
        got = float((-losses[c]).mean() * np.sqrt(252))
        assert abs(got - sl.sharpe(both[c], risk_free=rf)) < 1e-12


@pytest.fixture(scope="module")
def mcs_by_criterion(panel):
    return {c: sl.model_confidence_set(panel["both"], size=0.10, reps=3000, seed=42,
                                       criterion=c) for c in ("mean", "sharpe")}


def test_mean_criterion_keeps_the_higher_mean_series(mcs_by_criterion):
    assert "hi_ret" in mcs_by_criterion["mean"]["included"]


def test_sharpe_criterion_keeps_the_higher_sharpe_series(mcs_by_criterion):
    assert "hi_shp" in mcs_by_criterion["sharpe"]["included"]


def test_the_two_criteria_reach_different_sets(mcs_by_criterion):
    assert (sorted(mcs_by_criterion["mean"]["included"])
            != sorted(mcs_by_criterion["sharpe"]["included"]))


def test_mcs_records_which_criterion_ran(mcs_by_criterion):
    assert mcs_by_criterion["mean"]["criterion"] == "mean"
    assert mcs_by_criterion["sharpe"]["criterion"] == "sharpe"


@pytest.fixture(scope="module")
def spa_by_criterion(panel):
    cands = pd.concat([panel["noise"], panel["hi_shp"]], axis=1)
    return {c: sl.spa_test(panel["hi_ret"], cands, reps=3000, seed=42, criterion=c)
            for c in ("mean", "sharpe")}


def test_spa_on_mean_does_not_reject(spa_by_criterion):
    assert spa_by_criterion["mean"]["consistent"] > 0.10


def test_spa_on_sharpe_does_reject(spa_by_criterion):
    assert spa_by_criterion["sharpe"]["consistent"] < 0.05


def test_spa_records_its_criterion(spa_by_criterion):
    assert spa_by_criterion["sharpe"]["criterion"] == "sharpe"


def test_unknown_criterion_raises(panel):
    with pytest.raises(ValueError):
        sl.model_confidence_set(panel["both"], criterion="sortino")


# --- risk-free: excess-of-zero is not a Sharpe -----------------------------------------
@pytest.fixture(scope="module")
def rf_pair(panel):
    """Two series with the same Sharpe over cash and very different vol. The draw is
    standardised so sampling noise cannot blur the point."""
    def exact(sd, sharpe_daily, seed):
        z = np.random.default_rng(seed).normal(0.0, 1.0, panel["n"])
        z = (z - z.mean()) / z.std(ddof=1)
        return pd.Series(RF_DAILY + sd * (z + sharpe_daily), index=panel["idx"])

    return exact(0.0030, 0.05, 21), exact(0.0250, 0.05, 22)


def gaps(rf_pair):
    lo, hi = rf_pair
    return (sl.sharpe(lo), sl.sharpe(hi),
            sl.sharpe(lo, risk_free=RF_ANNUAL), sl.sharpe(hi, risk_free=RF_ANNUAL))


def test_rf_fixture_has_equal_sharpe_over_cash(rf_pair):
    _, _, lo, hi = gaps(rf_pair)
    assert abs(lo - hi) < 1e-9


def test_excess_of_zero_inflates_low_vol_more(rf_pair):
    lo0, hi0, lo, hi = gaps(rf_pair)
    assert lo0 - lo > hi0 - hi > 0


def test_excess_of_zero_manufactures_a_gap(rf_pair):
    lo0, hi0, lo, hi = gaps(rf_pair)
    assert abs(lo0 - hi0) > 0.20 and abs(lo - hi) < 1e-9


def test_manufactured_gap_matches_the_closed_form(rf_pair):
    lo0, hi0, _, _ = gaps(rf_pair)
    predicted = RF_ANNUAL * (1 / 0.0030 - 1 / 0.0250) / np.sqrt(252)
    assert abs((lo0 - hi0) - predicted) < 1e-6


def test_sharpe_still_defaults_to_excess_of_zero(rf_pair):
    lowvol, _ = rf_pair
    assert sl.sharpe(lowvol) == sl.sharpe(lowvol, risk_free=0.0)


def test_rf_series_matches_the_equivalent_scalar(panel, rf_pair):
    lowvol, _ = rf_pair
    flat_rf = pd.Series(RF_DAILY, index=panel["idx"])
    assert abs(sl.sharpe(lowvol, risk_free=flat_rf)
               - sl.sharpe(lowvol, risk_free=RF_ANNUAL)) < 1e-12


def test_rf_series_that_does_not_cover_the_window_raises(panel, rf_pair):
    lowvol, _ = rf_pair
    with pytest.raises(ValueError):
        sl.sharpe(lowvol, risk_free=pd.Series(RF_DAILY, index=panel["idx"]).iloc[:-5])


# --- Monte Carlo error on a bootstrap p-value ------------------------------------------
def test_mc_stderr_at_a_thousand_reps():
    assert abs(sl.mc_stderr(0.10, 1000) - 0.00949) < 5e-4


def test_mc_stderr_falls_as_root_reps():
    assert abs(sl.mc_stderr(0.10, 1000) / sl.mc_stderr(0.10, 20000) - np.sqrt(20.0)) < 1e-6


def test_a_small_gap_is_under_two_mc_sigma():
    assert abs(0.06 - 0.05) / sl.mc_stderr(0.05, 1000) < 2.0


# --- block_bootstrap_stat --------------------------------------------------------------
@pytest.fixture(scope="module")
def ab_panel(panel):
    return np.column_stack([panel["a"].values, panel["b"].values])


@pytest.fixture(scope="module")
def boot(ab_panel):
    return sl.block_bootstrap_stat(lambda x: float(x[:, 0].mean() - x[:, 1].mean()),
                                   ab_panel, reps=500, block_size=10, seed=42)


def test_bootstrap_point_is_the_unresampled_statistic(panel, boot):
    assert abs(boot["point"] - (panel["a"].mean() - panel["b"].mean())) < 1e-15


def test_bootstrap_interval_brackets_the_point(boot):
    assert boot["lo"] < boot["point"] < boot["hi"]


def test_prob_le_zero_is_a_probability(boot):
    assert 0.0 <= boot["prob_le_zero"] <= 1.0


def test_identically_zero_statistic_has_prob_le_zero_one(ab_panel):
    zero = sl.block_bootstrap_stat(lambda x: float(x[:, 0].mean() - x[:, 0].mean()),
                                   ab_panel, reps=200, block_size=10, seed=42)
    assert zero["prob_le_zero"] == 1.0


# --- studentization: studentize=False keeps the raw statistic --------------------------
# The expected numbers below were recorded from the unstudentized test and must not move.
KW = dict(reps=500, block_size=10, seed=42)
KW2 = dict(reps=300, block_size=5, seed=7)


@pytest.fixture(scope="module")
def raw_case():
    rng = np.random.default_rng(20261208)
    n = 600
    idx = pd.bdate_range("2020-01-01", periods=n)
    bench = pd.Series(rng.normal(0.0002, 0.010, n), index=idx, name="bench")
    cands = pd.DataFrame({
        "tight_good": rng.normal(0.0012, 0.002, n),
        "wide_noise1": rng.normal(0.0002, 0.020, n),
        "wide_noise2": rng.normal(0.0003, 0.025, n),
        "mid_flat": rng.normal(0.0002, 0.008, n),
        "mid_bad": rng.normal(-0.0005, 0.010, n),
        "tight_flat": rng.normal(0.0002, 0.003, n),
    }, index=idx)
    return bench, cands


@pytest.fixture(scope="module")
def raw_case_2():
    rng = np.random.default_rng(99)
    n = 400
    idx = pd.bdate_range("2019-01-01", periods=n)
    bench = pd.Series(rng.normal(0.0003, 0.01, n), index=idx)
    cands = pd.DataFrame({"a": rng.normal(0.0006, 0.012, n), "b": rng.normal(0.0005, 0.009, n),
                          "c": rng.normal(0.0, 0.015, n)}, index=idx)
    return bench, cands


def test_studentize_changes_nothing_when_off(raw_case_2):
    from arch.bootstrap import SPA

    bench, cands = raw_case_2
    ref = SPA(-bench.values, -cands.values, studentize=False, **KW2)
    ref.compute()
    got = sl.spa_test(bench, cands, studentize=False, **KW2)
    assert got["pvalues"] == {k: float(v) for k, v in ref.pvalues.items()}


@pytest.mark.parametrize("criterion,expected", [
    ("mean", {"lower": 0.254, "consistent": 0.254, "upper": 0.258}),
    ("sharpe", {"lower": 0.0, "consistent": 0.0, "upper": 0.0}),
])
def test_unstudentized_spa_pvalues_are_pinned(raw_case, criterion, expected):
    got = sl.spa_test(*raw_case, criterion=criterion, studentize=False, **KW)
    assert got["pvalues"] == expected


@pytest.mark.parametrize("criterion,expected", [("mean", []), ("sharpe", ["tight_good"])])
def test_unstudentized_stepm_names_are_pinned(raw_case, criterion, expected):
    assert sl.superior_models(*raw_case, criterion=criterion, studentize=False,
                              **KW) == expected


@pytest.mark.parametrize("criterion,expected", [
    ("mean", {"lower": 0.23, "consistent": 0.23, "upper": 0.23}),
    ("sharpe", {"lower": 0.24, "consistent": 0.24333333333333335,
                "upper": 0.24333333333333335}),
])
def test_unstudentized_spa_pvalues_are_pinned_second_case(raw_case_2, criterion, expected):
    got = sl.spa_test(*raw_case_2, criterion=criterion, studentize=False, **KW2)
    assert got["pvalues"] == expected


def test_studentizing_changes_the_pvalue(raw_case_2):
    assert sl.spa_test(*raw_case_2, criterion="mean", **KW2)["consistent"] != 0.23


# Recorded from the same test run on arch 8, where the scaling here is the only scaling. A
# different number means arch is studentizing a second time.
@pytest.mark.parametrize("criterion,expected", [("mean", 0.25), ("sharpe", 0.26)])
def test_studentized_spa_pvalues_are_pinned(raw_case_2, criterion, expected):
    got = sl.spa_test(*raw_case_2, criterion=criterion, **KW2)
    assert got["pvalues"] == {"lower": expected, "consistent": expected, "upper": expected}


# --- studentization: what the result says ----------------------------------------------
OLD_KEYS = {"pvalues", "consistent", "criterion", "reps", "block_size", "seed",
            "n_candidates", "n_obs", "verdict"}


@pytest.fixture(scope="module")
def studentized_pair(raw_case_2):
    return (sl.spa_test(*raw_case_2, **KW2),
            sl.spa_test(*raw_case_2, studentize=False, **KW2))


def test_every_earlier_result_key_is_kept(studentized_pair):
    on, off = studentized_pair
    assert OLD_KEYS <= set(on) and OLD_KEYS <= set(off)


def test_studentize_is_the_default_and_the_result_says_so(studentized_pair):
    on, _ = studentized_pair
    assert on["studentize"] is True
    assert "studentized" in on["statistic"]
    assert on["max_t"] is not None


def test_unstudentized_result_says_so(studentized_pair):
    _, off = studentized_pair
    assert off["studentize"] is False
    assert "unstudentized" in off["statistic"]
    assert off["max_t"] is None


def test_long_run_sd_matches_arch():
    from arch.bootstrap import SPA

    rr = np.random.default_rng(5)
    bench, models = rr.normal(0, 0.01, 300), rr.normal(0, 0.03, (300, 4))
    ref = SPA(bench, models, block_size=10, seed=1)
    ref._compute_variance()
    np.testing.assert_allclose(sl._sb_long_run_sd(bench[:, None] - models, 10),
                               np.sqrt(ref._loss_diff_var), rtol=1e-12, atol=0)


# --- studentization: one quiet winner among loud noise ---------------------------------
@pytest.fixture(scope="module")
def mixed_case():
    rng = np.random.default_rng(31)
    n = 1000
    idx = pd.bdate_range("2018-01-01", periods=n)
    bench = pd.Series(rng.normal(0.0, 0.001, n), index=idx)
    noisy = pd.DataFrame({"n%02d" % i: rng.normal(0.0, 0.03, n) for i in range(20)}, index=idx)
    mixed = noisy.assign(winner=rng.normal(0.0008, 0.001, n))
    inferior = noisy.assign(loser=rng.normal(-0.0008, 0.001, n))
    return dict(bench=bench, noisy=noisy, mixed=mixed, inferior=inferior)


@pytest.fixture(scope="module")
def mixed_studentized(mixed_case):
    return sl.spa_test(mixed_case["bench"], mixed_case["mixed"], reps=1000, seed=1)


def test_studentized_p_is_small_for_the_quiet_winner(mixed_studentized):
    assert mixed_studentized["consistent"] < 0.01


def test_unstudentized_p_is_large_because_noise_dominates(mixed_case):
    raw = sl.spa_test(mixed_case["bench"], mixed_case["mixed"], reps=1000, seed=1,
                      studentize=False)
    assert raw["consistent"] > 0.10


def test_max_studentized_statistic_is_large(mixed_studentized):
    assert mixed_studentized["max_t"] > 5


def test_studentized_stepm_names_only_the_winner(mixed_case):
    assert sl.superior_models(mixed_case["bench"], mixed_case["mixed"], reps=1000,
                              seed=1) == ["winner"]


def test_unstudentized_stepm_misses_the_winner(mixed_case):
    assert sl.superior_models(mixed_case["bench"], mixed_case["mixed"], reps=1000, seed=1,
                              studentize=False) == []


def test_studentized_stepm_never_names_an_inferior_candidate(mixed_case):
    assert "loser" not in sl.superior_models(mixed_case["bench"], mixed_case["inferior"],
                                             reps=1000, seed=1)


# --- StepM that takes a second step and ends with every candidate named -------------------
@pytest.fixture(scope="module")
def all_superior():
    rng = np.random.default_rng(18)
    n = 750
    idx = pd.bdate_range("2019-01-01", periods=n)
    bench = pd.Series(rng.normal(0.0, 0.01, n), index=idx)
    mus = {"a": 0.0040, "b": 0.0035, "c": 0.0015, "d": 0.0012}
    cands = pd.DataFrame({k: rng.normal(mu, 0.01, n) for k, mu in mus.items()}, index=idx)
    return bench, cands


@pytest.mark.parametrize("studentize", [True, False])
def test_stepm_names_every_candidate_over_more_than_one_step(all_superior, studentize):
    from arch.bootstrap import SPA

    bench, cands = all_superior
    # Make sure the fixture still needs a second step: one pass must leave someone out.
    if studentize:
        both = sl._losses(pd.concat([bench.rename("__bench__"), cands], axis=1))
        b_arg, c_arg, _ = sl._studentized_inputs(both, 10)
    else:
        b_arg, c_arg = -bench, -cands
    first = SPA(b_arg, c_arg.values, reps=500, block_size=10, seed=42, studentize=False)
    first.compute()
    assert 0 < len(first.better_models(0.05)) < 4

    got = sl.superior_models(bench, cands, reps=500, studentize=studentize)
    assert got == ["a", "b", "c", "d"]


# arch warns that a candidate equal to the benchmark has no variance; that is the case here.
@pytest.mark.filterwarnings("ignore:The loss differential has a variance of 0:RuntimeWarning")
def test_candidate_identical_to_benchmark_is_not_crowned(mixed_case):
    bench = mixed_case["bench"]
    dup = pd.DataFrame({"copy": bench, "n00": mixed_case["noisy"]["n00"]})
    got = sl.spa_test(bench, dup, reps=300, seed=2)
    assert np.isfinite(got["consistent"]) and got["consistent"] > 0.10


# --- studentization: size on all-noise panels ------------------------------------------
@pytest.fixture(scope="module")
def noise_pvalues():
    ps = []
    scales = [0.002, 0.005, 0.01, 0.02, 0.03, 0.03]
    for seed in range(60):
        g = np.random.default_rng(1000 + seed)
        m = 300
        bench = pd.Series(g.normal(0, 0.002, m))
        cands = pd.DataFrame({"n%d" % i: g.normal(0, sc, m) for i, sc in enumerate(scales)})
        ps.append(sl.spa_test(bench, cands, reps=300, block_size=10, seed=seed)["consistent"])
    return np.array(ps)


def test_noise_share_below_five_percent_is_not_inflated(noise_pvalues):
    assert (noise_pvalues < 0.05).mean() <= 0.15


def test_noise_share_below_ten_percent_is_not_inflated(noise_pvalues):
    assert (noise_pvalues < 0.10).mean() <= 0.22


def test_noise_mean_pvalue_is_central(noise_pvalues):
    assert 0.35 < noise_pvalues.mean() < 0.65
