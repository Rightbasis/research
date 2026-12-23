"""Multiple-testing and confidence tools for return series.

A Sharpe ratio has a wide error bar, and the best of many variants looks good by luck.
These functions put numbers on both:

  * sharpe_ci gives a block-bootstrap interval for one Sharpe.
  * spa_test asks whether the best of everything tried beats the benchmark.
  * superior_models names the candidates that do.
  * model_confidence_set keeps every strategy that cannot be told apart from the best.
  * deflated_sharpe marks a Sharpe down for the size of the search.

Conventions:

  * Give these functions RETURNS (higher is better). arch's tests expect LOSSES (lower is
    better), and the sign is flipped here so a caller cannot get it backwards.
  * Sharpe maths is done per period. Sharpe ratios going in or out are annualised unless a
    docstring says otherwise.
  * The pass bar belongs to the caller and is written before the run. The verdict text of
    spa_test reads its p-value at 0.10; your own bar replaces it.

References: Bailey & Lopez de Prado, "The Deflated Sharpe Ratio" (2014); Hansen, "A Test
for Superior Predictive Ability" (2005); Hansen, Lunde & Nason, "The Model Confidence Set"
(2011). The multiple-comparison procedures come from the `arch` package.
"""

import numpy as np
import pandas as pd
from scipy import stats as _st

EULER = 0.5772156649015329
TRADING_DAYS = 252

# A constant return series has std() == 3.5e-18, not 0.0: floating-point residue, not zero.
# Testing `std == 0` therefore misses it, and mean/std comes back as ~2.9e15: a Sharpe of
# three quadrillion that no downstream check would question. Compare against a tolerance.
_EPS = 1e-12


# --------------------------------------------------------------------------------------
# basics
# --------------------------------------------------------------------------------------
def excess(returns, risk_free=0.0, periods_per_year=TRADING_DAYS):
    """Returns minus the risk-free rate, per period.

    `returns` holds one return per period. `risk_free` is either
      * a scalar ANNUAL rate (0.015 means 1.5% a year), divided by periods_per_year here, or
      * a Series per period in the same units as `returns` (say, a daily Treasury bill
        return), matched on the index. A missing date raises ValueError.

    Returns a Series. Use it before a function here that takes no `risk_free`.

    Limit of a scalar: cash paid close to nothing in some years and over 5% in others, and one
    flat rate smears that across the window. A realised cash series is better.
    """
    r = pd.Series(returns).astype(float)
    if isinstance(risk_free, (pd.Series, pd.DataFrame, np.ndarray, list)):
        rf = pd.Series(risk_free).astype(float).reindex(r.index)
        if rf.isna().any():
            raise ValueError("risk_free series does not cover the return index "
                             "(%d gaps)" % int(rf.isna().sum()))
        return r - rf
    return r - float(risk_free) / periods_per_year


def sharpe(returns, periods_per_year=TRADING_DAYS, annualised=True, risk_free=0.0):
    """Sharpe ratio of `returns` in excess of `risk_free` (given as for excess()).

    Returns a float, annualised unless annualised=False. NaN for fewer than 2 returns or a
    constant series.

    READ THE DEFAULT. `risk_free=0.0` is excess-of-ZERO: a return-to-volatility ratio, not a
    Sharpe ratio against cash. The difference matters when the series being compared run at
    different volatilities, because the omitted cash drag is larger (in Sharpe units) for
    the quieter one, so excess-of-zero flatters low-volatility series. Pass `risk_free`,
    ideally the realised cash series, whenever you compare such series.

    Limit: this is a point estimate with a wide error bar. See sharpe_ci.
    """
    r = excess(pd.Series(returns).dropna(), risk_free, periods_per_year).dropna()
    if len(r) < 2 or r.std() < _EPS:
        return np.nan
    s = r.mean() / r.std()
    return s * np.sqrt(periods_per_year) if annualised else s


def sharpe_ci(returns, periods_per_year=TRADING_DAYS, reps=1000, block_size=None,
              alpha=0.05, seed=42):
    """Block-bootstrap confidence interval for the annualised Sharpe.

    `returns` holds one return per period, in time order. `reps` is the number of resamples,
    `block_size` their mean block length in periods, `alpha` 0.05 gives a 95% interval.

    Uses the STATIONARY bootstrap: daily returns are autocorrelated and their volatility
    clusters, so a bootstrap of single days would break up the dependence that makes a Sharpe
    uncertain and can give an interval that is too narrow.

    Returns (point, low, high), all NaN for fewer than 30 returns. The Sharpe is over zero;
    pass excess(...) for a Sharpe over cash.

    Limit: the interval is for one series. Whether two series on the same days differ is a
    question about their difference, and overlapping intervals do not answer it. Put the
    difference through block_bootstrap_stat.
    """
    from arch.bootstrap import StationaryBootstrap
    r = pd.Series(returns).dropna()
    if len(r) < 30:
        return (np.nan, np.nan, np.nan)
    if block_size is None:
        # n^(1/3) is a common rule of thumb for the block length.
        block_size = max(2, int(round(len(r) ** (1 / 3))))
    bs = StationaryBootstrap(block_size, r.values, seed=seed)

    def _f(x):
        x = np.asarray(x).ravel()
        sd = x.std(ddof=1)
        return np.array([x.mean() / sd * np.sqrt(periods_per_year) if sd > _EPS else 0.0])

    ci = bs.conf_int(_f, reps=reps, method="basic", size=1 - alpha)
    return (sharpe(r, periods_per_year), float(ci[0, 0]), float(ci[1, 0]))


# --------------------------------------------------------------------------------------
# multiple testing across a search
# --------------------------------------------------------------------------------------
def _losses(returns_df):
    """arch's comparison tests are written on losses (lower = better). Returns invert."""
    return -pd.DataFrame(returns_df).dropna()


CRITERIA = ("mean", "sharpe")


def sharpe_losses(returns_df, risk_free=0.0, periods_per_year=TRADING_DAYS):
    """Per-period losses whose MEAN is the negative annualised Sharpe, up to sqrt(periods_per_year).

    `returns_df` has one column per strategy; rows with a gap are dropped. Returns a DataFrame
    of the same columns. A constant column raises ValueError. You rarely call this yourself:
    spa_test, superior_models and model_confidence_set use it for criterion="sharpe".

    Why: arch's SPA, MCS and StepM rank models by expected loss. With loss = -return they
    compare mean return, which answers the wrong question when the hypothesis is about
    Sharpe. The two can rank the same series in opposite order.

    The fix is a scale, not a new procedure. For series i,

        loss_i(t) = -(r_i(t) - rf(t)) / sd_i        sd_i = sample std of the excess series

    so mean(-loss_i) * sqrt(periods_per_year) is exactly the annualised Sharpe of series i.

    Limit: sd_i is estimated once on the full sample and held fixed inside the bootstrap, so
    the p-values price the uncertainty in the mean and not in the scale. This is mildly
    anti-conservative.
    """
    df = pd.DataFrame(returns_df).dropna()
    ex = df.apply(lambda c: excess(c, risk_free, periods_per_year))
    sd = ex.std(ddof=1)
    if (sd < _EPS).any():
        bad = list(sd.index[sd < _EPS])
        raise ValueError("zero-variance series cannot be Sharpe-scaled: %s" % bad)
    return -(ex / sd)


def _criterion_losses(returns_df, criterion, risk_free, periods_per_year=TRADING_DAYS):
    """Dispatch to the loss function the CALLER named. No silent default of substance."""
    if criterion not in CRITERIA:
        raise ValueError("criterion must be one of %r, got %r" % (CRITERIA, criterion))
    if criterion == "mean":
        if not np.isscalar(risk_free) or float(risk_free) != 0.0:
            # Cash comes off every series alike and cancels in the differences, so it changes
            # no result here. It is applied so that both criteria are fed excess returns.
            return _losses(pd.DataFrame(returns_df).apply(
                lambda c: excess(c, risk_free, periods_per_year)))
        return _losses(returns_df)
    return sharpe_losses(returns_df, risk_free=risk_free,
                         periods_per_year=periods_per_year)


# --------------------------------------------------------------------------------------
# studentization
# --------------------------------------------------------------------------------------
# Hansen's (2005) statistic is max_k sqrt(n)*dbar_k/omega_k, with omega_k held at its
# full-sample value in every bootstrap replicate. arch's own `studentize` does something
# else: it re-estimates the scale inside every replicate, which is a different test. So the
# scaling is done here, and SPA and StepM are ALWAYS called with
# studentize=False (their default is True). arch is required at 9 or later, because in
# earlier releases the flag only changed a label and StepM could crash once every candidate
# had been named.
#
# Each candidate's loss differential is divided by omega_k (its stationary-bootstrap
# long-run sd, the estimator arch uses for its relevance threshold), and arch gets a zero
# benchmark against the negated scaled differentials. arch then maximizes dbar_k/omega_k
# (sqrt(n) is common to all and changes neither the max nor the p-value), and its threshold
# becomes -sqrt(2 log log n / n), as in Hansen's mu_c, because each scaled series has unit
# long-run variance.

def _sb_long_run_sd(d, block_size):
    """Long-run sd of each column of `d` (T x k) under the stationary bootstrap.

    Same estimator as arch's kernel variance for this bootstrap: the sample variance
    plus 2 * sum_i kappa_i * autocovariance_i with Politis-Romano kernel weights
    kappa_i = (1 - i/T)(1-p)^i + (i/T)(1-p)^(T-i), p = 1/block_size. Returns a length-k array.
    """
    d = np.asarray(d, dtype=float)
    t = d.shape[0]
    dm = d - d.mean(axis=0)
    p = 1.0 / block_size
    var = np.sum(dm ** 2, axis=0) / t
    for i in range(1, t):
        kappa = ((1.0 - i / t) * ((1 - p) ** i)) + ((i / t) * ((1 - p) ** (t - i)))
        var = var + 2 * kappa * np.sum(dm[: t - i] * dm[i:], axis=0) / t
    return np.sqrt(np.maximum(var, 0.0))


def _studentized_inputs(both, block_size):
    """From aligned losses (column "__bench__" + candidates) build arch inputs whose loss
    differential is the STUDENTIZED one: returns (zero benchmark array, candidate DataFrame,
    omega Series) with  bench_arg - cand_arg == (bench_loss - cand_loss) / omega_k.

    A candidate whose differential is constant (omega ~ 0) is floored at _EPS rather than
    divided by zero: a constant zero differential stays ~0 (never superior); a constant
    nonzero one becomes an enormous t, which is the correct limit.
    """
    bench = both["__bench__"]
    cand = both.drop(columns=["__bench__"])
    d = cand.rsub(bench, axis=0)                     # bench_loss - cand_loss, T x k
    omega = pd.Series(np.maximum(_sb_long_run_sd(d.values, block_size), _EPS),
                      index=cand.columns)
    scaled = d / omega
    return np.zeros(len(d)), -scaled, omega


def spa_test(benchmark_returns, candidate_returns, reps=1000, block_size=10, seed=42,
             criterion="mean", risk_free=0.0, periods_per_year=TRADING_DAYS,
             studentize=True):
    """Hansen's Superior Predictive Ability test: does the best of all tried beat the benchmark?

    H0: NO candidate beats the benchmark once you account for having looked at all of them.

    `benchmark_returns` is one series and `candidate_returns` has one column per variant, both
    per period and indexed by date; rows with a gap are dropped. Feed it every variant that was
    tried, not just the survivor. `reps` is the number of bootstrap draws, `block_size` their
    mean block length in periods, `seed` fixes the draws. `risk_free` is given as for excess(),
    and `periods_per_year` (252 for daily data) turns an annual rate into a per-period one; both
    matter only for criterion="sharpe".

    `studentize` (default True) divides each candidate's mean loss differential by omega_k,
    its stationary-bootstrap long-run sd (`block_size` sets the kernel), and applies the same
    fixed omega_k to every bootstrap replicate, as Hansen (2005) does. With
    studentize=False the raw mean differential is tested, and the most volatile candidate
    tends to dominate. The two differ most when candidates differ in volatility.

    `criterion` NAMES WHAT "BEATS" MEANS:
      "mean"   loss = -excess return  -> superiority in mean return (the default)
      "sharpe" loss = -excess/sd      -> superiority in Sharpe, via sharpe_losses()
    A hypothesis about Sharpe tested at criterion="mean" gets a well-formed p-value for the
    wrong question. The choice is echoed in the result so a record shows which one ran.

    Returns a dict: pvalues (lower is the most liberal, consistent the one to quote, upper the
    most conservative), consistent, verdict, max_t (the largest studentized statistic, None
    when studentize=False), n_candidates, n_obs and the settings used. A consistent p-value
    above 0.10 means the data cannot tell the best variant from what a search this wide gets
    by luck.

    Limit: it corrects only for the columns you pass. Variants left out make the p-value too
    small.
    """
    from arch.bootstrap import SPA
    bench = pd.Series(benchmark_returns).dropna()
    cand = pd.DataFrame(candidate_returns).dropna()
    idx = bench.index.intersection(cand.index)
    bench, cand = bench.loc[idx], cand.loc[idx]
    # Scale benchmark and candidates TOGETHER so each column is divided by its own sd once,
    # on the same aligned rows. Scaling them in separate calls would be identical here but
    # is one refactor away from not being.
    both = _criterion_losses(pd.concat([bench.rename("__bench__"), cand], axis=1),
                             criterion, risk_free, periods_per_year)
    max_t = None
    if studentize:
        b_arg, c_arg, omega = _studentized_inputs(both, block_size)
        d_mean = (both["__bench__"].values[:, None]
                  - both.drop(columns=["__bench__"]).values).mean(axis=0)
        max_t = float(np.sqrt(len(idx)) * np.max(d_mean / omega.values))
        spa = SPA(b_arg, c_arg.values, reps=reps, block_size=block_size, seed=seed,
                  studentize=False)
    else:
        spa = SPA(both["__bench__"].values, both.drop(columns=["__bench__"]).values,
                  reps=reps, block_size=block_size, seed=seed, studentize=False)
    spa.compute()
    p = spa.pvalues
    return dict(pvalues={k: float(p[k]) for k in p.index},
                consistent=float(p["consistent"]),
                criterion=criterion, reps=int(reps), block_size=int(block_size),
                seed=int(seed),
                studentize=bool(studentize),
                statistic=("studentized max_k sqrt(n)*dbar_k/omega_k (Hansen 2005)"
                           if studentize else
                           "unstudentized max_k dbar_k (raw mean differential)"),
                max_t=max_t,
                n_candidates=cand.shape[1], n_obs=len(idx),
                verdict=("no candidate beats the benchmark once the search is priced in"
                         if float(p["consistent"]) > 0.10 else
                         "at least one candidate survives the multiple-testing correction"))


def superior_models(benchmark_returns, candidate_returns, size=0.05, reps=1000,
                    block_size=10, seed=42, criterion="mean", risk_free=0.0,
                    periods_per_year=TRADING_DAYS, studentize=True):
    """StepM (Romano and Wolf, 2005): which candidates beat the benchmark?

    spa_test says whether anything did; this names them. `size` is the chance you accept of
    naming even one candidate that is not really better (the family-wise error rate), a chance
    that grows with every candidate if you run separate t-tests instead.

    The other inputs are as in spa_test. When studentizing, omega_k is held fixed across
    replicates and across the steps of the stepdown.

    Returns a list of column names, which can be empty.

    Limit: an empty list does not show that nothing is better. A small edge or a short sample
    is often missed.
    """
    from arch.bootstrap import StepM
    bench = pd.Series(benchmark_returns).dropna()
    cand = pd.DataFrame(candidate_returns).dropna()
    idx = bench.index.intersection(cand.index)
    both = _criterion_losses(pd.concat([bench.loc[idx].rename("__bench__"),
                                        cand.loc[idx]], axis=1),
                             criterion, risk_free, periods_per_year)
    if studentize:
        b_arg, c_arg, _ = _studentized_inputs(both, block_size)
        sm = StepM(b_arg, c_arg, size=size, reps=reps, block_size=block_size, seed=seed,
                   studentize=False)
    else:
        sm = StepM(both["__bench__"].values, both.drop(columns=["__bench__"]),
                   size=size, reps=reps, block_size=block_size, seed=seed, studentize=False)
    sm.compute()
    return list(sm.superior_models)


def model_confidence_set(returns_df, size=0.05, reps=1000, block_size=10, seed=42,
                         criterion="mean", risk_free=0.0,
                         periods_per_year=TRADING_DAYS):
    """Model Confidence Set: the strategies that cannot be told apart from the best.

    Use it when there is no single benchmark. A candidate that only lands in the same set as
    the strategy you run now has not earned a switch.

    `returns_df` has one column per strategy, per period; rows with a gap are dropped. A
    strategy is included when its p-value is at least `size`. `reps`, `block_size`, `seed` and
    `risk_free` are as in spa_test.

    `criterion` NAMES WHAT "BEST" MEANS, as in spa_test. arch's MCS eliminates by EXPECTED
    LOSS, so criterion="mean" builds the set on mean return and criterion="sharpe" builds it
    on Sharpe. A pass bar stated on Sharpe is not met by the default.

    Returns dict(included, excluded, pvalues, criterion, size, reps, block_size, seed).

    Limit: membership is a Monte Carlo estimate. The p-values come from a block bootstrap, so
    a p near `size` can fall on either side with another seed. At reps=1000 the standard error
    on a p near 0.05 is about 0.007, so a p of 0.04 or 0.06 is less than two errors from the
    bar. `mc_stderr` sizes it, and reps needs to be large enough that the error is small
    against the gap to `size`. 20000 reps gets the error to about 0.0015.
    """
    from arch.bootstrap import MCS
    losses = _criterion_losses(returns_df, criterion, risk_free, periods_per_year)
    mcs = MCS(losses, size=size, reps=reps, block_size=block_size, seed=seed)
    mcs.compute()
    pvalues = {k: float(v) for k, v in mcs.pvalues.iloc[:, 0].items()}
    # Membership is decided here, not by arch, so the rule at p == size cannot shift with a
    # library release.
    return dict(included=sorted(k for k, p in pvalues.items() if p >= size),
                excluded=sorted(k for k, p in pvalues.items() if p < size),
                pvalues=pvalues,
                criterion=criterion, size=float(size), reps=int(reps),
                block_size=int(block_size), seed=int(seed))


def block_bootstrap_stat(func, data, reps=2000, block_size=10, seed=42, alpha=0.05):
    """Stationary-bootstrap spread of ANY statistic of one or more return series.

    `func(array)` takes an (n_obs, n_cols) array and returns one float. `data` is one series
    or a table with one column per series, in time order. Whole ROWS are resampled, so columns
    stay paired (A minus B on the same days). `reps` is the number of draws, `block_size` their
    mean block length in periods, `alpha` 0.05 gives a 95% interval.

    Use it to put an interval on a number that would otherwise stand alone. Max drawdown needs
    it most: it comes from one realised path and is usually decided by a single episode.

    CHOOSE block_size FOR THE STATISTIC, NOT OUT OF HABIT. A mean needs only enough block to
    carry the autocorrelation. A DRAWDOWN is a path statistic: short blocks break up one long
    crisis such as 2007 to 2009, so when losses cluster like that they understate deep drawdowns.
    Run it at more than one block length and report both rather than picking the flattering one.

    Returns dict(point, mean, lo, hi, prob_le_zero, reps, block_size, seed). lo and hi are
    percentiles of the draws. prob_le_zero is the share of draws at or below zero.

    Limit: gaps (NaN) are handed to `func` as they are, so drop them first.
    """
    from arch.bootstrap import StationaryBootstrap
    arr = np.asarray(data, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    rows = np.arange(arr.shape[0])
    bs = StationaryBootstrap(block_size, rows, seed=seed)
    draws = np.empty(int(reps), dtype=float)
    for k, (pos, _kw) in enumerate(bs.bootstrap(int(reps))):
        draws[k] = float(func(arr[np.asarray(pos[0]).ravel()]))
    point = float(func(arr))
    return dict(point=point, mean=float(draws.mean()),
                lo=float(np.percentile(draws, 100 * alpha / 2.0)),
                hi=float(np.percentile(draws, 100 * (1.0 - alpha / 2.0))),
                prob_le_zero=float((draws <= 0.0).mean()),
                reps=int(reps), block_size=int(block_size), seed=int(seed))


def mc_stderr(p, reps):
    """Monte Carlo standard error of a bootstrap p-value: sqrt(p(1-p)/reps).

    `p` is the p-value and `reps` the number of draws it came from. Returns a float, NaN when
    p is not between 0 and 1 or reps is not above zero.

    Use it next to any p that is compared with a fixed bar: if |p - bar| is not several times
    this, the result is simulation noise, so run more reps before you decide.

    Limit: it covers only the noise from the number of draws, not the noise in the data. It is
    0 at p = 0 or 1, which is not certainty.
    """
    p = float(p)
    if reps <= 0 or not 0.0 <= p <= 1.0:
        return np.nan
    return float(np.sqrt(max(p * (1.0 - p), 0.0) / reps))


# --------------------------------------------------------------------------------------
# deflating a Sharpe for the size of the search
# --------------------------------------------------------------------------------------
def probabilistic_sharpe(returns, benchmark_sr=0.0, periods_per_year=TRADING_DAYS):
    """PSR: how sure can one be that the true Sharpe is above `benchmark_sr`?

    `returns` holds one return per period; `benchmark_sr` is annualised. Returns a number from
    0 to 1 that allows for skew, fat tails and sample length. Read it as one minus a one-sided
    p-value: below about 0.95, the Sharpe has not been shown to be above `benchmark_sr`. NaN
    for fewer than 10 returns or a constant series. The Sharpe is over zero; pass excess(...)
    for a Sharpe over cash.

    Use it on a series that was not picked from a search. After a search use deflated_sharpe.

    Limit: it treats the returns as independent, so with autocorrelated returns it can be too
    sure.
    """
    r = pd.Series(returns).dropna()
    n = len(r)
    if n < 10 or r.std() < _EPS:
        return np.nan
    sr = r.mean() / r.std()                              # per-period
    sr_star = benchmark_sr / np.sqrt(periods_per_year)   # match units
    g3, g4 = _st.skew(r), _st.kurtosis(r, fisher=False)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    if not np.isfinite(denom) or denom <= 0:
        return np.nan
    return float(_st.norm.cdf((sr - sr_star) * np.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials, sharpe_variance):
    """Expected best Sharpe of `n_trials` variants that all have zero true edge.

    `sharpe_variance` is the variance of the Sharpes across the trials. The result is in the
    same units: a per-period variance gives a per-period Sharpe. Returns 0 for fewer than 2
    trials.

    This is the bar a winner must clear to be interesting: the best of N coin flips is not
    zero, and the more variants are tried the higher it climbs. deflated_sharpe calls it.

    Limit: an approximation for independent, normally distributed trial Sharpes. Variants that
    are near copies of each other are not independent.
    """
    if n_trials < 2:
        return 0.0
    v = np.sqrt(max(sharpe_variance, 0))
    a = _st.norm.ppf(1 - 1.0 / n_trials)
    b = _st.norm.ppf(1 - 1.0 / (n_trials * np.e))
    return float(v * ((1 - EULER) * a + EULER * b))


def deflated_sharpe(returns, n_trials, sharpe_variance=None, all_trial_sharpes=None,
                    periods_per_year=TRADING_DAYS):
    """DSR: the PSR against the Sharpe that a search this wide gives by luck alone.

    `returns` are those of the variant that was picked, per period. `n_trials` counts
    everything tried: every variant in every sweep, including the ones dropped before they
    were written up. Give the spread of the trials as `sharpe_variance` (the variance of their
    annualised Sharpes) or as `all_trial_sharpes` (the annualised Sharpes themselves). With
    both, `sharpe_variance` is used.

    Returns a number from 0 to 1, read like probabilistic_sharpe: below 0.95, the pick has not
    been shown to beat luck. Use it when one series was picked from many.

    Limit: it is only as honest as these inputs. Too small an `n_trials` corrects too little.
    Trial Sharpes close together give almost no correction. With only a few, the variance is a
    rough guess that can be far too small or too large.
    """
    if sharpe_variance is None:
        if all_trial_sharpes is None:
            raise ValueError("pass sharpe_variance or all_trial_sharpes")
        ann = np.asarray(all_trial_sharpes, dtype=float)
        ann = ann[np.isfinite(ann)]
        if len(ann) < 2:
            raise ValueError("need >= 2 trial Sharpes to estimate their variance")
        sharpe_variance = float(np.var(ann, ddof=1)) / periods_per_year   # -> per-period
    else:
        sharpe_variance = float(sharpe_variance) / periods_per_year
    sr_star = expected_max_sharpe(n_trials, sharpe_variance)     # per-period
    return probabilistic_sharpe(returns, benchmark_sr=sr_star * np.sqrt(periods_per_year),
                                periods_per_year=periods_per_year)
