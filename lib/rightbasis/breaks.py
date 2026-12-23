"""Structural breaks in a return series: did the average change, and when?

If you pick the split date after looking at the returns, "the edge died that year" cannot be
falsified, because some date will always make a strategy look regime-dependent. Three tools:

  * detect_breaks finds candidate dates by one rule, the same for every series. They are
    candidates, not tested results.
  * chow_test tests one date that comes from outside the series.
  * regime_attribution shows what each stretch between dates contributed.

Do not test a date from detect_breaks with chow_test on the same returns. The date was picked
where the two sides differ, so the p-value comes out far too small.

HOW OFTEN DETECTION WORKS (30 made-up series of 2520 daily returns per row)
--------------------------------------------------------------------------
Each series changes its mean half way, except in the last row. Settings:
model="l2", min_size=252, penalty = 1.0 * var * ln(n). "detected" is the share of series with
at least one break anywhere. Sharpe ratios are annualised.

    pre-Sharpe  post-Sharpe   detected   median err (business days)
       2.54        0.00          100%          45
       1.59        0.48           43%          90
       1.27        0.63           27%         188
       0.95        0.79           13%         280
       0.79        0.79 (none)    10%   <- false-positive rate

`python -m rightbasis.breaks` reproduces this table.

So "no breaks detected" means "no LARGE break detected", never "the edge is stable". A fall
from a Sharpe of 2.5 to zero was found in every run, a halving (1.27 to 0.63) in about one run
in four. One run in ten with no change at all still reported a break. Read a found date as
"around here": even the smallest median miss is about two months.

Uses `ruptures` for detection and statsmodels for the Chow test.
"""

import numpy as np
import pandas as pd


# Binary segmentation finds a given number of breaks. detect_breaks chooses the number.
DEFAULT_MODEL = "l2"
MAX_BREAKS = 5

# Penalty per breakpoint, as a multiple of a BIC-shaped term (var * ln n). The table above was
# measured at this value, so rerun it after any change. A detector that fires on everything is
# as useless as one that never fires, and more dangerous because it looks diligent.
PENALTY_MULT = 1.0


def detect_breaks(series, n_breaks=None, penalty=None, model=DEFAULT_MODEL, min_size=60,
                  max_breaks=MAX_BREAKS):
    """Find the dates where a return series changes, without being told where to look.

    `series`     returns per period, indexed by date. Pass raw returns: the rates in the module
                 text were measured on them and say nothing about a rolling Sharpe or any other
                 smoothed series.
    `n_breaks`   force this many breaks (1 or more). Leave None to choose the number.
    `penalty`    cost charged per break while choosing. None -> PENALTY_MULT * var * ln n.
    `model`      ruptures cost model. The default penalty and the table are for "l2".
    `min_size`   shortest stretch allowed, in observations. It stops the search from slicing off
                 a fortnight and calling it a regime.
    `max_breaks` most breaks the automatic choice considers.

    The automatic choice fits binary segmentation for k = 0..max_breaks and keeps the k with
    the lowest cost(k) + penalty * k.

    Returns a list of dates, each the first observation of a new stretch.

    Use it to get candidate dates. Limit: the module table was measured with min_size=252, not
    the default of 60, and a series shorter than 3 * min_size always gives [].
    """
    import ruptures as rpt

    s = pd.Series(series).dropna()
    if len(s) < 3 * min_size:
        return []
    x = s.values.reshape(-1, 1).astype(float)

    if n_breaks:
        algo = rpt.Binseg(model=model, min_size=min_size).fit(x)
        idx = algo.predict(n_bkps=n_breaks)
        return [s.index[i] for i in idx if 0 < i < len(s)]

    pen = penalty if penalty is not None else PENALTY_MULT * float(np.var(x)) * np.log(len(s))
    algo = rpt.Binseg(model=model, min_size=min_size).fit(x)
    k_max = min(max_breaks, max(0, len(s) // min_size - 1))

    best_k, best_score, best_bkps = 0, None, [len(s)]
    for k in range(0, k_max + 1):
        try:
            bkps = algo.predict(n_bkps=k) if k else [len(s)]
        except Exception:
            break
        score = algo.cost.sum_of_costs(bkps) + pen * k
        if best_score is None or score < best_score:
            best_k, best_score, best_bkps = k, score, bkps

    # ruptures returns segment END points and always includes len(s); those are not breaks.
    return [s.index[i] for i in best_bkps if 0 < i < len(s)]


def chow_test(y, break_point, x=None, min_obs=30):
    """Chow test: are the coefficients before `break_point` the same as from it on?

    `y`           returns indexed by date.
    `break_point` the first date of the second part. It must come from outside the series: a
                  rule change, a launch, a date written down before anyone looked. A date picked
                  from the same data, by eye or by detect_breaks, was picked because the two
                  sides differ there, so its p-value is far too small.
    `x`           optional benchmark returns. Without it the test asks "did the average return
                  change?". With it the test asks whether alpha or beta changed, for example
                  whether a diversifier stopped diversifying.
    `min_obs`     fewest observations needed on each side.

    Returns dict(fstat, pvalue, df_num, df_den, n_before, n_after). A small p-value says the
    coefficients before and after are not the same numbers. With too few observations on one
    side, fstat and pvalue are NaN and a "note" says so.

    Limit: it assumes independent errors with the same variance on both sides. Returns whose
    volatility changes do not fit that, so read the p-value as rough.
    """
    import statsmodels.api as sm

    y = pd.Series(y).dropna()
    if x is not None:
        x = pd.Series(x).reindex(y.index)
        df = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
        y, X = df["y"], sm.add_constant(df[["x"]])
    else:
        X = pd.DataFrame({"const": np.ones(len(y))}, index=y.index)

    mask = y.index < break_point
    n1, n2 = int(mask.sum()), int((~mask).sum())
    k = X.shape[1]
    # `n > k + 1` alone is not enough: with a constant-only regression (k=1) that admits a
    # 3-observation "regime" and returns a confident p-value for it. Require a real sample
    # on BOTH sides, because a break near either end is where this fails quietly.
    if min(n1, n2) < max(k + 2, min_obs):
        return dict(fstat=np.nan, pvalue=np.nan, df_num=k, df_den=np.nan,
                    n_before=n1, n_after=n2,
                    note=f"too few observations on one side ({min(n1, n2)} < {max(k + 2, min_obs)})")

    rss_pool = sm.OLS(y, X).fit().ssr
    rss1 = sm.OLS(y[mask], X[mask]).fit().ssr
    rss2 = sm.OLS(y[~mask], X[~mask]).fit().ssr

    df_den = n1 + n2 - 2 * k
    denom = (rss1 + rss2) / df_den
    if denom <= 0:
        return dict(fstat=np.nan, pvalue=np.nan, df_num=k, df_den=df_den,
                    n_before=n1, n_after=n2)
    f = ((rss_pool - (rss1 + rss2)) / k) / denom
    from scipy import stats as st
    return dict(fstat=float(f), pvalue=float(1 - st.f.cdf(f, k, df_den)),
                df_num=k, df_den=int(df_den), n_before=n1, n_after=n2)


def regime_attribution(returns, break_dates, periods_per_year=252):
    """What each stretch between the break dates contributed.

    `returns` holds returns per period, indexed by date. Each break date is the first day of a
    new stretch, so every return is counted once. `periods_per_year` is 252 for daily data.

    Returns a DataFrame with one row per stretch: start and end (first and last day counted),
    days (number of returns), years, sharpe (over zero, not over cash), cagr, total_return and
    share_of_growth (the stretch's total return divided by that of the whole series).

    Use it to see whether one stretch carries a full-sample number. Limit: a stretch of fewer
    than 20 returns gets no row, and the shares need not add to 1, because returns compound.
    """
    from . import stats_lib as sl

    r = pd.Series(returns).dropna()
    starts = [r.index[0]] + sorted(break_dates)
    rows = []
    total_growth = float((1 + r).prod())
    for a, b in zip(starts, starts[1:] + [None]):
        seg = r[r.index >= a] if b is None else r[(r.index >= a) & (r.index < b)]
        if len(seg) < 20:
            continue
        growth = float((1 + seg).prod())
        yrs = len(seg) / periods_per_year
        rows.append(dict(
            start=str(pd.Timestamp(seg.index[0]).date()),
            end=str(pd.Timestamp(seg.index[-1]).date()),
            days=len(seg), years=round(yrs, 2),
            sharpe=round(sl.sharpe(seg, periods_per_year), 2),
            cagr=round(growth ** (1 / yrs) - 1, 4) if yrs > 0 else np.nan,
            total_return=round(growth - 1, 4),
            share_of_growth=round((growth - 1) / (total_growth - 1), 3)
            if abs(total_growth - 1) > 1e-9 else np.nan))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Measure the detector's false and true positive rates. Run this after ANY change to
    # PENALTY_MULT, DEFAULT_MODEL or the input series: the table in the module docstring is only
    # worth quoting if the code as it stands produced it.
    import warnings
    warnings.filterwarnings("ignore")
    N, TRIALS = 2520, 30
    IDX = pd.date_range("2016-01-01", periods=N, freq="B")
    print(f"detect_breaks calibration: model={DEFAULT_MODEL} penalty_mult={PENALTY_MULT} "
          f"min_size=252, {TRIALS} trials of {N} daily observations")
    print(f"{'pre-Sharpe':>11}{'post-Sharpe':>12}{'detected':>10}{'med err (bdays)':>17}")
    for mu0, mu1 in [(0.0016, 0.0000), (0.0010, 0.0003), (0.0008, 0.0004),
                     (0.0006, 0.0005), (0.0005, 0.0005)]:
        hits, errs = 0, []
        for s in range(TRIALS):
            rs = np.random.RandomState(400 + s)
            y = pd.Series(np.r_[rs.normal(mu0, 0.01, N // 2),
                                rs.normal(mu1, 0.01, N - N // 2)], index=IDX)
            b = detect_breaks(y, min_size=252)
            if b:
                hits += 1
                errs.append(min(abs(y.index.get_loc(d) - N // 2) for d in b))
        tag = "  <- false positives" if mu0 == mu1 else ""
        print(f"{mu0 / 0.01 * np.sqrt(252):>11.2f}{mu1 / 0.01 * np.sqrt(252):>12.2f}"
              f"{hits / TRIALS:>10.2f}{(np.median(errs) if errs else float('nan')):>17.0f}{tag}")
    print("\nA null result from this detector means 'no LARGE break', never 'the edge is stable'.")