"""Price an idea from stated inputs before any test is run.

Four checks: the effect against its cost at face value; whether the effect still beats the cost
after a shrink for how it was learned; dollars a year on the shrunk net effect; and the power of
the test at its t bar. An idea that an expensive test would have turned down can be turned down
in an hour instead. Four verdicts keep "this data cannot tell" apart from "this is a bad idea".

The power bar is 0.80 because an effect that sits exactly on the significance line passes its
test only half the time.

    python -m rightbasis.idea_gate price --effect-bps ...

Exit codes
  0   CLEARS
  2   DECLINE (the effect is not far enough above the cost, or not above it after the shrink) or
      TOO SMALL AT THIS SIZE (the effect beats the cost but the dollars are too few; names the
      notional)
  3   CANNOT TEST (the test would be too small to tell; says nothing about the idea: do not run
      it, do not record it as failed)
  64  bad input or a usage mistake

Standard library only.
"""

import argparse
import math
import sys
from statistics import NormalDist

EXIT_DECLINE = 2
EXIT_CANNOT_TEST = 3
EXIT_USAGE = 64

# How much of a stated effect is kept, by how the effect was learned. Published return effects have
# averaged 58 percent lower after publication (McLean and Pontiff, Journal of Finance, 2016), so
# published keeps 0.42. A guess keeps 0.5 by assumption. A figure measured on clean data, never
# used to choose the rule, keeps 1.
SHRINK_BY_BASIS = {"published": 0.42, "guess": 0.5, "measured": 1.0}
BASIS_NOTE = {
    "published": "published return effects have averaged 58% lower after publication: McLean and Pontiff, "
                 "Journal of Finance 2016",
    "guess": "an assumption, not a finding",
    "measured": "measured on clean data, never used to choose the rule",
}
# Ratio bar by how the cost was learned: a guessed cost can be further off, so it needs more room.
RATIO_BY_COST_BASIS = {"measured": 2.0, "guess": 3.0}
CHECK_ORDER = ("ratio", "shrunk", "dollars", "power")
CHECK_NAMES = {"ratio": "effect-to-cost ratio", "shrunk": "effect after the shrink",
               "dollars": "dollars per year", "power": "test power"}
CANNOT_TEST_SENTENCE = ("This says nothing about whether the idea is right: do not run it, "
                        "and do not record it as failed.")
DESIGN_EFFECT_SENTENCE = "trades on the same day move together: measure the design effect"


def _at_least(value: float, bar: float) -> bool:
    """value >= bar, with a tiny tolerance so exact boundaries pass."""
    return value >= bar or math.isclose(value, bar, rel_tol=1e-12, abs_tol=1e-12)


def price(effect_bps, cost_bps, trades_per_year, notional_usd, sd_bps, n_test, effect_basis,
          design_effect=None, gate_usd=300.0, ratio_min=None, cost_basis="guess", t_bar=2.5,
          power=0.80, trades_per_day=1.0, p_real=0.10, shrink=None, label="") -> dict:
    """Price an idea from stated inputs, before any test is run.

    effect_bps, cost_bps (round trip) and sd_bps (spread of one trade's result) are per trade, in basis points of
    notional_usd, the dollars in one trade. trades_per_year is how often it would trade, n_test how many trades
    the test would have.
    effect_basis ("published", "guess" or "measured") sets the shrink applied to the effect; `shrink`
    overrides it.
    cost_basis ("measured" or "guess") sets the ratio bar (2 or 3) unless ratio_min is given.
    design_effect is the variance inflation for trades that cluster in time; it is required above one
    trades_per_day. gate_usd is the fewest dollars a year worth having; the default is arbitrary, so set your own.
    t_bar and power are the test's bars. p_real, your guess that the effect is real, only feeds an information
    line. label names the idea.

    Four checks, in this order: effect against cost at face value; the shrunk effect still above cost; dollars a
    year on the shrunk net; power of the test on the shrunk net at the t bar.

    Returns a dict with verdict, exit_code, checks, failed and every figure format_price prints.
    Raises ValueError on inputs that make no sense.

    Limit: it measures nothing. A wrong effect, cost or spread gives a wrong verdict."""
    if effect_basis not in SHRINK_BY_BASIS:
        raise ValueError(f"effect_basis must be published, guess or measured, got {effect_basis!r}. To use a "
                         "different shrink, give one of these bases and pass --shrink (shrink= in Python) with a "
                         "value you can defend.")
    if cost_basis not in RATIO_BY_COST_BASIS:
        raise ValueError("cost_basis must be measured or guess, got " + repr(cost_basis))
    if design_effect is None:
        if isinstance(trades_per_day, (int, float)) and not isinstance(trades_per_day, bool) \
                and math.isfinite(trades_per_day) and trades_per_day > 1:
            raise ValueError(DESIGN_EFFECT_SENTENCE)
        design_effect = 1.0
    if ratio_min is None:
        ratio_min = RATIO_BY_COST_BASIS[cost_basis]
    shrink_by = "overridden by --shrink" if shrink is not None else effect_basis
    if shrink is None:
        shrink = SHRINK_BY_BASIS[effect_basis]
    values = {"effect_bps": effect_bps, "cost_bps": cost_bps, "trades_per_year": trades_per_year,
              "notional_usd": notional_usd, "sd_bps": sd_bps, "n_test": n_test,
              "design_effect": design_effect, "gate_usd": gate_usd, "ratio_min": ratio_min,
              "t_bar": t_bar, "power": power, "trades_per_day": trades_per_day, "p_real": p_real,
              "shrink": shrink}
    for name, v in values.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            raise ValueError(f"{name} must be a finite number, got {v!r}")
    for name in ("trades_per_year", "notional_usd", "sd_bps", "n_test", "design_effect", "t_bar", "trades_per_day"):
        if values[name] <= 0:
            raise ValueError(f"{name} must be greater than zero, got {values[name]}")
    if cost_bps < 0:
        raise ValueError(f"cost_bps cannot be negative, got {cost_bps}")
    if not 0 < power < 1:
        raise ValueError(f"power must be between 0 and 1, got {power}")
    if not 0 < p_real <= 1:
        raise ValueError(f"p_real must be above 0 and at most 1, got {p_real}")
    if not 0 < shrink <= 1:
        raise ValueError(f"shrink must be above 0 and at most 1, got {shrink}")

    ratio = math.inf if cost_bps == 0 else effect_bps / cost_bps
    shrunk_effect = effect_bps * shrink
    net_bps = effect_bps - cost_bps                # at face value, for reference
    shrunk_net = shrunk_effect - cost_bps
    dollars = trades_per_year * notional_usd * shrunk_net / 10000.0
    se = sd_bps * math.sqrt(design_effect / n_test)
    z_p = NormalDist().inv_cdf(power)
    achieved = NormalDist().cdf(shrunk_net / se - t_bar)
    mde = (t_bar + z_p) * se                       # smallest net effect this n can show at the power bar
    needed = None
    if shrunk_net > 0:
        needed = math.ceil(round(design_effect * ((t_bar + z_p) * sd_bps / shrunk_net) ** 2, 9))

    checks = {
        "ratio": ratio == math.inf or _at_least(ratio, ratio_min),
        "shrunk": shrunk_net > 0,
        "dollars": shrunk_net > 0 and _at_least(dollars, gate_usd),
        "power": shrunk_net > 0 and _at_least(achieved, power),
    }
    failed = [name for name in CHECK_ORDER if not checks[name]]
    # The notional at which the dollar bar is met, on the shrunk net. An idea whose effect beats its cost can fail
    # only because the size is small; saying at what size it clears keeps "is the effect real"
    # apart from "is it worth it at this size".
    clears_at = None
    if shrunk_net > 0:
        clears_at = math.ceil(round(gate_usd / (trades_per_year * shrunk_net / 10000.0), 6))
    if not failed:
        verdict, exit_code = "CLEARS", 0
    elif failed[0] in ("ratio", "shrunk"):
        verdict, exit_code = "DECLINE", EXIT_DECLINE
    elif failed[0] == "dollars":
        verdict, exit_code = "TOO SMALL AT THIS SIZE", EXIT_DECLINE
    else:
        verdict, exit_code = "CANNOT TEST", EXIT_CANNOT_TEST
    return {
        "label": label, "ratio": ratio, "ratio_min": ratio_min, "cost_basis": cost_basis,
        "effect_basis": effect_basis, "shrink": shrink, "shrink_by": shrink_by,
        "effect_bps": effect_bps, "cost_bps": cost_bps,
        "shrunk_effect_bps": shrunk_effect, "shrunk_net_bps": shrunk_net,
        "notional_usd": notional_usd, "clears_at_usd": clears_at,
        "effect_beats_cost": bool(checks["ratio"] and checks["shrunk"]),
        "net_bps": net_bps, "dollars_per_year": dollars, "gate_usd": gate_usd,
        "t_bar": t_bar, "power": achieved, "power_min": power, "z_p": z_p, "se_bps": se,
        "mde_bps": mde, "trades_needed": needed, "n_test": n_test,
        "design_effect": design_effect, "trades_per_day": trades_per_day,
        "p_real": p_real, "traded_today_bps": p_real * shrunk_effect - cost_bps,
        "checks": checks, "failed": failed, "verdict": verdict, "exit_code": exit_code,
    }


def format_price(r: dict) -> str:
    """The printout for `r`, a dict from price(): the four checks, the verdict and the lines behind them.

    Limit: the figures are rounded for reading; take exact values from the dict."""
    def pf(ok): return "PASS" if ok else "FAIL"
    ratio = "infinite (no cost)" if r["ratio"] == math.inf else f"{r['ratio']:.2f}"
    needed = r["trades_needed"]
    needed_txt = ("not reachable (the shrunk net effect is zero or negative)" if needed is None
                  else f"{needed:,} (this test has {r['n_test']:,.0f})")
    shrink_why = ("set by --shrink" if r["shrink_by"] != r["effect_basis"]
                  else BASIS_NOTE[r["effect_basis"]])
    lines = []
    if r["label"]:
        lines.append(f"Idea: {r['label']}")
    lines += [
        f"Effect basis: {r['effect_basis']}; shrink {r['shrink']:g} ({shrink_why}). "
        f"Cost basis: {r['cost_basis']} (ratio bar {r['ratio_min']:g}).",
        f"t bar {r['t_bar']:g}; power bar {r['power_min']:g}; trades a day {r['trades_per_day']:g}; "
        f"design effect {r['design_effect']:g}; P(real) {r['p_real']:g} (an assumption).",
        f"1. Effect against round-trip cost at face value: {ratio}  "
        f"(bar: at least {r['ratio_min']:g})  {pf(r['checks']['ratio'])}",
        f"2. After the shrink: effect {r['shrunk_effect_bps']:.1f} bps against cost {r['cost_bps']:.1f} bps, "
        f"net {r['shrunk_net_bps']:.1f} bps  (bar: still above cost)  {pf(r['checks']['shrunk'])}",
        f"3. Net dollars per year: {r['dollars_per_year']:,.0f} USD at {r['shrunk_net_bps']:.1f} bps shrunk net per trade  "
        f"(bar: at least {r['gate_usd']:,.0f} USD)  {pf(r['checks']['dollars'])}",
        "   Clears the dollar bar at a notional of: "
        + ("not reachable (the shrunk net effect is zero or negative)" if r["clears_at_usd"] is None
           else f"{r['clears_at_usd']:,.0f} USD (priced at {r['notional_usd']:,.0f} USD)"),
        f"4. Power on the shrunk net effect: {r['power']:.2f} at t bar {r['t_bar']:g} "
        f"(bar: at least {r['power_min']:g})  {pf(r['checks']['power'])}",
        f"   Trades needed for power {r['power_min']:g}: {needed_txt}",
        f"   Smallest net effect this test can show: {r['mde_bps']:.1f} bps with {r['n_test']:,.0f} trades "
        f"(variance inflation {r['design_effect']:g})",
        f"Traded today without a test: {r['p_real']:g} x {r['shrunk_effect_bps']:.1f} - {r['cost_bps']:.1f} = "
        f"{r['traded_today_bps']:.1f} bps a trade  (information only, not a check; P(real) is an assumption)",
    ]
    if r["failed"]:
        lines.append(f"Verdict: {r['verdict']} (failed: " + ", ".join(CHECK_NAMES[f] for f in r["failed"]) + ")")
        if r["verdict"] == "TOO SMALL AT THIS SIZE":
            lines.append(f"   The effect beats its cost; at {r['notional_usd']:,.0f} USD the dollars are too few. "
                         f"It clears the dollar bar at a notional of {r['clears_at_usd']:,.0f} USD.")
        if r["verdict"] == "CANNOT TEST":
            lines.append("   " + CANNOT_TEST_SENTENCE)
    else:
        lines.append("Verdict: CLEARS")
    lines.append("An estimate from stated inputs, not a test result.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------

class _Parser(argparse.ArgumentParser):
    def error(self, message):  # usage mistakes use 64, not argparse's 2 (2 means DECLINE)
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        sys.exit(EXIT_USAGE)


def build_parser() -> argparse.ArgumentParser:
    """The command line of the `price` command. A usage mistake exits with 64, because 2 means DECLINE."""
    p = _Parser(prog="python -m rightbasis.idea_gate", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True, parser_class=_Parser)

    q = sub.add_parser("price", help="price effect, dollars and test power before running a test")
    q.add_argument("--effect-bps", type=float, required=True, help="published or plausible effect per trade")
    q.add_argument("--cost-bps", type=float, required=True, help="round-trip cost of the leg that can be traded")
    q.add_argument("--trades-per-year", type=float, required=True)
    q.add_argument("--notional-usd", type=float, required=True, help="dollars per trade")
    q.add_argument("--sd-bps", type=float, required=True, help="standard deviation of one trade's result")
    q.add_argument("--n-test", type=float, required=True, help="number of trades the test will have")
    # No `choices` here: price() rejects an unknown basis with a message that points to --shrink.
    q.add_argument("--effect-basis", default=None, metavar="{published,guess,measured}",
                   help="REQUIRED. How the effect was learned; sets the shrink: published 0.42 (published return "
                        "effects have averaged 58%% lower after publication: McLean and Pontiff, Journal of Finance "
                        "2016), guess 0.5 (an assumption), measured 1.0 (clean data, never used to choose the rule)")
    q.add_argument("--shrink", type=float, default=None, help="override the shrink, 0 < X <= 1 (printed)")
    q.add_argument("--cost-basis", choices=sorted(RATIO_BY_COST_BASIS), default="guess",
                   help="how the cost was learned: measured sets the ratio bar to 2, guess to 3 (default guess)")
    q.add_argument("--t-bar", type=float, default=2.5, help="t bar the test must reach (default 2.5)")
    q.add_argument("--power", type=float, default=0.80, help="chance of passing at the shrunk net effect (default 0.80)")
    q.add_argument("--trades-per-day", type=float, default=1.0,
                   help="trades a day (default 1); above 1 needs --design-effect")
    q.add_argument("--p-real", type=float, default=0.10,
                   help="assumed chance the effect is real, for the information line (default 0.10)")
    q.add_argument("--design-effect", type=float, default=None,
                   help="variance inflation for trades that cluster in time (default 1); measure it, do not guess")
    q.add_argument("--gate-usd", type=float, default=300.0, help="minimum dollars per year (default 300, an arbitrary number: set your own)")
    q.add_argument("--ratio-min", type=float, default=None,
                   help="minimum effect-to-cost ratio (default: 2 for a measured cost, 3 for a guessed one)")
    q.add_argument("--label", default="", help="name of the idea, for the printout")
    return p


def main(argv=None) -> int:
    """Run one command line (sys.argv when argv is None), print the result and return the exit code.

    A missing --effect-basis or a bad value returns 64; a missing or unreadable option exits with 64."""
    args = build_parser().parse_args(argv)
    if args.effect_basis is None:
        print("price needs --effect-basis published, guess or measured, because the effect is shrunk "
              "by how it was learned.", file=sys.stderr)
        return EXIT_USAGE
    try:
        result = price(args.effect_bps, args.cost_bps, args.trades_per_year, args.notional_usd,
                       args.sd_bps, args.n_test, args.effect_basis, args.design_effect, args.gate_usd,
                       args.ratio_min, args.cost_basis, args.t_bar, args.power, args.trades_per_day,
                       args.p_real, args.shrink, args.label)
    except ValueError as err:
        print(f"Input problem: {err}", file=sys.stderr)
        return EXIT_USAGE
    print(format_price(result))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())