"""Tests for rightbasis.idea_gate. Hand-computed figures, no files and no network."""

import math
from statistics import NormalDist

import pytest

from rightbasis import idea_gate as ig

# "measured" keeps the whole effect (shrink 1.0), so the hand figures need no discount.
BASE = dict(effect_bps=30, cost_bps=10, trades_per_year=100, notional_usd=1000,
            sd_bps=100, n_test=400, effect_basis="measured")

ZP80 = NormalDist().inv_cdf(0.80)


def p(**kw):
    args = dict(BASE)
    args.update(kw)
    return ig.price(**args)


def needed(de, b, sd, net, z=ZP80):
    return math.ceil(round(de * ((b + z) * sd / net) ** 2, 9))


def test_hand_computed_numbers():
    r = p()
    assert r["ratio"] == pytest.approx(3.0)
    assert r["net_bps"] == pytest.approx(20.0)
    assert r["shrunk_net_bps"] == pytest.approx(20.0)         # measured: shrink 1.0
    assert r["dollars_per_year"] == pytest.approx(200.0)      # 100*1000*20/10000
    # the smallest net effect this n can show is (b + z_P) x se, at b 2.5 and power 0.8
    assert r["mde_bps"] == pytest.approx((2.5 + 0.8416212335729143) * 100 / 20)   # se = 100/sqrt(400) = 5
    assert r["power"] == pytest.approx(NormalDist().cdf(20 / 5 - 2.5))             # Phi(1.5) = 0.9332
    # needed trades against a hand-computed value: ((2.5 + 0.8416212) x 100 / 20)^2 = 279.16 -> 280
    assert r["trades_needed"] == 280


def test_needed_trades_formula_by_hand():
    # b 2, P 0.80, sd 100, net 20, design effect 1: (2.8416212 x 5)^2 = 201.87 -> 202
    assert p(t_bar=2.0)["trades_needed"] == 202
    # power 0.5 has z_P = 0: (2 x 5)^2 = 100 trades, where the effect sits on the significance line
    assert p(t_bar=2.0, power=0.5)["trades_needed"] == 100
    assert needed(1.0, 2.0, 100, 20) == 202
    assert ig.price(**{**BASE, "t_bar": 2.0})["z_p"] == pytest.approx(0.8416212335729143)


def test_design_effect_scales_mde_and_trades():
    r = p(design_effect=4.0)
    assert r["mde_bps"] == pytest.approx(2 * (2.5 + ZP80) * 100 / 20)    # se doubles
    assert r["trades_needed"] == needed(4.0, 2.5, 100, 20) == 1117


def test_trades_needed_rounds_up():
    r = p(effect_bps=33, cost_bps=10)       # net 23; ((2.5 + 0.8416) x 100 / 23)^2 = 211.1
    assert r["trades_needed"] == math.ceil(((2.5 + ZP80) * 100 / 23) ** 2) == 212


def test_net_effect_at_the_significance_line_has_power_one_half():
    # net = 2 x se at t bar 2. sd 100, n 400: se 5, net 10 (effect 20, cost 10)
    r = p(effect_bps=20, cost_bps=10, t_bar=2.0, gate_usd=100, cost_basis="measured")   # ratio 2 passes the measured bar
    assert r["net_bps"] == pytest.approx(10.0)
    assert r["power"] == pytest.approx(0.5)
    assert r["checks"]["power"] is False and r["verdict"] == "CANNOT TEST"
    # at t bar 2.5 the same idea has about 31 percent
    assert p(effect_bps=20, cost_bps=10, gate_usd=100, cost_basis="measured")["power"] == pytest.approx(NormalDist().cdf(2 - 2.5))


def test_clears_when_all_pass():
    r = p(gate_usd=200)
    assert r["verdict"] == "CLEARS" and r["failed"] == [] and r["exit_code"] == 0


def test_dollars_fails_alone():
    # a failure of size alone has its own verdict, exit 2, and names the notional
    r = p()                                   # default gate 300 > 200
    assert r["failed"] == ["dollars"] and r["verdict"] == "TOO SMALL AT THIS SIZE" and r["exit_code"] == 2
    assert r["clears_at_usd"] == 1500


def test_ratio_fails_alone():
    # n 1000 so that the power check passes
    r = p(effect_bps=25, gate_usd=100, n_test=1000)       # ratio 2.5, net 15, 150 USD, se 3.16
    assert r["failed"] == ["ratio"] and r["verdict"] == "DECLINE" and r["exit_code"] == 2


def test_power_fails_alone():
    r = p(n_test=25, gate_usd=100)            # se 20: power Phi(1 - 2.5) = 0.067
    assert r["failed"] == ["power"] and r["verdict"] == "CANNOT TEST" and r["exit_code"] == 3
    assert r["power"] < 0.8


def test_shrink_fails_alone_is_a_decline():
    # effect 30, cost 20, published shrink 0.42: shrunk 12.6 < cost 20; ratio 1.5 fails too with the guess bar,
    # so use a measured cost (ratio bar 1.0 via explicit --ratio-min) to isolate check 2
    r = p(effect_bps=30, cost_bps=20, effect_basis="published", ratio_min=1.0, gate_usd=0)
    assert r["checks"]["ratio"] and not r["checks"]["shrunk"]
    assert r["verdict"] == "DECLINE" and r["exit_code"] == 2
    assert "shrunk" in r["failed"]


def test_first_failure_in_order_names_the_verdict_and_the_rest_are_listed():
    r = p(effect_bps=25, n_test=25)           # ratio 2.5 fails, dollars 150 < 300, power fails
    assert r["failed"] == ["ratio", "dollars", "power"] and r["verdict"] == "DECLINE"
    text = ig.format_price(r)
    assert "Verdict: DECLINE (failed: effect-to-cost ratio, dollars per year, test power)" in text
    r2 = p(n_test=25)                         # dollars fails, then power: TOO SMALL names it
    assert r2["failed"] == ["dollars", "power"] and r2["verdict"] == "TOO SMALL AT THIS SIZE"


def test_boundary_equality_passes():
    # net exactly the smallest visible effect at t bar 2, power 0.5 (z_P = 0)
    r = p(gate_usd=200, n_test=100, t_bar=2.0, power=0.5)    # se 10, net 20 = 2 x se
    assert r["power"] == pytest.approx(0.5)
    assert r["verdict"] == "CLEARS"


def test_zero_cost_ratio_infinite_and_passes():
    r = p(cost_bps=0, gate_usd=100)
    assert r["ratio"] == math.inf and r["checks"]["ratio"]
    assert "infinite" in ig.format_price(r)


def test_nonpositive_net_declines_with_no_trades_needed():
    for effect in (10, 5):                    # net 0 and net -5
        r = p(effect_bps=effect)
        assert r["trades_needed"] is None
        assert r["verdict"] == "DECLINE"
        assert "dollars" in r["failed"] and "power" in r["failed"]
    assert "not reachable" in ig.format_price(r)


@pytest.mark.parametrize("field", ["trades_per_year", "notional_usd", "sd_bps", "n_test", "design_effect",
                                   "t_bar", "trades_per_day"])
@pytest.mark.parametrize("bad", [0, -1])
def test_rejects_nonpositive(field, bad):
    with pytest.raises(ValueError):
        p(**{field: bad})


def test_rejects_negative_cost_and_nan():
    with pytest.raises(ValueError):
        p(cost_bps=-1)
    with pytest.raises(ValueError):
        p(effect_bps=float("nan"))


@pytest.mark.parametrize("kw", [dict(power=0), dict(power=1), dict(p_real=0), dict(p_real=1.5),
                                dict(shrink=0), dict(shrink=1.01), dict(effect_basis="hunch"),
                                dict(cost_basis="hunch")])
def test_rejects_out_of_range_new_inputs(kw):
    with pytest.raises(ValueError):
        p(**kw)


# ---- basis, shrink, ratio bar ----

def test_shrink_by_basis():
    assert p(effect_basis="published")["shrink"] == 0.42
    assert p(effect_basis="guess")["shrink"] == 0.5
    assert p(effect_basis="measured")["shrink"] == 1.0
    r = p(effect_basis="published", effect_bps=100, cost_bps=10)
    assert r["shrunk_effect_bps"] == pytest.approx(42.0) and r["shrunk_net_bps"] == pytest.approx(32.0)
    assert r["ratio"] == pytest.approx(10.0)       # check 1 uses the effect at face value


def test_every_basis_has_a_note():
    assert set(ig.BASIS_NOTE) == set(ig.SHRINK_BY_BASIS)


def test_unknown_basis_error_names_every_basis():
    with pytest.raises(ValueError) as err:
        p(effect_basis="hunch")
    assert all(basis in str(err.value) for basis in ig.SHRINK_BY_BASIS)
    assert "--shrink" in str(err.value)


def test_shrink_override_is_used_and_printed():
    r = p(effect_basis="published", shrink=0.8, effect_bps=100, cost_bps=10)
    assert r["shrink"] == 0.8 and r["shrunk_effect_bps"] == pytest.approx(80.0)
    text = ig.format_price(r)
    assert "0.8" in text and "--shrink" in text


def test_published_shrink_names_its_source_and_guess_says_assumption():
    assert "McLean and Pontiff" in ig.format_price(p(effect_basis="published"))
    assert "assumption" in ig.format_price(p(effect_basis="guess"))


def test_ratio_bar_follows_the_cost_basis_and_explicit_bar_wins():
    assert p()["ratio_min"] == 3.0                           # default cost basis: guess
    assert p(cost_basis="guess")["ratio_min"] == 3.0
    assert p(cost_basis="measured")["ratio_min"] == 2.0
    assert p(cost_basis="measured", ratio_min=4.0)["ratio_min"] == 4.0
    # ratio 2.5 passes only at the measured-cost bar
    assert p(effect_bps=25, cost_basis="measured")["checks"]["ratio"]
    assert not p(effect_bps=25)["checks"]["ratio"]


def test_t_bar_and_power_defaults_and_effect_on_power():
    r = p()
    assert r["t_bar"] == 2.5 and r["power_min"] == 0.80
    assert p(t_bar=3.0)["power"] < r["power"] < p(t_bar=2.0)["power"]


def test_needed_trades_and_smallest_effect_at_other_power():
    r = p(power=0.9)
    z = NormalDist().inv_cdf(0.9)
    assert r["z_p"] == pytest.approx(z)
    assert r["trades_needed"] == needed(1.0, 2.5, 100, 20, z)


# ---- trades per day ----

def test_trades_per_day_above_one_needs_a_design_effect():
    with pytest.raises(ValueError) as exc:
        p(trades_per_day=3)
    assert "design effect" in str(exc.value)
    r = p(trades_per_day=3, design_effect=2.0)
    assert r["design_effect"] == 2.0 and r["trades_per_day"] == 3
    assert p(trades_per_day=1)["design_effect"] == 1.0
    assert p(trades_per_day=0.5)["design_effect"] == 1.0     # fewer than one a day: no clustering assumed


# ---- the information line ----

def test_traded_today_line_is_information_only():
    r = p(effect_basis="published", effect_bps=100, cost_bps=10)
    # P(real) 0.10 x shrunk 42 - cost 10 = -5.8 bps
    assert r["traded_today_bps"] == pytest.approx(0.10 * 42 - 10)
    text = ig.format_price(r)
    assert "Traded today without a test: 0.1 x 42.0 - 10.0 = -5.8 bps a trade" in text
    assert "assumption" in text
    # not a check: the verdict does not depend on it
    r2 = p(effect_basis="published", effect_bps=100, cost_bps=10, p_real=1.0)
    assert r2["verdict"] == r["verdict"] and r2["failed"] == r["failed"]
    assert r2["traded_today_bps"] == pytest.approx(32.0)


# ---- text ----

def test_format_has_bars_verdict_and_closing_line():
    text = ig.format_price(p(gate_usd=200, label="demo"))
    assert "Idea: demo" in text
    assert text.count("PASS") == 4            # four checks
    assert "Verdict: CLEARS" in text
    assert text.splitlines()[-1] == "An estimate from stated inputs, not a test result."
    small = ig.format_price(p())
    assert "Verdict: TOO SMALL AT THIS SIZE" in small
    assert "1,500 USD" in small               # names the notional
    declined = ig.format_price(p(effect_bps=25, n_test=25))
    assert "Verdict: DECLINE (failed: effect-to-cost ratio, dollars per year, test power)" in declined


def test_cannot_test_says_nothing_about_the_idea():
    text = ig.format_price(p(n_test=25, gate_usd=100))
    assert "Verdict: CANNOT TEST" in text
    assert "This says nothing about whether the idea is right: do not run it, and do not record it as failed." in text
    assert "This says nothing about" not in ig.format_price(p(gate_usd=200))
    assert "This says nothing about" not in ig.format_price(p())


def test_format_prints_power_trades_needed_and_smallest_net_effect():
    text = ig.format_price(p(gate_usd=200))
    assert "Power on the shrunk net effect: 0.93" in text
    assert "Trades needed for power 0.8: 280 (this test has 400)" in text
    assert "Smallest net effect this test can show: 16.7 bps" in text


ARGS = ["price", "--effect-bps", "30", "--cost-bps", "10", "--trades-per-year", "100",
        "--notional-usd", "1000", "--sd-bps", "100", "--n-test", "400", "--effect-basis", "measured"]


def test_cli_exit_codes(capsys):
    assert ig.main(ARGS + ["--gate-usd", "200"]) == 0                      # CLEARS
    assert ig.main(ARGS) == 2                                              # TOO SMALL AT THIS SIZE
    assert ig.main(ARGS[:ARGS.index("--n-test")] + ["--n-test", "25", "--gate-usd", "100"]
                   + ARGS[ARGS.index("--effect-basis"):]) == 3             # CANNOT TEST
    assert ig.main(["price", "--effect-bps", "25", "--cost-bps", "20", "--trades-per-year", "100",
                    "--notional-usd", "1000", "--sd-bps", "100", "--n-test", "400",
                    "--effect-basis", "published"]) == 2                   # DECLINE
    capsys.readouterr()


def test_cli_validation_exit_64(capsys):
    args = [a for a in ARGS]
    i = args.index("--n-test")
    args[i + 1] = "0"
    assert ig.main(args) == 64
    assert "n_test" in capsys.readouterr().err


def test_cli_missing_argument_exit_64(capsys):
    with pytest.raises(SystemExit) as exc:
        ig.main(["price", "--effect-bps", "1"])
    assert exc.value.code == 64


def test_cli_missing_effect_basis_is_one_plain_sentence(capsys):
    args = ARGS[:-2]                                  # drop --effect-basis measured
    assert ig.main(args) == 64
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1
    assert "--effect-basis" in err and "published" in err and "measured" in err and "guess" in err
    assert err.endswith(".")


def test_cli_unknown_basis_points_to_shrink(capsys):
    assert ig.main(ARGS[:-1] + ["hunch"]) == 64
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "'hunch'" in captured.err
    assert "--shrink" in captured.err and "a value you can defend" in captured.err
    # the route the message gives does work: 30 bps x 0.25 = 7.5, under the 10 bps cost
    assert ig.main(ARGS + ["--shrink", "0.25"]) == 2
    assert "shrink 0.25 (set by --shrink)" in capsys.readouterr().out


def test_cli_help_lists_the_bases(capsys):
    with pytest.raises(SystemExit) as exc:
        ig.main(["price", "--help"])
    assert exc.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert all(f"{basis} {shrink}" in text for basis, shrink in ig.SHRINK_BY_BASIS.items())


def test_cli_help_calls_the_dollar_bar_arbitrary(capsys):
    with pytest.raises(SystemExit):
        ig.main(["price", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "(default 300, an arbitrary number: set your own)" in text


def test_cli_trades_per_day_without_design_effect_is_a_usage_error(capsys):
    assert ig.main(ARGS + ["--trades-per-day", "4"]) == 64
    err = capsys.readouterr().err
    assert "trades on the same day move together: measure the design effect" in err
    # design effect 3: se 8.7, so net 20 has power 0.42 and only the power check fails: CANNOT TEST
    assert ig.main(ARGS + ["--trades-per-day", "4", "--design-effect", "3", "--gate-usd", "200"]) == 3
    capsys.readouterr()


def test_cli_new_options_reach_the_result(capsys):
    code = ig.main(ARGS[:-2] + ["--effect-basis", "published", "--shrink", "0.9", "--cost-basis", "measured",
                                "--t-bar", "2", "--power", "0.5", "--p-real", "0.2", "--gate-usd", "0"])
    out = capsys.readouterr().out
    assert code == 0                          # net 17 bps passes all four checks at these bars
    assert "shrink 0.9" in out and "t bar 2" in out and "0.2" in out
    assert ig.main(ARGS + ["--shrink", "0"]) == 64
    capsys.readouterr()


def test_cli_prints_ascii_only(capsys):
    ig.main(ARGS + ["--label", "demo"])
    out = capsys.readouterr().out
    assert out.isascii()


def test_a_published_effect_can_shrink_to_almost_no_net():
    # effect 100, cost 40, sd 200, n 400, 200 trades a year, 2,000 USD, published basis
    # shrunk effect 100 x 0.42 = 42, net 42 - 40 = 2; dollars 200 x 2,000 x 2 / 10,000 = 80
    # ratio 100 / 40 = 2.5 is under 3, 80 is under 300, and power is Phi(2 / 10 - 2.5) = 0.01
    # the dollar bar is met at 300 / (200 x 2 / 10,000) = 7,500
    r = ig.price(100, 40, 200, 2000, 200, 400, effect_basis="published")
    assert r["shrunk_effect_bps"] == pytest.approx(42.0) and r["shrunk_net_bps"] == pytest.approx(2.0)
    assert r["dollars_per_year"] == pytest.approx(80.0)
    assert r["failed"] == ["ratio", "dollars", "power"] and r["verdict"] == "DECLINE"
    assert r["clears_at_usd"] == 7500


def test_clears_at_notional_and_size_only_note():
    r = p()                                   # net 20 bps, 100 trades a year: 200 USD on 1,000
    assert r["clears_at_usd"] == 1500 and r["effect_beats_cost"] is True
    text = ig.format_price(r)
    assert "Clears the dollar bar at a notional of: 1,500 USD (priced at 1,000 USD)" in text
    # a failure of size alone is its own verdict, not a DECLINE
    assert "TOO SMALL AT THIS SIZE" in text
    # the stated notional really does clear the dollar bar
    assert p(notional_usd=r["clears_at_usd"])["checks"]["dollars"]


def test_clears_at_is_computed_on_the_shrunk_net():
    r = p(effect_basis="published", effect_bps=100, cost_bps=10)     # shrunk net 32 bps
    assert r["clears_at_usd"] == math.ceil(300 / (100 * 32 / 10000.0))     # 938


def test_no_size_note_when_the_effect_does_not_beat_cost():
    r = p(effect_bps=5)                       # net -5 bps
    assert r["clears_at_usd"] is None and r["effect_beats_cost"] is False
    text = ig.format_price(r)
    assert "Clears the dollar bar at a notional of: not reachable" in text
    r2 = p(effect_bps=20)                     # net +10 bps, but the ratio is 2, under the bar of 3
    assert r2["effect_beats_cost"] is False and r2["clears_at_usd"] == 3000


def test_cleared_idea_has_no_decline_or_size_note():
    text = ig.format_price(p(gate_usd=200))
    assert "TOO SMALL" not in text and "DECLINE" not in text and "CANNOT TEST" not in text
