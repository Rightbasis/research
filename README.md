<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/rightbasis-logo-on-dark.svg">
    <img src="brand/rightbasis-logo.svg" alt="Rightbasis" width="320">
  </picture>
</p>

# Rightbasis research

Rightbasis is two people testing trading ideas on market data. We write down what counts as success
before each test and check each other's numbers. The report of an open study is published whether the idea
passed or failed. Some studies are closed, and [Closed studies](#closed-studies) says what is shown of those.

**The group is new and the [ledger](LEDGER.md) is still empty: no study has been registered yet.**
What is here so far is the rules and the code that applies them.

Since 2027-01-01 GitHub enforces on the main branch that a change comes only through a pull request, with
passing tests and an approval from the person who did not open it. That holds for both of us, and [the rule is public](https://github.com/Rightbasis/research/rules).
An owner of the organization can switch the rule off, so the pull requests in this repo's history remain the
evidence.

Rightbasis is a research project. It is not a fund, manages nobody else's money and sells nothing.
Nothing here is investment advice. The two of us may trade these ideas with our own money.

## How we try not to fool ourselves

Test enough worthless ideas and some will look good by luck. If only those are shown, nobody can tell.
These rules are meant to make that visible:

- **The pass bar comes first.** It is a small file saying which numbers the study must reach. One
  person writes it and the other approves it. The code will not grade a study until that file is on the
  main branch, and it grades against that version only.
- **Every study is counted.** The ledger lists each one with the number of variants it tries. That number is
  stated in advance and approved by the other person. A row is never removed. A closed study shows its number
  only once it ends.
- **Results cannot be left out quietly.** An open study's result is due at most 14 days after its run on
  the held-back years, or after its first recorded failure on the earlier years. If a study uses the earlier years
  only, the days run from its grade. Doing a failed study again gives it no extra time. When the time is up, an
  automatic check fails until the result is in. A study that was never finished has no date by which it must
  end. It stays in the ledger as `registered`, with its date, for everyone to see.
- **Recent years are held back.** Studies are built on data up to 2022-12-31. The years from 2023 on are
  used once, at the end, and only if the study has already passed. The code and the last day it may read are
  fixed before that run. There is one exception: if the run crashes before giving any result, a second one
  may be approved.
- **Someone else rebuilds it.** The other person reproduces the numbers for the years up to 2022 with their own
  code. The run on 2023 onward is not rebuilt that way.
- **Failures of open studies are published** in the same way as passes. The rule for closed ones is
  [below](#closed-studies).

## What the rules cannot prove

Prices from 2023 on are public, so no code can show that nobody looked
at them early. The prices of the earlier years are public too, so a test could have been run before its pass
bar was written. A run that is not saved leaves no mark, and the number of variants is what the person who did
the study says it is. The code controls what a study is given and records when the held-back years were used.
The rest depends on us following the rules, with the history of this repo as the evidence.

## How a study works

1. Write the idea on one page.
2. Price it: is the effect larger than its trading cost, and is there enough data to tell?
3. Write the pass bar and have it approved.
4. Test on data up to 2022-12-31.
5. The other person rebuilds the numbers.
6. One run on 2023 onward, if steps 4 and 5 went well.
7. Record the result in the ledger and, for an open study, publish the report.

[CONTRIBUTING.md](CONTRIBUTING.md) has the full rules, including what happens when the years from 2023
on cannot be used.

## Check a result yourself

You need git and Python 3.11 to 3.13. The tests take a few minutes.

```bash
git clone https://github.com/Rightbasis/research
cd research
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q -n auto
```

On Windows, the third and fourth lines are `py -m venv .venv` and `.venv\Scripts\activate`.

To check that a pass bar is the one in the ledger, print its fingerprint, with the bar's file name
(without `.json`) in place of `NAME`, and compare it with the study's row:

```bash
python -c "from pathlib import Path; from rightbasis.bars import Bars; print(Bars(Path('.')).fingerprint('NAME'))"
```

The study's own README says how to run its code. If you get a different number, please open an issue.

## Closed studies

Some studies are closed, which means their content is not published. A study stays closed only
if a written search did not find the idea published, and it would either plausibly stop working if others
copied it or could become a business. Open or closed is first decided before any test, so an open study
cannot be hidden because of how it turned out. A closed study is looked at again when it ends. Either of us may
publish a failed one if the other has not objected within 14 days of a written proposal.
[CONTRIBUTING.md](CONTRIBUTING.md#closed-studies) has the full rule.

A closed study still gets a numbered, dated row in the ledger, but the row does not say what the study
is about. From the start it shows a fingerprint (a SHA-256 hash) of the pass bar and the status
`registered`. The final status and the number of variants it tries are added when the study ends. If the study
is opened later, its bar is published and anyone can check that it matches the fingerprint. Until then, you
can see that the study was counted but you cannot check its result. Closed studies never replace a public
study the group has promised.

## Where things are

| Place | What it holds |
|---|---|
| [`LEDGER.md`](LEDGER.md) | Every study and its status, made from [`ledger.csv`](ledger.csv) |
| [`bars/`](bars/) | The pass bars, one file each; empty until the first study |
| [`studies/`](studies/) | One folder per study: code, results and report |
| [`ideas/`](ideas/) | One-page idea cards |
| [`lib/rightbasis/`](lib/rightbasis/) | The code that prices ideas, checks bars, guards the held-back years and keeps the ledger, and a small statistics library |

## Earlier work

Before this group began, one of its two members, Charlie, kept a log with 125 numbered entries. Some cover
many ideas, so the number of things tried is higher. The log is private, and it is not counted in this
ledger, which starts at zero. When a new study belongs to a family of ideas he already tested, his earlier
tries are added to its count.

Some of his earlier work is public:

- [coint-pairs-study](https://github.com/thirdbrew/coint-pairs-study): pairs trading on S&P 500 stocks.
  The pairs that survived correction for many tests lost money out of sample. A later review reversed
  one of the study's own conclusions, and the write-up explains how.
- [systematic-trading-research](https://github.com/thirdbrew/systematic-trading-research): tests of
  portfolio rules. Four of the five graded so far missed their pass bars. The fifth was also graded as a
  fail, because its criteria were written backwards. All five are published.
- [kalshi-favourite-bid-test](https://github.com/thirdbrew/kalshi-favourite-bid-test): a forward test on
  paper, with no real orders, of bids on a prediction market. Code only; there is no result yet.

## License

The code is under the [MIT License](LICENSE).
