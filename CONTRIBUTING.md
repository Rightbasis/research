# How we work

These are the rules for every study in this repo. They are written for the two members, and for anyone
who wants to know exactly how a result was reached. If you found a mistake, please open an issue.

## The seven steps

1. **Idea card.** One page: the claim, why it should exist, who is on the losing side, how much money it
   can hold, what is already published.
2. **Price it.** Compare the expected effect with trading cost, and check that there is enough data to
   ever tell (the `price` command of [`idea_gate.py`](lib/rightbasis/idea_gate.py)). Most ideas should die here.
3. **Pass bar.** Written before the test ([`bars.py`](lib/rightbasis/bars.py)). It is frozen when the other
   person approves it and it reaches the main branch; the test runs only after that.
4. **Test** on data up to 2022-12-31.
5. **Rebuild.** The other person reproduces the numbers with their own code.
6. **One run** on 2023 onward, only if step 4 passed and step 5 agrees.
7. **Report,** pass or fail, and one line in the ledger.

**No stone unturned applies to ideas, not tests.** List everything, price each idea cheaply, and fully
test only the few that survive. If a worthless idea has a 5% chance of passing, 100 tests give about
five false winners.

## Counting tries

The ledger starts at zero for this project and shows how many variants each study tries. An idea from a family
Charlie already tested also carries his earlier tries. The [README](README.md#earlier-work) describes that record.

In a pass bar, `trials` is the number of variants this project tries, abandoned ones included.
`prior_trials` is the number tried earlier on the same family. Any correction for many tries uses the sum.
Three functions in [`stats_lib.py`](lib/rightbasis/stats_lib.py) help:

- `spa_test` tells whether the best of several variants beats a benchmark. Give it every variant.
- `deflated_sharpe` corrects the Sharpe ratio of the variant you picked. Give it `trials` plus `prior_trials`, and the
  Sharpe ratios of all tries.
- `sharpe_ci` gives the range in which one Sharpe ratio plausibly lies. It does not correct for many tries.

## When 2023 onward cannot be used

This happens when there are too few events, or Charlie has already looked at those years. The study is
then graded as history only. Such a study still counts as finished, but we do not call it ready to trade
until a forward log, registered before its first trade, passes. Its pass bar says so from the start, with the
basis `history_only` instead of `held_back`, and it skips step 6.

## Hand-collected data

The other person re-collects a sample without seeing the first version, and the two are compared. The
[study template](studies/TEMPLATE/README.md) has a section for the result.

## The steps in practice

Work from the top folder of your copy of the repo. You need git and Python 3.11 to 3.13. Install the tools once:

```bash
git clone https://github.com/Rightbasis/research
cd research
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
```

On Windows, the third and fourth lines are `py -m venv .venv` and `.venv\Scripts\activate`. Repeat the fourth
line in every new terminal window. To test the tools, run `python -m pytest -q -n auto`, which takes a few minutes.

The example study is called `idea-one`. Ana owns it and Ben is the other person. Save a Python block that
starts with a file name as that file. Type the others into `python`.

### How a change reaches the main branch

Every change goes through a pull request that the other person approves. Since 2027-01-01 GitHub enforces
this on `main` for both of us: a pull request, one approval from the other person and a passing `pytest`
check. A commit pushed after the approval needs a new approval. Force pushes and deleting `main` are blocked.
Anyone can read [the rule](https://github.com/Rightbasis/research/rules). An owner of the organization can
switch it off, so the pull requests in this repo's history remain the evidence.

Start each one on a new branch:

```bash
git fetch --tags origin
git switch --no-track -c my-change origin/main
```

Do the work and commit it as the step says. Then check the ledger and send the branch:

```bash
git fetch --tags origin
python -m rightbasis.ledger check
git push -u origin HEAD
```

Open the pull request on GitHub. The other person reads it, approves it and merges it. Then both of you update:

```bash
git switch main
git pull --tags
```

**If another row or result was merged before yours,** your branch conflicts with main in `ledger.csv` and
`LEDGER.md`. Do not mend them by hand. Take both from main:

```bash
git fetch --tags origin
git merge origin/main
git checkout origin/main -- ledger.csv LEDGER.md
```

The second line stops at the conflict and the third settles it. Run your `add`, `set_result` or `publish` again. Then:

```bash
git add ledger.csv LEDGER.md
git commit -m "ledger: merge main"
```

A row added again gets a new id. The branch and commits of a closed row are named after its id, so for a closed
row close the old pull request and start again on a new branch.

Read with special care any change to `bars.py`, `split.py`, `ledger.py`, `ledger_checks.py` or
`ledger_files.py` in `lib/rightbasis/`, or to `.github/workflows/tests.yml`. These files enforce the rules, and
a pull request that changes them is checked by its own version of them.

### 1. Idea card

Every card starts in `research-private`, the private repo for closed studies. Copy [ideas/TEMPLATE.md](ideas/TEMPLATE.md)
to `closed/ideas/` there and fill it in. Before any test, both of us decide [whether it is open](#closed-studies). The
commands below are only for an idea that both have already called open. Copy its card to `ideas/` here:

```bash
git add ideas/idea-one.md
git commit -m "idea card: idea-one"
```

Open the pull request and have it merged.

### 2. Price it

This example uses made-up numbers:

```bash
python -m rightbasis.idea_gate price --effect-bps 40 --effect-basis published --cost-bps 10 --trades-per-year 250 --notional-usd 10000 --sd-bps 150 --n-test 2500
```

The effect, cost and spread of results are per trade, in basis points (hundredths of a percent). The
command cuts the stated effect by how it was learned:

- `published` keeps 0.42 of it, because published return effects have averaged 58% lower after publication
  (McLean and Pontiff, Journal of Finance, 2016)
- `guess` keeps 0.5, which is an assumption
- `measured` keeps all of it, and is only for clean data that was never used to choose the rule

For a rule found by searching through many, set a stronger cut with `--shrink` and say why. More than one trade
a day needs `--design-effect`, which says how much trades on the same day move together. Measure it, do not guess.

| Verdict | Meaning |
|---|---|
| `CLEARS` | Worth a pass bar |
| `DECLINE` | The effect does not beat its cost by enough |
| `TOO SMALL AT THIS SIZE` | The effect beats its cost, but brings in less a year than you ask for |
| `CANNOT TEST` | Too little data to tell. This does not count against the idea |

The example gives `CANNOT TEST`. What you ask for is 300 USD a year by default. That is an arbitrary number, so set
your own with `--gate-usd`.

### 3. Pass bar

Write the bar. The criteria for the held-back years are separate, because those years are far fewer.

```python
from pathlib import Path
from rightbasis.bars import Bars

Bars(Path(".")).register(
    "idea-one",
    hypothesis="The price rises on more than half of all days.",
    criteria=[("up_days", ">=", 0.52)],
    held_back_criteria=[("up_days", ">", 0.5)],
    trials=3, prior_trials=0, horizon="short", owner="ana")
```

`horizon` is `short` if a trade is held for less than a month, and otherwise `long`. The rebuild must come
within 1% of the owner's numbers; `rebuild_tolerance` sets another limit. For a history-only study, give
`basis="history_only"` and leave out `held_back_criteria`.

Commit the bar, because the ledger reads the committed file:

```bash
git add bars
git commit -m "bar: idea-one"
```

Add its row to the ledger:

```python
from pathlib import Path
from rightbasis.ledger import add

print(add(Path("."), bar="idea-one", title="More up days than down days"))
```

This prints the row's id, which you need in step 7. Put the row in the same commit as the bar:

```bash
git add ledger.csv LEDGER.md
git commit --amend --no-edit
```

Open the pull request and have it merged. The bar is then frozen, and step 4 cannot start before that.

**A frozen bar is not edited.** If you want to change it, or to test more variants than its `trials`, stop and
register a new bar under a new name, with the tries so far in its `prior_trials`. The old study still gets its
result in step 7.

### 4. Test

Copy the folder [studies/TEMPLATE](studies/TEMPLATE/) to `studies/idea-one`, with the same name as the bar. Put
the study's code in `studies/idea-one/code/`. Write it against made-up prices until the bar is frozen:

```python
# studies/idea-one/code/study.py
import pandas as pd


def fetch(first, last):
    """Daily prices from first to last, with the dates as the index."""
    # Made-up prices. Put the real source here once the bar is frozen.
    days = pd.bdate_range(first, last)
    return pd.DataFrame({"close": [100 + n % 7 for n in range(len(days))]}, index=days)


def results(prices):
    """One number for each metric in the bar."""
    change = prices["close"].diff().dropna()
    return {"up_days": float((change > 0).mean())}
```

```python
# studies/idea-one/code/run.py
import sys
from datetime import date
from pathlib import Path

from rightbasis.bars import Bars
from rightbasis.split import HeldBack
from study import fetch, results

held = HeldBack(Bars(Path(".")))
if "held-back" in sys.argv:
    numbers, save = results(held.data("idea-one", fetch)), held.record_held_back
else:
    numbers, save = results(held.open_data("idea-one", fetch, start=date(2010, 1, 1))), held.record_open
print(numbers)
if "save" in sys.argv:
    save("idea-one", numbers)
```

- The code gets its prices only through `open_data` and `data`. `open_data` returns nothing after 2022-12-31.
- It reads no other file outside `code/`, such as settings or another study. The tools cannot see that, so
  whoever approves looks for it.
- It writes no output into `code/`.
- Read a data key from an environment variable and never write it in a file.
- Commit scripts that fetch prices, not the prices. A table collected by hand from public filings goes in
  `code/`, with a link to each source.

Commit the code, then run it. With `save` it also writes the grade to `studies/idea-one/open_grade.json`:

```bash
git add studies/idea-one
git commit -m "code: idea-one"
python studies/idea-one/code/run.py open save
git add studies/idea-one
git commit -m "open grade: idea-one"
```

Open the pull request and have it merged. Step 5 cannot start before that. If the study failed, do step 5, skip
step 6 and go to step 7.

**The code is now fixed,** the part for the held-back years included, because the grade records it. If it must
change before step 6:

1. Take `open_grade.json` out through a pull request that explains why, and have it merged.
2. Commit the new code, run it again with `save`, and have the new grade merged. It lists the earlier grades,
   so everyone can see that it was not the first try.
3. If the numbers changed, replace `rebuild.json` in the same way. Explain the repeat in the report.

**Doing a failed study again gives it no extra time.** The 14 days in step 7 count from the first failed grade. If
the new grade fails too, you may repeat these steps only within those days. If they are up before a new grade
has passed, put back the grade you took out and give the study its result in step 7.

**To redo a grade that is not on main yet,** delete it and run the code again. If it failed, commit it before you
delete it, so that the new grade lists it. Mention the repeat in the report.

### 5. Rebuild

Ben writes his own code in `studies/idea-one/rebuild/`, never in `code/`, without copying Ana's:

```python
# studies/idea-one/rebuild/rebuild.py
from datetime import date
from pathlib import Path

import pandas as pd

from rightbasis.bars import Bars
from rightbasis.split import HeldBack


def fetch(first, last):
    days = pd.bdate_range(first, last)
    return pd.DataFrame({"close": [100 + n % 7 for n in range(len(days))]}, index=days)


held = HeldBack(Bars(Path(".")))
close = list(held.open_data("idea-one", fetch, start=date(2010, 1, 1))["close"])
rises = sum(today > before for before, today in zip(close, close[1:]))
print(held.record_rebuild("idea-one", "ben", {"up_days": rises / (len(close) - 1)}))
```

This writes `studies/idea-one/rebuild.json`. The owner of a study cannot rebuild it. If it prints `'agrees': False`,
do not commit the file. Find the reason, then delete the file, because a second try is refused while it is there.

```bash
python studies/idea-one/rebuild/rebuild.py
git add studies/idea-one
git commit -m "rebuild: idea-one"
```

Open the pull request and have it merged. The run in step 6 cannot start before that.

### 6. One run on 2023 onward

Ana asks for the run. `end` is the last day it may read, yesterday at the latest. It cannot be moved after the
run, except in a second request after a crash.

```python
from datetime import date
from pathlib import Path
from rightbasis.bars import Bars
from rightbasis.split import HeldBack

HeldBack(Bars(Path("."))).request("idea-one", "ana", end=date(2025, 12, 31))
```

```bash
git add studies/idea-one
git commit -m "held-back request: idea-one"
```

Open the pull request and have it merged, which approves the run. The run cannot start before that. Then Ana starts
a new branch and runs the same code, soon after the merge because of the deadline in step 7:

```bash
python studies/idea-one/code/run.py held-back save
git add studies/idea-one
git commit -m "held-back grade: idea-one"
```

Before it reads any prices, this pushes the tag `held-back/idea-one`, so the run leaves a public mark. Never
move or delete such a tag. Ben may now run the same code, without `save`, and compare his numbers with
Ana's grade before he approves it. Any reader can do the same later:

```bash
python studies/idea-one/code/run.py held-back
```

Open the pull request and have it merged. If the request was merged more than 14 days before the run, first do step 7
on the same branch, so that the grade, the report and the result go into one pull request.

**If the run crashed before giving any result,** the report says what happened. What to do now:

- If the code is fine, for example because the price source was down, run it again.
- If the code must change, commit the change first, on a new branch. Then ask again as above, with the error added to
  the request as `after_error="..."`. Once that is merged, run the new code. This second run gets the tag
  `held-back/idea-one.2`, and there is no third.

### 7. Report

Finish `studies/idea-one/README.md`, pass or fail. The ledger accepts only a committed report in the study's folder.

```bash
git add studies/idea-one
git commit -m "report: idea-one"
```

Then give the row its result, with the id from step 3:

```python
from pathlib import Path
from rightbasis.ledger import set_result

set_result(Path("."), 1, "passed", result="up_days 0.86, needed above 0.5", report="studies/idea-one/README.md")
```

```bash
git add ledger.csv LEDGER.md
git commit -m "ledger: result of idea-one"
```

| Status | When |
|---|---|
| `passed` | The held-back grade passed. For a history-only study, the open grade passed |
| `failed` | The held-back grade failed or, if there is none, the open grade |
| `not_established` | There is no clear answer, for example because both runs crashed. Refused after a failed held-back grade |
| `dropped` | We stopped before there was an answer. Give the reason as `result`; no report is needed |

Open the pull request and have it merged. After a failed held-back run the study is `failed`, and a mistake found
later is explained in the report.

**A result is due within 14 days,** day 14 included. After that the ledger check fails until the result is in. It
runs on every pull request and once a week. GitHub stops the weekly run after 60 days without activity in the
repo, and tells only the person who last changed its schedule. The days count from:

| Study | First day |
|---|---|
| It had its held-back run | The date of the newest commit on main when the run started, usually the merge of the request |
| Its run crashed | The latest of the first run, the second request and the second run |
| It failed its open years | The first commit that brought a failed grade, even if that grade is taken out or done again, until a new grade passes |
| It is history-only | The first commit that brought its open grade, pass or fail |

**A study cannot be dropped** after its held-back run, after a failed open grade that no later grade has replaced
with a pass, or once a history-only study has its open grade.

## Closed studies

**Before the test:** both of us decide whether the idea is open or closed. When in doubt, it starts closed,
because an idea can be opened later but a public one cannot be taken back. Deciding only after the test
would let us hide winners and publish losers.

**After the study:** we look at a closed idea again and publish it, keep it closed or stop working on it. It stays
closed only when both of these hold:

1. A written search of papers and public code did not find it.
2. It would plausibly stop working if others copied it, or it could become a business.

Either of us may publish a failed closed study if the other has not objected within 14 days of a written proposal.
Its status is in the public ledger either way. A study that is kept closed is looked at again at each checkpoint,
a day set by the two members.

### Running a closed study

It follows the same steps in `research-private`, the private repo for closed studies, kept in a folder next to
`research`. In a new terminal, activate the environment in `research` first and then change to `research-private`.
Three things differ there:

- `closed/` comes before `bars`, `studies` and `ideas` in every path.
- `Bars(Path("."))` becomes `Bars(Path("."), folder="closed/bars", ledger_repo=Path("../research"))`.
- There is no ledger, so leave out `add` and `set_result`. Instead of `python -m rightbasis.ledger check`, run
  `python -m rightbasis.ledger check-closed` from `research-private`. It reads the public ledger from `../research`,
  so run `git fetch` there first. It checks the deadline in step 7, that each closed row still has its bar, and
  that a final status and number of tries fit the grades and the bar.

Once the bar is merged there, print its fingerprint from `research-private`. The bar's file holds a random line, so
nobody can guess its contents and check the guess against the fingerprint.

```python
from pathlib import Path
from rightbasis.bars import Bars

bars = Bars(Path("."), folder="closed/bars", ledger_repo=Path("../research"))
print(bars.fingerprint("idea-two"))
```

Then add its row in the public repo. The study cannot be tested before this row is merged.

```python
from pathlib import Path
from rightbasis.ledger import add

print(add(Path("."), closed_fingerprint="FINGERPRINT"))
```

```bash
git add ledger.csv LEDGER.md
git commit -m "ledger 1"
```

The row shows an id, a date, the title `Closed study 1`, the fingerprint and the status `registered`. For every
change to a closed row, the commits and the pull request say only `ledger <id>`, and the branch is called
`ledger-<id>`.

When the study ends, add its final status and the number of tries, which is the bar's `trials`, and nothing else.
Commit it as above. Once it is merged, run `check-closed` again.

```python
from pathlib import Path
from rightbasis.ledger import set_result

set_result(Path("."), 1, "passed", trials=3)
```

### Publishing a closed study

Do this in the public repo, after the row has its final status. Whoever approves it first runs `check-closed` in
`research-private`, because the public check cannot see the history there:

1. Copy `research-private/closed/bars/idea-two.json` to `bars/`, unchanged, and the idea card
   `research-private/closed/ideas/idea-two.md` to `ideas/`.
2. Copy the folder `research-private/closed/studies/idea-two` to `studies/`. It holds the report and the grades.
   A study that passed or failed cannot be published without its grade.
3. Do not edit the code, because the grade records it. `run.py` still names the closed folder, so it does not run
   here. Say in the report how a reader can get the same numbers with `fetch` and `results` from `study.py`.
4. Read everything you copied against the list below, then commit it:

```bash
git add bars ideas/idea-two.md studies/idea-two
git commit -m "publish: idea-two"
```

5. Open the row, and commit the ledger:

```python
from pathlib import Path
from rightbasis.ledger import publish

publish(Path("."), 1, bar="idea-two", title="More up days than down days",
        result="up_days 0.86, needed above 0.5", report="studies/idea-two/README.md")
```

```bash
git add ledger.csv LEDGER.md
git commit -m "ledger: publish idea-two"
```

## Never in any repo

This applies to every repo of the group, public or private, including commit messages and pull requests:

- broker keys, passwords and keys of any kind
- account numbers, balances, position sizes, holdings and trade history
- anything about a member's employer
- licensed data
- results of forward logs that are still sealed
