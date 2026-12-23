# Study: [title]

<!-- Copy this folder to studies/<name>/, with the same name as the pass bar. Fill in every section, or
write "not applicable" and why. -->

**Result:** [passed, failed or not yet known, in one plain sentence]

| | |
|---|---|
| Ledger row | [id] |
| Pass bar | `bars/<name>.json` |
| Owner | [who ran the study] |
| Rebuilt by | [the other person] |
| Basis | [`held_back` or `history_only`] |
| Tries | [`trials`] here, [`prior_trials`] earlier on the same family |

## The question

What was tested and why. Link the idea card.

## Data

Where each series came from, the dates it covers, and what was left out. Say how a reader can get the same
data. Do not add licensed data to the repo.

### Hand-collected data

If any data was collected by hand, the other person re-collects a sample without seeing the first version.

- How the sample was chosen, and its size:
- Who collected it again, and confirmation that they had not seen the first version:
- How many entries matched, and how many did not:
- What was done about the differences:

## Method

The rule, the costs assumed, and every variant that was tried, including the abandoned ones.

## Result up to 2022-12-31

Each criterion in the pass bar, the number it needed and the number it got (`open_grade.json`). If
`earlier_grades` in that file is not empty, say what each earlier grade was and why the test was repeated.

## Rebuild

What the other person built on their own (`rebuild/`), both sets of numbers, and whether they agree within
the bar's tolerance (`rebuild.json`).

## The run on 2023 onward

The last day the run could read, each held-back criterion, the number it needed and the number it got
(`held_back_grade.json`). If the run did not happen, say why. If a crash led to a second run, name the error.

## What this does and does not show

The conclusion, and the main reasons it could be wrong.

## Run it again

The exact commands, starting from a fresh copy of the repo. The study's code is in `code/`.
