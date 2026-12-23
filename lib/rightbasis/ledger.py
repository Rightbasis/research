"""The ledger: a public row for every test, written before the test is run and never removed.

A failed study cannot quietly disappear, because the pull request check compares the ledger with
the one on origin/main. ledger.csv is the record, and LEDGER.md is the same thing as a page.

An open row is copied from its bar in bars/. A closed row stands for a bar in a private repo and
shows only that bar's fingerprint, until publish() names the study and its bar moves to bars/.

    add(root, bar="idea-one", title="Idea one")       # after the bar is committed
    add(root, closed_fingerprint="...")
    set_result(root, 1, "failed", "edge 0.02, needed 0.25", "studies/idea-one/README.md")

    python -m rightbasis.ledger check
    python -m rightbasis.ledger check-closed           # in the private research repo

A finished open row says what came out, or why the study was dropped, and names its report. The
study's records in studies/<name>/ and its held-back/<name> tags must bear the row out: passed needs
a grade that passed, failed one that failed, and a failed held-back grade allows only failed.

A result is due within 14 days of a held-back run, of a failed open grade, or for a history_only
study of any open grade. After any of these the study can no longer be dropped, and taking the
grade out of the repo does not change that. check looks at the open studies. check-closed looks at
the closed ones: it needs the private research repo, and the public one for the ledger.

The commands read origin/main and the tags as last fetched, so fetch first, in both repos for
check-closed. They exit with 0 if all is well and 1 if it is not or if that could not be checked.
check --main names another commit to compare with, which after a push is the one main was on before.

Standard library and the git program only.
"""

import argparse
import csv
import io
import sys
from pathlib import Path

from rightbasis.bars import LEDGER_FILE, LEDGER_MAIN, MAIN_REF, Bars, GitError
from rightbasis.ledger_checks import SALTED, _result_problems, check, check_closed
from rightbasis.ledger_files import (
    COLUMNS, FINAL, FROM_BAR, PAGE_FILE, REGISTERED, _bar_at_head, _bars_at_head, _closed_title,
    _held_back_days, _is_count, _is_fingerprint, _ledger_on_main, _one_line, _page, _parse, _study_at_head, _today)


# --------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------

def add(root: Path, *, bar: str | None = None, title: str = "", closed_fingerprint: str | None = None) -> int:
    """Add a registered row dated today and return its id.

    Give bar and title for an open study, whose bar must be committed already, or
    closed_fingerprint alone for a closed one."""
    if (bar is None) == (closed_fingerprint is None):
        raise ValueError("give either a bar and a title, or a closed fingerprint")
    rows = _load(root)
    row = dict.fromkeys(COLUMNS, "")
    row_id = int(rows[-1]["id"]) + 1 if rows else 1
    row.update(id=str(row_id), date=_today().isoformat(), status=REGISTERED)
    if bar is not None:
        row.update(_open_fields(root, bar, title))
        if "salt" in _bar_at_head(root, bar):
            raise ValueError(SALTED)
    else:
        if title:
            raise ValueError("a closed row shows no title, so do not give one")
        if not _is_fingerprint(closed_fingerprint):
            raise ValueError("a closed fingerprint must be 64 characters from 0-9 and a-f, "
                             f"got {closed_fingerprint!r}")
        row.update(title=_closed_title(row_id), visibility="closed", fingerprint=closed_fingerprint)
    for other in rows:
        if other["fingerprint"] == row["fingerprint"]:
            raise ValueError(f"row {other['id']} already has this fingerprint")
    _save(root, [*rows, row])
    return row_id


def set_result(root: Path, id: int, status: str, result: str = "", report: str = "",
               trials: int | None = None) -> None:
    """Give a row its final status, or correct one.

    A closed row shows how many variants were tried and nothing else, so it needs trials and
    refuses result and report. An open row already has the trials from its bar. It needs a result,
    which for dropped is the reason, and unless it is dropped a report, which is the path of a
    file committed in the study's own folder."""
    if status not in FINAL:
        raise ValueError(f"the status must be one of {', '.join(FINAL)}, got {status!r}")
    rows = _load(root)
    row = _find(rows, id)
    if row["visibility"] == "closed":
        if result or report:
            raise ValueError(f"row {id} is closed, so it may not show a result or a report")
        if trials is not None:
            row["trials"] = str(trials)
        if not _is_count(row["trials"]):
            raise ValueError(f"row {id} is closed, so it needs the number of trials, at least 1")
    elif trials is not None:
        raise ValueError(f"row {id} is open, so its trials come from its bar")
    if row["report"] and not _one_line(report):
        raise ValueError(f"row {id} has a report, which may be replaced but not removed")
    row.update(status=status, result=_one_line(result), report=_one_line(report))
    if row["visibility"] == "open":
        _refuse_unsupported(root, row)
    _save(root, rows)


def publish(root: Path, id: int, bar: str, title: str, result: str, report: str) -> None:
    """Turn a finished closed row into an open one. The original bar must be committed in bars/."""
    rows = _load(root)
    row = _find(rows, id)
    if row["visibility"] != "closed":
        raise ValueError(f"row {id} is already open")
    if row["status"] not in FINAL:
        raise ValueError(f"row {id} is still {REGISTERED}, so set its result first")
    fields = _open_fields(root, bar, title)
    if fields["fingerprint"] != row["fingerprint"]:
        raise ValueError(f"bar {bar!r} does not have the fingerprint of row {id}; it must be the original file, "
                         "salt included")
    row.update(fields, result=_one_line(result), report=_one_line(report))
    if not row["report"]:
        raise ValueError("a published row needs a report")
    _refuse_unsupported(root, row)
    _save(root, rows)


def render(root: Path) -> str:
    """The text LEDGER.md must have for the ledger.csv in root."""
    return _page(_load(root))


def _open_fields(root: Path, bar: str, title: str) -> dict[str, str]:
    title = _one_line(title)
    if not title:
        raise ValueError("an open row needs a title")
    fingerprint = Bars(root).fingerprint(bar, "HEAD")
    content = _bar_at_head(root, bar)
    return {"title": title, "visibility": "open", "fingerprint": fingerprint,
            **{column: _one_line(content[column]) for column in FROM_BAR}}


def _refuse_unsupported(root: Path, row: dict[str, str]) -> None:
    """Raise ValueError if check would refuse this final open row."""
    bars, _ = _bars_at_head(root)
    name = next((name for name, (fingerprint, _) in bars.items() if fingerprint == row["fingerprint"]), None)
    if name is None:
        raise ValueError(f"no bar in bars/ has the fingerprint of row {row['id']}")
    study, problems = _study_at_head(root, name, bars[name][1])
    problems += _result_problems(root, row, study, _held_back_days(root))
    if problems:
        raise ValueError(f"row {row['id']}: {'; '.join(problems)}")


def _load(root: Path) -> list[dict[str, str]]:
    rows, problems = _parse((Path(root) / LEDGER_FILE).read_bytes().decode("utf-8"))
    if problems:
        raise ValueError(" ".join(problems))
    return rows


def _save(root: Path, rows: list[dict[str, str]]) -> None:
    out = io.StringIO()
    writer = csv.DictWriter(out, COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    # Bytes, so Windows cannot change the line ends.
    (Path(root) / LEDGER_FILE).write_bytes(out.getvalue().encode("utf-8"))
    (Path(root) / PAGE_FILE).write_bytes(_page(rows).encode("utf-8"))


def _find(rows: list[dict[str, str]], id: int) -> dict[str, str]:
    for row in rows:
        if row["id"] == str(id):
            return row
    raise ValueError(f"there is no row {id}")


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rightbasis.ledger", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("check", help=f"compare the ledger in this folder with {LEDGER_MAIN} and with bars/")
    command.add_argument("--main", default=MAIN_REF, metavar="COMMIT",
                         help=f"compare with this commit instead of {LEDGER_MAIN}, such as the one main was on before "
                              "a push; only zeros mean that main did not exist")
    closed = commands.add_parser("check-closed", help="compare the closed studies with the ledger; run it from "
                                                      "the top of the private research repo")
    closed.add_argument("public", nargs="?", default="../research", metavar="PATH",
                        help="the public repo, which holds the ledger (default: ../research)")
    given = parser.parse_args(argv)
    if given.command == "check-closed":
        return _check_closed(Path(given.public))
    return _check(given.main or MAIN_REF)


def _check(main: str) -> int:
    root = Path(".")
    if set(main) == {"0"}:                         # what GitHub gives when a push creates the branch
        main = None
    try:
        main_csv = _ledger_on_main(root, main) if main else None
    except (GitError, ValueError) as err:
        print(f"The ledger on {'main' if main != MAIN_REF else LEDGER_MAIN} could not be read: {_one_line(err)}")
        return 1
    return _report(check(root, main_csv, main=main), "The ledger is clean.")


def _check_closed(public: Path) -> int:
    try:
        problems = check_closed(Path("."), public)
    except (GitError, ValueError) as err:
        print(f"The closed studies could not be checked: {_one_line(err)}")
        return 1
    return _report(problems, "The closed studies are in order.")


def _report(problems: list[str], all_well: str) -> int:
    for problem in problems:
        print(problem)
    if problems:
        return 1
    print(all_well)
    return 0


if __name__ == "__main__":
    sys.exit(main())
