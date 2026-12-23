"""What the ledger is made of, and how to read it: its columns and page, and the committed bars,
study records and held-back tags that it is checked against.

Used by ledger.py, which writes rows, and ledger_checks.py, which holds the rules.
"""

import csv
import io
import json
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import NamedTuple

from rightbasis.bars import (HELD_BACK_GRADE, LEDGER_FILE, LEDGER_MAIN, MAIN_REF, OPEN_GRADE, REQUEST, TAG_FOLDER, Bars,
                            GitError, _check_bar, _read_at, _ref_exists, run_git, run_tags)

COLUMNS = ("id", "date", "title", "visibility", "horizon", "owner", "trials", "prior_trials", "basis",
           "fingerprint", "status", "result", "report")
FROM_BAR = ("horizon", "owner", "trials", "prior_trials", "basis")
REGISTERED = "registered"
FINAL = ("passed", "failed", "not_established", "dropped")
PAGE_FILE = "LEDGER.md"
CLOSED_BARS = "closed/bars"
CLOSED_STUDIES = "closed/studies"
INTRO = """# Ledger

Each row is one study, entered here before its test is run. Rows are never removed, so studies that failed or
were dropped stay in the count. A closed study is counted but not named until it is published.
"""


class _Study(NamedTuple):
    """One study as committed: its bar and those of its records that exist."""
    name: str
    bar: dict
    open_grade: dict | None
    held_back_grade: dict | None
    request: dict | None
    folder: str = "studies"

    def path(self, file: str) -> str:
        return f"{self.folder}/{self.name}/{file}"

    @property
    def tags(self) -> tuple[str, str]:
        return run_tags(self.name)


def _page(rows: list[dict[str, str]]) -> str:
    def line(cells) -> str:
        return "| " + " | ".join(cells) + " |"

    def cell(value: str) -> str:
        # A bare < could start a tag or a comment and hide what follows it.
        return re.sub(r"([\\|<])", r"\\\1", _one_line(value))

    table = [line(column.replace("_", " ") for column in COLUMNS), line("---" for _ in COLUMNS)]
    table += [line(cell(row[column]) for column in COLUMNS) for row in rows]
    return INTRO + "\n" + "\n".join(table) + "\n"


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------

def _parse(text: str) -> tuple[list[dict[str, str]], list[str]]:
    """The rows of a ledger.csv, and what is wrong with its form."""
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    rows, problems = [], []
    try:
        if tuple(next(reader, ())) != COLUMNS:
            return [], [f"{LEDGER_FILE} must start with the columns {','.join(COLUMNS)}."]
        for fields in reader:
            if not fields:
                problems.append(f"{LEDGER_FILE} line {reader.line_num} is blank.")
                continue
            if len(fields) != len(COLUMNS):
                problems.append(f"row {_one_line(fields[0])}: it has {len(fields)} fields instead of {len(COLUMNS)}.")
            rows.append(dict(zip(COLUMNS, fields + [""] * len(COLUMNS))))
    except csv.Error as err:
        return [], [f"{LEDGER_FILE} cannot be read at line {reader.line_num}: {err}."]
    return rows, problems


def _bar_at_head(root: Path, name: str, folder: str = "bars") -> dict:
    """The committed bar. Raises ValueError if it is not one that could be graded once merged."""
    path = f"{folder}/{name}.json"
    try:
        bar = json.loads(run_git(root, "cat-file", "blob", f"HEAD:{path}"))
    except ValueError:
        raise ValueError(f"{path} is not valid JSON") from None
    try:
        _check_bar(bar, name, closed=folder == CLOSED_BARS)
    except ValueError as err:
        raise ValueError(f"{path} is not a proper bar: {err}") from None
    return bar


def _bars_at_head(root: Path, folder: str = "bars",
                  ledger_repo: Path | None = None) -> tuple[dict[str, tuple[str, dict]], list[str]]:
    """{name: (fingerprint, bar)} for every committed bar, and the problems with other files in the folder."""
    committed = Bars(root, folder, ledger_repo=ledger_repo)
    bars, problems = {}, []
    listed = run_git(root, "ls-tree", "-r", "-z", "--name-only", "HEAD", "--", f"{folder}/").decode("utf-8")
    for path in filter(None, listed.split("\0")):
        if path == f"{folder}/.gitkeep":
            continue
        name = re.fullmatch(rf"{folder}/([a-z0-9-]+)\.json", path)
        if not name:
            problems.append(f"{path} is not a bar, and {folder}/ may hold nothing else.")
            continue
        try:
            bars[name[1]] = (committed.fingerprint(name[1], "HEAD"), _bar_at_head(root, name[1], folder))
        except ValueError as err:
            problems.append(f"{err}.")
    return bars, problems


def _is_file_at_head(root: Path, path: str) -> bool:
    try:
        return run_git(root, "cat-file", "-t", f"HEAD:{path}").strip() == b"blob"
    except GitError:
        return False


def _record_at(root: Path, ref: str, path: str) -> dict | None:
    """A study's record at ref, or None if it is not there. Raises ValueError if it is not a JSON object."""
    content = _read_at(root, ref, path)
    if content is None:
        return None
    try:
        record = json.loads(content)
    except ValueError:
        record = None
    if not isinstance(record, dict):
        raise ValueError(f"{path} is not a JSON object")
    return record


def _study_at_head(root: Path, name: str, bar: dict, folder: str = "studies") -> tuple[_Study, list[str]]:
    """The study, and what is wrong with its records. One that cannot be read counts as saying nothing."""
    records, problems = [], []
    for file in (OPEN_GRADE, HELD_BACK_GRADE, REQUEST):
        try:
            records.append(_record_at(root, "HEAD", f"{folder}/{name}/{file}"))
        except ValueError as err:
            records.append({})
            problems.append(str(err))
    return _Study(name, bar, *records, folder), problems


def _held_back_days(root: Path) -> dict[str, date | None]:
    """{tag: day} for each held-back/<name> tag. day is the commit date of the tagged commit, or None
    if the tag is on something else."""
    # An annotated tag gives that date only through the starred field, a lightweight one only without.
    listed = run_git(root, "for-each-ref", f"refs/tags/{TAG_FOLDER}",
                     "--format=%(refname:strip=2) %(committerdate:unix) %(*committerdate:unix)").decode("utf-8")
    days = {}
    for line in listed.splitlines():
        tag, *seconds = line.split()
        days[tag] = _day(seconds[0]) if seconds else None
    return days


def _asks_again(request: dict | None) -> bool:
    """Whether this is the request for a second held-back run, which names the error in the first."""
    return request is not None and bool(str(request.get("after_error") or "").strip())


def _second_request_day(root: Path, study: _Study, main: str | None, today: date) -> date:
    """The date in the request for a second run. Raises ValueError if it cannot start the 14 days."""
    path = study.path(REQUEST)
    asked = str(study.request.get("date"))
    # A later day would put the result off for as long as anyone liked, and so would moving it on.
    if not _is_date(asked) or date.fromisoformat(asked) > today:
        raise ValueError(f"{path} asks for a second run, so it needs a date that is not in the future, "
                         f"got {study.request.get('date')!r}")
    approved = _record_at(root, main, path) if main else None
    if _asks_again(approved) and _is_date(str(approved.get("date"))) and asked > approved["date"]:
        raise ValueError(f"the date in {path} moved from {approved['date']} to {asked}, but it may not move later "
                         f"than the one on {LEDGER_MAIN}")
    return date.fromisoformat(asked)


def _open_grades(root: Path, study: _Study) -> list[tuple[date, bool]]:
    """(day, whether it passed) for each commit up to HEAD that brought or changed the open grade.

    A grade that has been taken out since is still in here."""
    return [(day, passed is True) for day, passed in _grades(root, study.path(OPEN_GRADE), "HEAD")]


def _held_back_grades(root: Path, study: _Study) -> list:
    """What passed was in each held-back grade that HEAD or main ever had."""
    refs = ["HEAD", *([MAIN_REF] if _ref_exists(root, MAIN_REF) else [])]
    return [passed for _, passed in _grades(root, study.path(HELD_BACK_GRADE), *refs)]


def _grades(root: Path, path: str, *refs: str) -> list[tuple[date, object]]:
    grades = []
    for line in run_git(root, "log", "--full-history", "--format=%H %ct", *refs, "--", path).decode().splitlines():
        commit, seconds = line.split()
        try:
            grade = _record_at(root, commit, path)
        except ValueError:
            grade = {}
        if grade is not None:
            grades.append((_day(seconds), grade.get("passed")))
    return grades


def _ledger_on_main(root: Path, main: str) -> str | None:
    """ledger.csv at the commit main, or None if main has never had one."""
    run_git(root, "rev-parse", "--verify", f"{main}^{{commit}}")
    if run_git(root, "ls-tree", main, "--", LEDGER_FILE):
        return run_git(root, "cat-file", "blob", f"{main}:{LEDGER_FILE}").decode("utf-8")
    # Without --full-history git skips the side of a merge where the file was present.
    if run_git(root, "log", "--full-history", "--format=%h", main, "--", LEDGER_FILE):
        raise ValueError(f"{LEDGER_FILE} was there before and is gone")
    return None


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _today() -> date:
    return datetime.now(timezone.utc).date()


def _day(seconds: str) -> date:
    """The UTC day of a git timestamp. One beyond what Python can hold counts as the last day there is."""
    try:
        return datetime.fromtimestamp(int(seconds), timezone.utc).date()
    except (OverflowError, ValueError, OSError):
        return date.max


def _one_line(value) -> str:
    return " ".join(str(value).split())


def _label(column: str) -> str:
    return column.replace("_", " ")


def _closed_title(row_id) -> str:
    return f"Closed study {row_id}"


def _is_count(value: str) -> bool:
    return re.fullmatch(r"[1-9][0-9]*", value) is not None


def _is_fingerprint(value: str) -> bool:
    return re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _is_date(value: str) -> bool:
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True
