"""The rules of the ledger: every way in which a row, its study or the page can be wrong.

check() and check_closed() are used through rightbasis.ledger, which describes the ledger itself.
"""

from datetime import date
from pathlib import Path
from typing import NamedTuple

from rightbasis.bars import HELD_BACK_GRADE, LEDGER_FILE, LEDGER_MAIN, MAIN_REF, OPEN_GRADE, REQUEST
from rightbasis.ledger_files import (
    CLOSED_BARS, CLOSED_STUDIES, COLUMNS, FINAL, FROM_BAR, PAGE_FILE, REGISTERED, _Study, _asks_again, _bars_at_head,
    _closed_title, _held_back_days, _held_back_grades, _is_count, _is_date, _is_file_at_head, _is_fingerprint, _label,
    _ledger_on_main, _one_line, _open_grades, _page, _parse, _second_request_day, _study_at_head, _today)

DAYS_TO_REPORT = 14
BLANK_WHEN_CLOSED = ("horizon", "owner", "prior_trials", "basis", "result", "report")
SALTED = "its bar has a salt, so it is a closed study: enter it as closed, and publish it when it is finished"


class _Look(NamedTuple):
    """Something a study has seen, after which it owes a result."""
    days: list[date]                               # when; the last of them starts the days to report
    says: str                                      # what shows it
    remedy: str                                    # what to do now
    is_run: bool                                   # a held-back run, not an open grade


def check(root: Path, main_csv: str | None, today: date | None = None, main: str | None = MAIN_REF) -> list[str]:
    """Every problem with the ledger in root, one sentence each. An empty list means clean.

    main_csv is the text of ledger.csv on origin/main, or None if main has never had one, and main
    is the commit it came from. Bars, reports and the studies' records are read from HEAD, since
    that is what a pull request would merge."""
    root = Path(root)
    try:
        rows, problems = _parse((root / LEDGER_FILE).read_bytes().decode("utf-8"))
    except FileNotFoundError:
        return [f"{LEDGER_FILE} is missing."]
    except UnicodeDecodeError:
        return [f"{LEDGER_FILE} is not UTF-8 text."]
    if problems and not rows:
        return problems
    main_rows, main_problems = _parse(main_csv) if main_csv is not None else ([], [])
    if main_problems:
        return problems + [f"On {LEDGER_MAIN}: {problem}" for problem in main_problems]

    bars, bar_problems = _bars_at_head(root)
    by_fingerprint = {fingerprint: name for name, (fingerprint, _) in bars.items()}
    on_main = {row["id"]: row for row in main_rows}
    tags = _held_back_days(root)
    today = today or _today()
    tag_problems = _tag_problems(tags, today)
    first_with = {}
    previous = 0
    for row in rows:
        found = []
        if row["id"] != str(previous + 1):
            found.append(f"the id should be {previous + 1}, because ids run 1, 2, 3 with no gaps")
        previous = int(row["id"]) if _is_count(row["id"]) else previous + 1
        first = first_with.setdefault(row["fingerprint"], row["id"])
        if first != row["id"]:
            found.append(f"it has the same fingerprint as row {first}")
        found += _form_problems(row, today)

        name = by_fingerprint.get(row["fingerprint"])
        if row["visibility"] == "closed":
            found += _closed_problems(row)
            if name:
                found.append(f"it is closed but its bar is public as bars/{name}.json, so publish the row")
        elif row["visibility"] == "open":
            found += _open_problems(row, bars[name][1] if name else None)
            if name:
                study, unreadable = _study_at_head(root, name, bars[name][1])
                found += unreadable + _run_problems(study, tags, tag_problems)
                if row["status"] == REGISTERED:
                    found += _overdue_problems(root, study, tags, main, today)
                elif row["status"] in FINAL and row["id"] in on_main:
                    found += _result_problems(root, row, study, tags)
                if row["id"] not in on_main and "salt" in study.bar:
                    found.append(SALTED)

        if row["id"] in on_main:
            found += _change_problems(on_main[row["id"]], row)
        else:
            found += _new_row_problems(row)
        problems += [f"row {_one_line(row['id'])}: {problem}." for problem in found]

    here = {row["id"] for row in rows}
    problems += [f"row {row_id}: it is on main but missing here, and rows are never removed; if main has only moved on "
                 "since this branch was made, update the branch."
                 for row_id in on_main if row_id not in here]
    problems += bar_problems + [f"{problem}." for problem in tag_problems.values()]
    problems += [f"bars/{name}.json has no row in {LEDGER_FILE} with its fingerprint."
                 for name, (fingerprint, _) in bars.items() if fingerprint not in first_with]
    page = root / PAGE_FILE
    if not page.is_file() or page.read_bytes() != _page(rows).encode("utf-8"):
        problems.append(f"{PAGE_FILE} is missing or does not match {LEDGER_FILE}, so write it again from render().")
    return problems


def check_closed(root: Path, ledger_repo: Path, today: date | None = None) -> list[str]:
    """Every closed study in root that owes the public ledger a result, or has one its records do not bear out,
    and every closed row whose bar is not in root.

    root is the private research repo and ledger_repo a copy of the public one. The rules are those
    of check, with the bars, records, tags and history of root. The rows are those on the public
    origin/main. A bar without a row yet is not a problem, and a published study is left to check."""
    root, today = Path(root), today or _today()
    bars, problems = _bars_at_head(root, CLOSED_BARS, ledger_repo)
    public = _ledger_on_main(Path(ledger_repo), MAIN_REF)
    rows, unreadable = _parse(public) if public is not None else ([], [])
    if unreadable:
        return problems + [f"On the public {LEDGER_MAIN}: {problem}" for problem in unreadable]
    closed = {row["fingerprint"]: row for row in rows if row["visibility"] == "closed"}
    tags = _held_back_days(root)
    tag_problems = _tag_problems(tags, today)
    for name, (fingerprint, bar) in bars.items():
        row = closed.get(fingerprint)
        if row is None:
            continue
        study, found = _study_at_head(root, name, bar, CLOSED_STUDIES)
        found += _run_problems(study, tags, tag_problems)
        if row["status"] == REGISTERED:
            found += _overdue_problems(root, study, tags, MAIN_REF, today)
        else:
            found += _status_problems(root, row["status"], study, tags)
            if row["trials"] != str(bar["trials"]):
                found.append(f"its row says {row['trials']} trials, but its bar says {bar['trials']}, so correct the "
                             "row with set_result in the public repo")
        problems += [f"row {row['id']}, closed study {name!r}: {problem}." for problem in found]
    known = {fingerprint for fingerprint, _ in bars.values()}
    problems += [f"row {row['id']}: no bar in {CLOSED_BARS}/ has its fingerprint; if this branch is behind, merge main "
                 "into it, and otherwise the bar was changed or removed, so bring the original back."
                 for fingerprint, row in closed.items() if fingerprint not in known]
    return problems


def _form_problems(row: dict[str, str], today: date) -> list[str]:
    found = []
    if not _is_date(row["date"]):
        found.append(f"the date must look like 2026-01-31, got {row['date']!r}")
    elif date.fromisoformat(row["date"]) > today:
        found.append(f"the date {row['date']} is in the future")
    if row["visibility"] not in ("open", "closed"):
        found.append(f"the visibility must be open or closed, got {row['visibility']!r}")
    if not _is_fingerprint(row["fingerprint"]):
        found.append(f"the fingerprint must be 64 characters from 0-9 and a-f, got {row['fingerprint']!r}")
    if row["status"] not in (REGISTERED, *FINAL):
        found.append(f"the status must be {REGISTERED}, {', '.join(FINAL[:-1])} or {FINAL[-1]}, "
                     f"got {row['status']!r}")
    return found


def _closed_problems(row: dict[str, str]) -> list[str]:
    found = []
    if row["title"] != _closed_title(row["id"]):
        found.append(f"the title of a closed row must be {_closed_title(row['id'])!r}, got {row['title']!r}")
    found += [f"a closed row must leave {_label(column)} blank" for column in BLANK_WHEN_CLOSED if row[column]]
    if row["status"] in FINAL:
        if not _is_count(row["trials"]):
            found.append(f"a finished closed row must show its trials, at least 1, got {row['trials']!r}")
    elif row["trials"]:
        found.append("a closed row must leave trials blank until its status is final")
    return found


def _open_problems(row: dict[str, str], bar: dict | None) -> list[str]:
    found = [] if row["title"] else ["an open row needs a title"]
    if bar is None:
        return [*found, "no bar in bars/ has its fingerprint"]
    for column in FROM_BAR:
        expected = _one_line(bar.get(column))
        if row[column] != expected:
            found.append(f"{_label(column)} is {row[column]!r}, but its bar says {expected!r}")
    return found


def _result_problems(root: Path, row: dict[str, str], study: _Study, tags: dict[str, date | None]) -> list[str]:
    """What a final open row leaves out, or claims against the study's own records."""
    found = []
    dropped = row["status"] == "dropped"
    if not row["result"]:
        found.append("a dropped row must give the reason as its result" if dropped else "a finished row needs a result")
    if row["report"]:
        folder = study.path("")
        if not row["report"].startswith(folder) or not _is_file_at_head(root, row["report"]):
            found.append(f"its report {row['report']!r} is not a file committed under {folder}")
    elif not dropped:
        found.append("a finished row needs a report")
    return found + _status_problems(root, row["status"], study, tags)


def _status_problems(root: Path, status: str, study: _Study, tags: dict[str, date | None]) -> list[str]:
    """Why the study's own records do not allow this final status."""
    remedy = _bring_back(root, study)
    if remedy:
        return [f"it cannot be {status}, because {study.path(HELD_BACK_GRADE)} was taken out or replaced, and the "
                f"held-back years are used only once, so {remedy}"]
    if status == "dropped":
        return [f"it cannot be dropped, because {look.says}, so {look.remedy}" for look in _looks(root, study, tags)]
    reason = _grade_against(status, study)
    if (study.open_grade is None and (reason or status == "not_established")
            and not all(passed for _, passed in _open_grades(root, study))):
        return [f"it cannot be {status}, because {study.path(OPEN_GRADE)} held a failed grade and was taken out, so "
                "bring it back first"]
    if reason:
        return [f"it cannot be {status}, because {reason}; its grades allow {_allowed(study)}"]
    return []


def _bring_back(root: Path, study: _Study) -> str | None:
    """What to do if the held-back grade at HEAD is not the one that counts, or None if it is.

    A grade counts from the first commit that holds it. A failed one could otherwise be taken out and
    the study be called not_established, or run again."""
    if study.bar["basis"] != "held_back":
        return None
    grades, now = _held_back_grades(root, study), study.held_back_grade
    failed = any(passed is False for passed in grades)
    if not grades or now is not None and not (failed and now.get("passed") is not False):
        return None
    counts = study._replace(held_back_grade={"passed": False if failed else grades[0]})
    return f"bring the {'failed ' if failed else ''}grade back first and give its result as {_allowed(counts)}"


def _grade_against(status: str, study: _Study) -> str | None:
    """Why the study's grades do not allow passed, failed or not_established, or None if they do."""
    file, grade = ((HELD_BACK_GRADE, study.held_back_grade) if study.bar["basis"] == "held_back"
                   else (OPEN_GRADE, study.open_grade))
    if status == "not_established":
        # A clear failure is an answer. A pass may still be given up, when a mistake is found later.
        failed = file == HELD_BACK_GRADE and grade is not None and grade.get("passed") is False
        return f"{study.path(file)} says that it failed" if failed else None
    if status == "failed" and grade is None:       # it may have failed before its held-back run
        file, grade = OPEN_GRADE, study.open_grade
    if grade is None or grade.get("passed") is not (status == "passed"):
        return f"{study.path(file)} is missing or does not say so"
    return None


def _allowed(study: _Study) -> str:
    return " or ".join(status for status in ("passed", "failed", "not_established")
                       if _grade_against(status, study) is None)


def _tag_problems(tags: dict[str, date | None], today: date) -> dict[str, str]:
    """{tag: problem} for every held-back tag that does not say when its run was."""
    problems = {}
    for tag, day in tags.items():
        if day is None:
            problems[tag] = f"the tag {tag} is not on a commit, so the run has no date"
        elif day > today:
            problems[tag] = f"the tag {tag} is on a commit dated {day}, which is in the future"
    return problems


def _run_problems(study: _Study, tags: dict[str, date | None], tag_problems: dict[str, str]) -> list[str]:
    """What is wrong with the tags of this study's held-back runs. Takes its entries out of tag_problems."""
    found = [tag_problems.pop(tag) for tag in study.tags if tag in tag_problems]
    # A salt in the public repo means a closed study that has been published. Its run was tagged in
    # the private research repo.
    published = "salt" in study.bar and study.folder != CLOSED_STUDIES
    if study.tags[0] in tags or published:
        return found
    files = [HELD_BACK_GRADE] if study.held_back_grade is not None else []
    files += [REQUEST] if _asks_again(study.request) else []
    return found + [f"{study.path(file)} shows that its held-back years were opened, but the tag "
                    f"{study.tags[0]} is missing" for file in files]


def _looks(root: Path, study: _Study, tags: dict[str, date | None]) -> list[_Look]:
    """What this study has seen that it owes a result for. While there is nothing, it may be dropped.

    The history counts and not only the files at HEAD, because a failure could otherwise be lost by
    taking the file out and dropping the study."""
    looks = []
    run = next((tag for tag in study.tags if tag in tags), None)
    if run:
        remedy = f"give its result as {_allowed(study)}"
        if study.held_back_grade is None:
            remedy = f"commit {study.path(HELD_BACK_GRADE)} if the run gave numbers, and otherwise {remedy}"
        remedy = _bring_back(root, study) or remedy
        looks.append(_Look([tags[tag] for tag in study.tags if tags.get(tag)],
                           f"the tag {run} shows that its held-back years were opened", remedy, is_run=True))
    # A history-only study has no held-back run, so its open grade is its last look, pass or fail.
    # For any other study a failure counts until a later grade passes.
    is_last = study.bar["basis"] == "history_only"
    passed_now = study.open_grade is not None and study.open_grade.get("passed") is True
    grades = [] if passed_now and not is_last else _open_grades(root, study)
    days = [day for day, passed in grades if is_last or not passed]
    if days:
        says = (f"{study.path(OPEN_GRADE)} was the last look of a history_only study" if is_last
                else f"{study.path(OPEN_GRADE)} did not say that it passed")
        remedy = f"give its result as {_allowed(study)}"
        if study.open_grade is None:
            says += ", and taking the file out does not undo that"
            brought_back = study._replace(open_grade={"passed": is_last and grades[0][1]})
            remedy = f"bring it back and give its result as {_allowed(brought_back)}"
        looks.append(_Look([min(days)], says, remedy, is_run=False))
    return looks


def _overdue_problems(root: Path, study: _Study, tags: dict[str, date | None], main: str | None,
                      today: date) -> list[str]:
    """What is late in a study that is still registered, or makes its deadline one that cannot be trusted."""
    found = []
    for look in _looks(root, study, tags):
        days = [day for day in look.days if day <= today]
        if look.is_run:
            # Tags without a usable date are reported by _tag_problems. The second run after a crash
            # gets its own 14 days. Until it starts they count from its request, because an overdue
            # row would otherwise block the pull request that asks for it.
            if study.tags[1] not in tags and _asks_again(study.request):
                try:
                    days.append(_second_request_day(root, study, main, today))
                except ValueError as err:
                    found.append(str(err))
                    continue
        elif not days:
            found.append(f"{study.path(OPEN_GRADE)} is from a commit dated {look.days[0]}, which is in the future")
        if days and (today - max(days)).days > DAYS_TO_REPORT:
            found.append(f"{look.says}; its result was due within {DAYS_TO_REPORT} days of {max(days)} and it is still "
                         f"{REGISTERED}, so {look.remedy}")
    return found


def _new_row_problems(row: dict[str, str]) -> list[str]:
    found = []
    if row["status"] in FINAL:
        found.append(f"a new row must be {REGISTERED}, got {row['status']!r}")
    # A closed row may never show these two, and _closed_problems has then said so already.
    if row["visibility"] != "closed":
        found += [f"a new row must leave {column} blank" for column in ("result", "report") if row[column]]
    return found


def _change_problems(old: dict[str, str], row: dict[str, str]) -> list[str]:
    may_change = {"status", "result", "report"}
    if old["visibility"] == "closed":
        may_change.add("trials")
    found = []
    if old["visibility"] == "closed" and row["visibility"] == "open":
        may_change.update(("visibility", "title", *BLANK_WHEN_CLOSED))
        if row["status"] == REGISTERED:
            found.append(f"it was published while its status is still {REGISTERED}")
        if not row["report"]:
            found.append("it was published without a report")
    if old["status"] in FINAL and row["status"] == REGISTERED:
        found.append(f"the status went from {old['status']} back to {REGISTERED}")
    found += [f"the {column} was {old[column]!r} on {LEDGER_MAIN} and may be replaced, but not left blank"
              for column in ("result", "report") if old[column] and not row[column]]
    changed = [f"{_label(column)} changed from {old[column]!r} to {row[column]!r}, which is not allowed once a row "
               f"is on {LEDGER_MAIN}"
               for column in COLUMNS if row[column] != old[column] and column not in may_change]
    if changed:                                    # said once, however many columns changed
        changed[-1] += ("; this also happens when another row was merged first, and then see 'If another row or result "
                        "was merged before yours' in CONTRIBUTING.md")
    return found + changed
