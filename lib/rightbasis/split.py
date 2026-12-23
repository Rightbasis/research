"""Held-back years: prices after 2022 are kept for one final test of each idea.

Study code gets its prices only through this module, and is written against made-up data until
the bar is frozen. The order of work for one idea, where each file reaches main through a pull
request that the other person approves:

  open_data         prices up to the end of 2022, once the bar is frozen and in the ledger
  record_open       open_grade.json, the owner's result for the open years and the code behind it
  record_rebuild    rebuild.json, the other person's own version of the same numbers
  request           held_back_request.json, which names the exact code and the last day it may read
  data              the held-back prices, for that code and up to that day only
  record_held_back  held_back_grade.json

Before data returns any price it pushes the tag held-back/<name>, so that a run which was
started is on the public record even if nobody writes down a result. The same code may read
again, so the other person and any later reader can reproduce the run. Once its grade is committed
the held-back years are used up for any other code. If the first run crashed before any result,
a second request may name the error, and its run uses held-back/<name>.2. There is no third.

Once a run has its tag, the request at the tagged commit is the one that counts: the request on
main must still name the same code and the same last day.

This stops honest mistakes. It cannot stop someone who gets the prices another way. Its limits:

  - The hash covers studies/<name>/code/ only. Study code must not read files outside that
    folder, such as parameters or another study, and the person who approves looks for it.
  - "On main" means the main branch of the remote called origin in this copy. Someone who points
    origin at a copy of their own (git remote set-url) approves their own work.
  - Dates are read as US trading days, as the price index shows them. An index in UTC for a market
    east of UTC shows some prices a day early, and can so carry one across the seal.

The files are in studies/<name>/, next to bars/, with the study's code in studies/<name>/code/.
The other person's rebuild belongs in studies/<name>/rebuild/, because anything added to code/
changes its hash, and the code would then no longer be the code that was graded or approved.
"""

import json
import math
import os
import re
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from rightbasis.bars import (HELD_BACK_GRADE, LEDGER_MAIN, MAIN_REF, OPEN_GRADE, REBUILD, REMOTE, REQUEST, Bars,
                            GitError, _blob_id, _finite, _read_at, _ref_exists, run_git, run_tags)

SEAL = date(2022, 12, 31)                          # the last open day
FIRST_HELD_BACK = SEAL + timedelta(days=1)
# What Python and pytest write beside code they run. Anything else could be data the code reads.
WRITTEN_BY_PYTHON = re.compile(r"(.*/)?(__pycache__/[^/]+\.pyc"
                               r"|\.pytest_cache/(README\.md|CACHEDIR\.TAG|\.gitignore|v/cache/[a-z]+))")
# Made by the Mac or Windows by itself, so these are passed over, committed or not.
SYSTEM_FILES = {".DS_Store", "Thumbs.db", "desktop.ini"}
LINK, SUBMODULE = "120000", "160000"               # git's file modes
FILES_PER_COMMAND = 50                             # Windows limits the length of a command line

Fetch = Callable[[date, date], pd.DataFrame]       # first day, last day


class HeldBackRefused(RuntimeError):
    """A rule about the held-back years is not met. The message says what to do next."""


def _day(label: str, value: date) -> date:
    if not isinstance(value, date) or pd.isna(value):
        raise ValueError(f"{label} must be a date, got {value!r}")
    return value.date() if isinstance(value, datetime) else value


def _checked_end(value: date) -> date:
    end = _day("end", value)
    # Not today itself, because its last price may still change.
    if not SEAL < end < _today():
        raise ValueError(f"end must be after {SEAL}, the last open day, and before today, got {end}")
    return end


def _person(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"person must be a name, got {value!r}")
    return value.strip()


def _same_person(one: str, other: str) -> bool:
    return str(one).strip().casefold() == str(other).strip().casefold()


def _today() -> date:
    return datetime.now(timezone.utc).date()


def _rows_between(frame: pd.DataFrame, first: date, last: date) -> pd.DataFrame:
    """The rows dated first to last, both included, by the date the index itself shows."""
    index = frame.index
    if index.inferred_type == "date":
        index = pd.DatetimeIndex(index)
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError(f"fetch must return prices with dates as the index, got {type(index).__name__}")
    # Dropping the time zone keeps the local date; converting it could move a row across the seal.
    days = index.tz_localize(None).normalize()
    return frame[(days >= pd.Timestamp(first)) & (days <= pd.Timestamp(last))]


def _compare(bar: dict, open_grade: dict, results: dict) -> list[dict]:
    """The owner's number and the rebuilt one for every metric in the bar's criteria."""
    owners = {c["metric"]: c["value"] for c in open_grade["criteria"]}
    tolerance = bar["rebuild_tolerance"]
    rows = []
    for metric in dict.fromkeys(metric for metric, _, _ in bar["criteria"]):
        owner, rebuilt = _finite(owners.get(metric)), _finite(results.get(metric))
        difference = None
        if owner is not None and rebuilt is not None:
            difference = _finite(abs(rebuilt - owner) / (abs(owner) or 1.0))
        # isclose, because 0.505 against 0.5 comes out a hair above 1% in floating point.
        agrees = difference is not None and (difference <= tolerance
                                             or math.isclose(difference, tolerance, rel_tol=1e-9))
        rows.append({"metric": metric, "owner": owner, "rebuild": rebuilt, "difference": difference,
                     "agrees": agrees})
    return rows


def _one_per_name(paths: list[str]) -> dict[str, str]:
    """{the name in one normal form: the path as given}, without the system's own files.

    Git and a Mac may store an accent differently, and the normal form makes the two match."""
    names = {}
    for path in paths:
        if path.rsplit("/", 1)[-1] in SYSTEM_FILES:
            continue
        other = names.setdefault(unicodedata.normalize("NFC", path), path)
        if other != path:                          # ascii, because the two look the same when printed
            raise HeldBackRefused(f"{ascii(other)} and {ascii(path)} are the same name with an accent stored in two "
                                  "ways, and some disks can hold only one of them; rename one")
    return names


class HeldBack:
    """The held-back years for the bars in one folder: bars/ goes with studies/, and
    closed/bars/ with closed/studies/."""

    def __init__(self, bars: Bars):
        parent, _, last = bars.folder.rpartition("/")
        # A closed folder with another name could otherwise put private results in studies/.
        if last != "bars":
            raise ValueError(f"the bars must be in a folder called bars, such as closed/bars, got {bars.folder!r}")
        self.bars = bars
        self.studies = f"{parent}/studies" if parent else "studies"

    def open_data(self, name: str, fetch: Fetch, start: date) -> pd.DataFrame:
        """Prices from start to SEAL, once the bar is frozen and in the public ledger."""
        start = _day("start", start)
        if start > SEAL:
            raise ValueError(f"start must be on or before {SEAL}, the last open day, got {start}")
        self._bar(name)
        return _rows_between(fetch(start, SEAL), start, SEAL)

    def record_open(self, name: str, results: dict[str, float]) -> dict:
        """Grade the open years and write open_grade.json.

        It holds the hash of the code as committed here, and names the commits with an earlier
        grade, so that every reader sees when this was not the first try."""
        self._bar(name)
        self._refuse_repeat(name, OPEN_GRADE)
        earlier = self._earlier_grades(name)
        code = self._code_here(name)
        grade = {**self.bars.grade(name, results, "open"), "recorded": _today().isoformat(), "code": code,
                 "earlier_grades": earlier}
        self._write(name, OPEN_GRADE, grade)
        return grade

    def record_rebuild(self, name: str, person: str, results: dict[str, float]) -> dict:
        """Compare person's own version of the open years with the owner's; write rebuild.json."""
        person = _person(person)
        bar = self._bar(name)
        self._refuse_owner(bar, person)
        self._refuse_repeat(name, REBUILD)
        rows = _compare(bar, self._open_grade(name, self._main_commit()), results)
        rebuild = {"name": name, "fingerprint": self.bars.fingerprint(name), "person": person,
                   "recorded": _today().isoformat(), "tolerance": bar["rebuild_tolerance"], "comparison": rows,
                   "agrees": all(row["agrees"] for row in rows)}
        self._write(name, REBUILD, rebuild)
        return rebuild

    def request(self, name: str, person: str, end: date, after_error: str = "") -> Path:
        """Write held_back_request.json for the code as committed here, and return its path.

        end          the last day the run may read, before today (UTC); fixed here so that nobody
                     can extend it later
        after_error  the error that stopped the first run before any result; only for a second
                     run, whose code may differ from the code behind the open grade
        """
        person, end, after_error = _person(person), _checked_end(end), after_error.strip()
        self._bar(name, held_back=True)
        self._refuse_used(name)
        path = self._path(name, HELD_BACK_GRADE)
        if (self.bars.root / path).exists():
            raise HeldBackRefused(f"{path} already exists, so the held-back years are used up for {name!r}; "
                                  "report that result")
        code = self._code_here(name)
        first, second = run_tags(name)
        tags = self._remote_tags(name)
        if second in tags:
            raise HeldBackRefused(f"bar {name!r} has had both its runs and there is no third; report it as unfinished")
        if first in tags and not after_error:
            raise HeldBackRefused(f"the tag {first} shows that a run was started; if it crashed before any result, "
                                  "name the error in after_error, and otherwise record its result")
        if after_error and first not in tags:
            raise HeldBackRefused(f"there has been no run of {name!r} that could have failed; "
                                  "leave after_error empty")
        main = self._main_commit()
        grade = self._open_grade(name, main)
        known, day = {grade.get("code")}, _today().isoformat()
        if after_error:
            known.add(self._code_at_tag(name, first, tags[first]))
            earlier = self._read(name, REQUEST, main) if self._on_main(name, REQUEST) else {}
            if earlier.get("after_error"):
                # The days allowed for a second result are counted from this date, so replacing
                # the request must not start them again.
                day = earlier.get("date") or day
        else:
            self._refuse_ungraded_code(name, grade, code)
        request = {"name": name, "person": person, "date": day, "end": end.isoformat(), "code": code,
                   "code_changed": known != {code}, "tag": second if after_error else first,
                   "first_tag": first if after_error else None, "after_error": after_error}
        # A request may be replaced, because it counts only once a pull request has approved it.
        self._write(name, REQUEST, request, mode="wb")
        return self.bars.root / self._path(name, REQUEST)

    def data(self, name: str, fetch: Fetch) -> pd.DataFrame:
        """Prices from 2023-01-01 to the approved request's end, for the code in that request only.

        Pushes the tag that marks the run before it asks fetch for anything."""
        bar = self._bar(name, held_back=True)
        main = self._main_commit()
        grade = self._passed_and_rebuilt(name, bar, main)
        request, end = self._approved_request(name, main)
        self._refuse_other_than_graded(name, request)
        if not request.get("after_error"):
            # Checked again here, because the open grade may have been replaced since the request.
            self._refuse_ungraded_code(name, grade, request["code"])
        self._mark_run(name, request, main)
        return _rows_between(fetch(FIRST_HELD_BACK, end), FIRST_HELD_BACK, end)

    def record_held_back(self, name: str, results: dict[str, float]) -> dict:
        """Grade the held-back years and write held_back_grade.json, once the approved code has run."""
        self._bar(name, held_back=True)
        self._refuse_used(name)
        self._refuse_repeat(name, HELD_BACK_GRADE)
        request, end = self._approved_request(name, self._main_commit())
        tag, tags = self._tag_for(name, request), self._remote_tags(name)
        if tag not in tags:
            raise HeldBackRefused(f"the tag {tag} is not on the remote, so there has been no run to grade; "
                                  "run data first")
        self._refuse_other_run(name, tag, tags[tag], request)
        grade = {**self.bars.grade(name, results, "held_back"), "recorded": _today().isoformat(), "tag": tag,
                 "end": end.isoformat(), "code": request["code"], "after_error": request.get("after_error")}
        self._write(name, HELD_BACK_GRADE, grade)
        return grade

    # ---- conditions ----

    def _bar(self, name: str, held_back: bool = False) -> dict:
        """The frozen bar. held_back: refuse one that has no held-back years."""
        bar = self.bars.require_ready(name)
        if held_back and bar["basis"] != "held_back":
            raise HeldBackRefused(f"bar {name!r} has basis {bar['basis']}, so it has no held-back years; "
                                  "report its open years only")
        return bar

    def _refuse_owner(self, bar: dict, person: str) -> None:
        if _same_person(bar["owner"], person):
            raise HeldBackRefused(f"{person!r} owns bar {bar['name']!r}, so the other person must do the rebuild")

    def _open_grade(self, name: str, main: str) -> dict:
        grade = self._read(name, OPEN_GRADE, main)
        if grade.get("fingerprint") != self.bars.fingerprint(name):
            raise HeldBackRefused(f"{self._path(name, OPEN_GRADE)} was graded against a different version of the bar; "
                                  "restore the bar it was graded against")
        return grade

    def _earlier_grades(self, name: str) -> list[str]:
        """The commits up to HEAD or main that brought or changed the open grade, oldest first.

        HEAD holds a failed grade committed on this branch only, and main one that was merged and
        taken out again since the branch was made.
        Merge commits are left out, because the commit that they bring in is listed itself. A
        grade written inside a merge commit, to settle a conflict, is therefore not listed.
        Plain git log would list it, but can lose an earlier grade when a branch that never had
        that grade is merged."""
        return self._commits_with(name, OPEN_GRADE, "--no-merges")

    def _commits_with(self, name: str, file: str, *options: str) -> list[str]:
        """The commits up to HEAD or main that brought or changed the file, oldest first."""
        if run_git(self.bars.root, "rev-parse", "--is-shallow-repository").strip() == b"true":
            raise HeldBackRefused("this clone does not have the full history, so an earlier grade could go unseen; "
                                  "run git fetch --unshallow")
        path = self._path(name, file)
        commits = run_git(self.bars.root, "rev-list", "--topo-order", "--reverse", "--full-history", *options,
                          "HEAD", MAIN_REF, "--", path).decode().split()
        return [commit for commit in commits if _blob_id(self.bars.root, commit, path) is not None]

    def _refuse_other_than_graded(self, name: str, request: dict) -> None:
        """Once there is a held-back grade, only its own run may be repeated, which shows nothing new.

        The first grade counts, so that a later one cannot make room for other code."""
        commits = self._commits_with(name, HELD_BACK_GRADE)
        if not commits:
            return
        grade = self._read(name, HELD_BACK_GRADE, commits[0], where=f"commit {commits[0]}")
        if (grade.get("code"), grade.get("end")) != (request["code"], request["end"]):
            raise HeldBackRefused(f"{self._path(name, HELD_BACK_GRADE)} was committed, and the held-back years are "
                                  "used only once, so only the code and the last day of that grade may run again; "
                                  "report that result")

    def _refuse_used(self, name: str) -> None:
        """Refuse once a held-back grade was committed, even if it was taken out since."""
        if self._commits_with(name, HELD_BACK_GRADE):
            raise HeldBackRefused(f"{self._path(name, HELD_BACK_GRADE)} was committed, and the held-back years are "
                                  "used only once, so bring the file back if it was taken out, and report that result")

    def _refuse_ungraded_code(self, name: str, grade: dict, code: str) -> None:
        if grade.get("code") != code:
            raise HeldBackRefused(f"the open grade of {name!r} on {LEDGER_MAIN} was made with other code; "
                                  f"{self._how_to_replace(name, OPEN_GRADE)}")

    def _approved_request(self, name: str, main: str) -> tuple[dict, date]:
        """The request on main and its last day, if the code here is the code it approves."""
        request = self._read(name, REQUEST, main)
        try:
            end = _checked_end(date.fromisoformat(request.get("end")))
        except (TypeError, ValueError):
            raise HeldBackRefused(f"{self._path(name, REQUEST)} on {LEDGER_MAIN} has no proper end date, got "
                                  f"{request.get('end')!r}; make a new request whose end is after {SEAL} and before "
                                  "the day it is made") from None
        if self._code_here(name) != request.get("code"):
            raise HeldBackRefused(f"the code for {name!r} here differs from the code in the approved request; "
                                  "restore the approved code")
        return request, end

    def _passed_and_rebuilt(self, name: str, bar: dict, main: str) -> dict:
        """The open grade on main, if it passed and the other person's rebuild agrees with it."""
        grade = self._open_grade(name, main)
        if grade.get("passed") is not True:
            raise HeldBackRefused(f"bar {name!r} did not pass its open years, so the held-back years stay closed; "
                                  "report the open result")
        rebuild = self._read(name, REBUILD, main)
        self._refuse_owner(bar, _person(rebuild.get("person")))
        # Compared again here, because the open grade may have been replaced since the rebuild.
        rebuilt = {row["metric"]: row["rebuild"] for row in rebuild.get("comparison", [])}
        if rebuild.get("agrees") is not True or not all(r["agrees"] for r in _compare(bar, grade, rebuilt)):
            raise HeldBackRefused(f"the rebuild of {name!r} does not agree with the open grade on {LEDGER_MAIN}; "
                                  "find the reason for the difference first")
        return grade

    def _refuse_repeat(self, name: str, file: str) -> None:
        path = self._path(name, file)
        if not self._on_main(name, file):
            if (self.bars.root / path).exists():
                raise HeldBackRefused(f"{path} exists here but is not on {LEDGER_MAIN}; delete the local file to "
                                      "record it again")
            return
        raise HeldBackRefused(f"{path} already exists and is not overwritten; for a repeat, "
                              f"{self._how_to_replace(name, file)}")

    def _how_to_replace(self, name: str, file: str) -> str:
        again = "grade the open years" if file == OPEN_GRADE else "do the rebuild"
        return (f"take {self._path(name, file)} out through a pull request that explains why, {again} again with the "
                "present code, merge the new file, and have the repeat counted and explained in the report")

    # ---- the code and the tags ----

    def _code_at(self, name: str, commit: str) -> str | None:
        """Git's hash of the study's code folder at commit, or None if it is not there."""
        try:
            listed = run_git(self.bars.root, "ls-tree", commit, "--", self._path(name, "code")).split()
        except GitError:
            if _ref_exists(self.bars.root, commit):
                raise                              # a fault, which must not read as "no code there"
            return None
        return listed[2].decode() if listed and listed[1] == b"tree" else None

    def _code_here(self, name: str) -> str:
        """The hash of the code folder, which must hold exactly what is committed.

        The files are compared one by one. git status is not asked, because it can be told to
        pass over a file, and it finds a folder whose letter case has changed."""
        folder = self._path(name, "code")
        code = self._code_at(name, "HEAD")
        committed = self._committed_files(folder) if code else {}
        here = self._files_here(folder)
        if not committed and not here:
            raise HeldBackRefused(f"{folder} is missing or empty; put the study's code there and commit it")
        for file in sorted(here.keys() - committed.keys()):
            if not WRITTEN_BY_PYTHON.fullmatch(file):
                raise HeldBackRefused(f"{file} is not committed; move it outside {folder} if it is output, and "
                                      "commit it only if the code needs it, because adding a file to "
                                      f"{folder} changes its hash")
        for file in sorted(committed.keys() - here.keys()):
            raise HeldBackRefused(f"{file} is missing here; restore it, or commit its removal, which changes the hash "
                                  f"of {folder}")
        for file in self._edited(committed, here):
            raise HeldBackRefused(f"{file} has changes that are not committed; restore it, or commit them, which "
                                  f"changes the hash of {folder}")
        if code is None:
            raise HeldBackRefused(f"{folder} holds no code; put the study's code there and commit it")
        return code

    def _committed_files(self, folder: str) -> dict[str, str]:
        """{file: git's id} for the folder at HEAD. Refuses what the folder's hash does not cover."""
        blobs = {}
        for entry in run_git(self.bars.root, "ls-tree", "-r", "-z", "HEAD", "--", folder).split(b"\0")[:-1]:
            about, path = os.fsdecode(entry).split("\t", 1)
            mode, _, blob = about.split()
            if mode in (LINK, SUBMODULE):
                what = "a link" if mode == LINK else "another git repo"
                raise HeldBackRefused(f"{path} is {what}, so the hash of {folder} does not cover its content; "
                                      "put the files themselves there")
            blobs[path] = blob
        return {name: blobs[path] for name, path in _one_per_name(list(blobs)).items()}

    def _files_here(self, folder: str) -> dict[str, str]:
        """{file: its path on this disk} for the folder, spelled exactly as given."""
        path = self.bars.root
        for part in folder.split("/"):
            names = os.listdir(path)
            if part not in names:
                other = next((name for name in names if name.casefold() == part.casefold()), None)
                if other is not None:
                    raise HeldBackRefused(f"{folder} is spelled with {other!r} on this disk; rename it to {part!r}")
                return {}
            path = path / part
            if path.is_symlink():
                raise HeldBackRefused(f"{part} in {folder} is a link here; put the folder itself there")
            if not path.is_dir():
                return {}
        files, folders = [], [path]
        while folders:
            for item in os.scandir(folders.pop()):
                shown = Path(item.path).relative_to(self.bars.root).as_posix()
                if item.is_symlink():
                    raise HeldBackRefused(f"{shown} is a link here; put the file itself there")
                if item.is_dir():
                    folders.append(Path(item.path))
                else:
                    files.append(shown)
        return _one_per_name(files)

    def _edited(self, committed: dict[str, str], here: dict[str, str]) -> list[str]:
        """The committed files whose content here is different."""
        # Git's own rules for line endings come first, so that a Windows copy is not refused. A
        # file those rules would convert, but which was committed unconverted, matches as it is.
        left = sorted(committed)
        for options in ([], ["--no-filters"]):
            ids = []
            for start in range(0, len(left), FILES_PER_COMMAND):
                paths = [here[file] for file in left[start:start + FILES_PER_COMMAND]]
                ids += run_git(self.bars.root, "hash-object", *options, "--", *paths).decode().split()
            left = [file for file, blob in zip(left, ids, strict=True) if blob != committed[file]]
        return left

    def _tag_for(self, name: str, request: dict) -> str:
        first, second = run_tags(name)
        return second if request.get("after_error") else first

    def _remote_tags(self, name: str) -> dict[str, str]:
        """{tag: id} for this bar's tags on the remote. Local tags are never read."""
        refs = [f"refs/tags/{tag}" for tag in run_tags(name)]
        listed = self._ask_remote("ls-remote", REMOTE, *refs).decode().split()
        found = dict(zip(listed[1::2], listed[::2]))
        return {ref.removeprefix("refs/tags/"): found[ref] for ref in refs if ref in found}

    def _mark_run(self, name: str, request: dict, main: str) -> None:
        """Make sure the run's tag is on the remote and points at the approved code."""
        first, _ = run_tags(name)
        tag = self._tag_for(name, request)
        tags = self._remote_tags(name)
        if tag != first and first not in tags:
            raise HeldBackRefused(f"the request is for a second run, but the first run's tag {first} is not on the "
                                  "remote; restore that tag")
        if tag not in tags:
            # Checked before the push, because a tag on the wrong code would use up the run.
            if self._code_at(name, main) != request["code"]:
                raise HeldBackRefused(f"the code for {name!r} on {LEDGER_MAIN} is not the code in the approved "
                                      "request; make a new request for the present code")
            failure = "the push seemed to work"
            try:
                run_git(self.bars.root, "push", "--quiet", "--no-follow-tags", REMOTE,
                        f"{main}:refs/tags/{tag}")
            except GitError as err:                # perhaps someone else pushed it first
                failure = " ".join(str(err).split())
            tags = self._remote_tags(name)
            if tag not in tags:
                raise HeldBackRefused(f"the tag {tag} did not reach the remote, so no prices were read; "
                                      f"try again when it can be pushed (git said: {failure})")
        self._refuse_other_run(name, tag, tags[tag], request)

    def _code_at_tag(self, name: str, tag: str, commit: str) -> str | None:
        # Fetched by name, because the tagged commit may not be in this copy yet.
        self._ask_remote("fetch", "--quiet", "--no-tags", REMOTE, f"refs/tags/{tag}")
        return self._code_at(name, commit)

    def _refuse_other_run(self, name: str, tag: str, commit: str, request: dict) -> None:
        """Refuse unless the run marked by the tag had the code and the end that request names."""
        if self._code_at_tag(name, tag, commit) != request["code"]:
            then = ("if that run crashed before any result, make a second request that names the error in after_error"
                    if tag == run_tags(name)[0] else "there is no third run, so report it as unfinished")
            raise HeldBackRefused(f"the tag {tag} marks a run with different code; {then}")
        marked = self._read(name, REQUEST, commit, where=f"the commit tagged {tag}")
        for field in ("code", "end"):
            if marked.get(field) != request[field]:
                raise HeldBackRefused(f"the run marked by the tag {tag} was approved with a different {field}, "
                                      f"{marked.get(field)!r}; put that request back on {LEDGER_MAIN} through a "
                                      "pull request")

    def _ask_remote(self, *args: str) -> bytes:
        try:
            return run_git(self.bars.root, *args)
        except GitError as err:
            raise HeldBackRefused("the tags on the remote could not be read, so try again when it can be reached "
                                  f"(git said: {' '.join(str(err).split())})") from err

    # ---- files ----

    def _path(self, name: str, file: str) -> str:
        return f"{self.studies}/{name}/{file}"

    def _main_commit(self) -> str:
        return run_git(self.bars.root, "rev-parse", MAIN_REF).decode().strip()

    def _on_main(self, name: str, file: str) -> bool:
        return _blob_id(self.bars.root, MAIN_REF, self._path(name, file)) is not None

    def _read(self, name: str, file: str, commit: str, where: str = LEDGER_MAIN) -> dict:
        """The approved file at commit, called where in messages. The working copy is never read."""
        path = self._path(name, file)
        content = _read_at(self.bars.root, commit, path)
        if content is None:
            raise HeldBackRefused(f"{path} is not on {where}; have it approved and merged first")
        try:
            record = json.loads(content)
        except ValueError:
            record = None
        if not isinstance(record, dict):
            raise HeldBackRefused(f"{path} on {where} cannot be read as a record; "
                                  "restore the file as it was written")
        return record

    def _write(self, name: str, file: str, record: dict, mode: str = "xb") -> None:
        path = self.bars.root / self._path(name, file)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        with open(path, mode) as f:                # bytes, so Windows cannot change the line ends
            f.write(content.encode("utf-8"))
