"""Tests for rightbasis.split. Temporary repos with a bare folder as the remote; no network."""

import json
import shutil
from datetime import date, datetime

import pandas as pd
import pytest
from helpers import GOOD, clone, commit, copy_repo, git, make_ready, merge, register

from rightbasis import split
from rightbasis.bars import Bars, GitError, NotFrozen, NotInLedger
from rightbasis.split import SEAL, HeldBack, HeldBackRefused

STUDY = "studies/idea-one"
TAG = "held-back/idea-one"
END = date(2024, 6, 28)
HELD_BACK_FILES = ["open_grade.json", "rebuild.json", "held_back_request.json"]


class Prices:
    """A price source that notes what it was asked for and always returns 2020 to 2025."""

    def __init__(self, zone=None):
        self.calls = []
        days = pd.date_range("2020-01-01", "2025-12-31", freq="D", tz=zone)
        self.frame = pd.DataFrame({"close": range(len(days))}, index=days)

    def __call__(self, first, last):
        self.calls.append((first, last))
        return self.frame


def write_code(repo, text="print('v1')\n", study=STUDY):
    folder = repo / study / "code"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.py").write_bytes(text.encode("utf-8"))


def code_hash(repo):
    return git(repo, "rev-parse", f"HEAD:{STUDY}/code")


def approve(repo, bars=None, **bar_changes):
    """Everything data() needs, merged to main."""
    bars = bars or Bars(repo)
    held = HeldBack(bars)
    make_ready(bars, **bar_changes)
    write_code(repo, study=f"{held.studies}/idea-one")
    commit(repo)
    held.record_open("idea-one", GOOD)
    merge(repo)
    held.record_rebuild("idea-one", "second", GOOD)
    held.request("idea-one", "first", END)
    merge(repo)
    return held


@pytest.fixture(scope="module")
def approved_once(make_repo, tmp_path_factory):
    repo = make_repo(tmp_path_factory.mktemp("approved") / "public")
    approve(repo)
    return repo.parent


@pytest.fixture
def held(repo, approved_once):
    """An approved repo. Built once and copied, because it takes about twenty git commands."""
    shutil.rmtree(repo.parent)
    return HeldBack(Bars(copy_repo(approved_once, repo.parent)))


def merge_head(repo):
    git(repo, "push", "--quiet", "origin", "HEAD:main")


def change_on_main(repo, file, **changes):
    path = repo / STUDY / file
    content = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**content, **changes}), encoding="utf-8")
    merge(repo)


def remote_tags(repo):
    """{tag name: commit} as the remote has them."""
    lines = git(repo, "ls-remote", "--tags", "origin").splitlines()
    return {ref.removeprefix("refs/tags/"): commit_id for commit_id, ref in map(str.split, lines)}


def assert_refused(held, match, repo=None):
    """data() refuses, asks for no prices and leaves no new mark."""
    repo = repo or held.bars.root
    prices, before = Prices(), remote_tags(repo)
    with pytest.raises(HeldBackRefused, match=match) as refusal:
        held.data("idea-one", prices)
    assert "\n" not in str(refusal.value)
    assert prices.calls == [] and remote_tags(repo) == before


# ---- open years ----

def test_open_data_needs_a_frozen_bar_and_a_ledger_row(repo):
    bars, prices = Bars(repo), Prices()
    held = HeldBack(bars)
    register(bars)
    with pytest.raises(NotFrozen):
        held.open_data("idea-one", prices, date(2020, 1, 1))
    merge(repo)
    with pytest.raises(NotInLedger):
        held.open_data("idea-one", prices, date(2020, 1, 1))
    assert prices.calls == []


def test_open_data_never_fetches_past_the_seal(repo):
    make_ready(Bars(repo))
    prices = Prices()
    HeldBack(Bars(repo)).open_data("idea-one", prices, date(2021, 1, 1))
    assert prices.calls == [(date(2021, 1, 1), date(2022, 12, 31))]


@pytest.mark.parametrize("zone", [None, "UTC", "America/New_York", "Asia/Tokyo"])
def test_later_rows_are_dropped(repo, zone):
    make_ready(Bars(repo))
    got = HeldBack(Bars(repo)).open_data("idea-one", Prices(zone), date(2021, 1, 1))
    assert [str(day.date()) for day in (got.index[0], got.index[-1])] == ["2021-01-01", "2022-12-31"]
    assert str(got.index.tz) == str(zone)


def test_open_data_refuses_a_start_after_the_seal(repo):
    with pytest.raises(ValueError, match="start"):
        HeldBack(Bars(repo)).open_data("idea-one", Prices(), date(2023, 1, 1))


def test_rows_during_the_last_day_are_kept_and_plain_dates_work():
    hours = pd.DataFrame({"close": [1, 2, 3]}, index=pd.to_datetime(
        ["2022-12-31 00:00", "2022-12-31 23:59", "2023-01-01 00:00"]))
    assert list(split._rows_between(hours, date(2022, 1, 1), SEAL)["close"]) == [1, 2]
    days = pd.DataFrame({"close": [1, 2]}, index=[date(2022, 12, 31), date(2023, 1, 1)])
    assert list(split._rows_between(days, date(2022, 1, 1), SEAL)["close"]) == [1]


def test_prices_without_dates_are_refused():
    # row numbers would otherwise be read as moments in 1970
    with pytest.raises(ValueError, match="index"):
        split._rows_between(pd.DataFrame({"close": [1, 2]}), date(1960, 1, 1), SEAL)


# ---- recording the open years and the rebuild ----

def test_record_open_writes_the_grade(repo):
    make_ready(Bars(repo))
    write_code(repo)
    commit(repo)
    returned = HeldBack(Bars(repo)).record_open("idea-one", GOOD)
    raw = (repo / STUDY / "open_grade.json").read_bytes()
    assert returned["passed"] is True and returned["window"] == "open"
    assert returned["code"] == code_hash(repo)
    assert returned["earlier_grades"] == []
    assert raw == (json.dumps(returned, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def test_record_open_needs_committed_code(repo):
    make_ready(Bars(repo))
    held = HeldBack(Bars(repo))
    code = repo / STUDY / "code"
    with pytest.raises(HeldBackRefused, match="missing or empty"):
        held.record_open("idea-one", GOOD)
    code.mkdir(parents=True)
    with pytest.raises(HeldBackRefused, match="missing or empty"):
        held.record_open("idea-one", GOOD)
    write_code(repo)
    with pytest.raises(HeldBackRefused, match="not committed"):
        held.record_open("idea-one", GOOD)
    assert not (repo / STUDY / "open_grade.json").exists()


def test_earlier_grades_are_listed_once_each_and_oldest_first(held, repo):
    # each change reaches main through a merge commit, which must not count as one more grade
    def through_a_branch(change):
        git(repo, "switch", "--quiet", "-c", "change")
        change()
        commit(repo)
        made = git(repo, "rev-parse", "HEAD")
        git(repo, "switch", "--quiet", "main")
        git(repo, "merge", "--quiet", "--no-ff", "--no-edit", "change")
        git(repo, "push", "--quiet", "origin", "main")
        git(repo, "branch", "--quiet", "-D", "change")
        return made

    grade = repo / STUDY / "open_grade.json"
    first = git(repo, "log", "-1", "--format=%H", "--", str(grade))
    through_a_branch(grade.unlink)
    second = through_a_branch(lambda: held.record_open("idea-one", {"edge": 0.1}))
    through_a_branch(grade.unlink)
    assert held.record_open("idea-one", GOOD)["earlier_grades"] == [first, second]


def test_an_earlier_grade_is_found_from_a_branch_that_never_had_it(held, repo):
    grade = repo / STUDY / "open_grade.json"
    first = git(repo, "log", "-1", "--format=%H", "--", str(grade))
    git(repo, "branch", "old", f"{first}~1")
    grade.unlink()
    merge(repo)
    git(repo, "switch", "--quiet", "old")
    held.record_open("idea-one", {"edge": 0.1})
    commit(repo)
    second = git(repo, "rev-parse", "HEAD")
    git(repo, "switch", "--quiet", "main")
    git(repo, "merge", "--quiet", "--no-ff", "--no-edit", "old")
    git(repo, "push", "--quiet", "origin", "main")
    # why earlier_grades does not use plain git log: it follows the branch only, and loses the first grade
    assert git(repo, "log", "--format=%H", "--", str(grade)).split() == [second]
    grade.unlink()
    merge(repo)
    assert held.record_open("idea-one", GOOD)["earlier_grades"] == [first, second]


def test_a_grade_that_main_took_out_is_listed_on_a_branch_that_is_behind(held, repo):
    grade = repo / STUDY / "open_grade.json"
    first = git(repo, "log", "-1", "--format=%H", "--", str(grade))
    git(repo, "branch", "behind", f"{first}~1")
    grade.unlink()
    merge(repo)
    git(repo, "switch", "--quiet", "behind")
    assert held.record_open("idea-one", GOOD)["earlier_grades"] == [first]


def test_a_failed_grade_that_never_reached_main_is_listed_once_committed(repo):
    make_ready(Bars(repo))
    write_code(repo)
    commit(repo)
    held = HeldBack(Bars(repo))
    held.record_open("idea-one", {"edge": 0.1})
    commit(repo)
    failed = git(repo, "rev-parse", "HEAD")
    (repo / STUDY / "open_grade.json").unlink()
    assert held.record_open("idea-one", GOOD)["earlier_grades"] == [failed]


def test_record_open_refuses_a_shallow_clone(repo):
    make_ready(Bars(repo))
    write_code(repo)
    merge(repo)
    copy = repo.parent / "shallow"
    git(repo.parent, "clone", "--quiet", "--depth", "1", (repo.parent / "origin.git").as_uri(), str(copy))
    held = HeldBack(Bars(copy))
    with pytest.raises(HeldBackRefused, match="git fetch --unshallow"):
        held.record_open("idea-one", GOOD)
    assert not (copy / STUDY / "open_grade.json").exists()
    git(copy, "fetch", "--quiet", "--unshallow")
    assert held.record_open("idea-one", GOOD)["earlier_grades"] == []


def test_a_file_that_was_never_merged_can_simply_be_deleted(repo):
    make_ready(Bars(repo))
    write_code(repo)
    commit(repo)
    held = HeldBack(Bars(repo))
    held.record_open("idea-one", {"edge": 0.1})
    with pytest.raises(HeldBackRefused, match="not on origin/main.* delete the local file") as refusal:
        held.record_open("idea-one", GOOD)
    assert "pull request" not in str(refusal.value)
    (repo / STUDY / "open_grade.json").unlink()
    assert held.record_open("idea-one", GOOD)["passed"] is True


def rebuild(repo, results, person="second", **bar_changes):
    bars = Bars(repo)
    make_ready(bars, **bar_changes)
    held = HeldBack(bars)
    write_code(repo)
    commit(repo)
    held.record_open("idea-one", GOOD)
    merge(repo)
    return held.record_rebuild("idea-one", person, results)


def test_rebuild_inside_tolerance_agrees(repo):
    # 0.505 is exactly 1% from 0.5 on paper and a hair more in floating point
    assert rebuild(repo, {"edge": 0.505, "late_fills": 0.01})["agrees"] is True


@pytest.mark.parametrize("results", [
    {"edge": 0.506, "late_fills": 0.0},             # relative to the owner's 0.5
    {"edge": 0.5, "late_fills": 0.011},             # absolute, since the owner's number is 0
    {"edge": 0.5}, {"edge": 0.5, "late_fills": float("nan")}, {"edge": float("inf"), "late_fills": 0.0}])
def test_rebuild_outside_tolerance_disagrees(repo, results):
    assert rebuild(repo, results)["agrees"] is False
    json.loads((repo / STUDY / "rebuild.json").read_text(encoding="utf-8"),
               parse_constant=lambda word: pytest.fail(f"{word} is not JSON"))


def test_a_missing_owner_number_disagrees(repo):
    bars = Bars(repo)
    make_ready(bars)
    held = HeldBack(bars)
    write_code(repo)
    commit(repo)
    held.record_open("idea-one", {"edge": 0.5})
    merge(repo)
    assert held.record_rebuild("idea-one", "second", GOOD)["agrees"] is False


@pytest.mark.parametrize("person", ["first", " First ", "FIRST"])
def test_owner_cannot_rebuild_their_own(repo, person):
    with pytest.raises(HeldBackRefused, match="other person"):
        rebuild(repo, GOOD, person)
    assert not (repo / STUDY / "rebuild.json").exists()


def test_rebuild_needs_the_open_grade_on_main(repo):
    make_ready(Bars(repo))
    held = HeldBack(Bars(repo))
    write_code(repo)
    commit(repo)
    held.record_open("idea-one", GOOD)
    with pytest.raises(HeldBackRefused, match="open_grade.json"):
        held.record_rebuild("idea-one", "second", GOOD)


def test_a_record_is_never_overwritten(held, repo):
    held.data("idea-one", Prices())
    held.record_held_back("idea-one", GOOD)
    calls = [lambda: held.record_open("idea-one", GOOD), lambda: held.record_rebuild("idea-one", "second", GOOD),
             lambda: held.record_held_back("idea-one", GOOD)]
    with pytest.raises(HeldBackRefused, match="delete the local file"):
        held.record_held_back("idea-one", GOOD)
    merge(repo)
    words = ["counted and explained in the report"] * 2 + ["used only once.*report that result"]
    for call, match in zip(calls, words):
        with pytest.raises(HeldBackRefused, match=match):
            call()
    for file in ("open_grade.json", "rebuild.json", "held_back_grade.json"):
        (repo / STUDY / file).unlink()              # still on main, so the name is still taken
    for call, match in zip(calls, words):
        with pytest.raises(HeldBackRefused, match=match):
            call()


# ---- what data needs ----

def test_data_returns_only_the_held_back_years(held):
    prices = Prices("America/New_York")
    got = held.data("idea-one", prices)
    assert prices.calls == [(date(2023, 1, 1), END)]
    assert [str(day.date()) for day in (got.index[0], got.index[-1])] == ["2023-01-01", "2024-06-28"]


@pytest.mark.parametrize("end", [None, "", "June 2024", 20240628, "2022-12-31", "9999-01-01"])
def test_data_needs_a_proper_end_in_the_request(held, repo, end):
    change_on_main(repo, "held_back_request.json", end=end)
    assert_refused(held, "no proper end date")


def test_data_needs_an_end_before_today(held, monkeypatch):
    monkeypatch.setattr(split, "_today", lambda: END)
    assert_refused(held, "no proper end date")


def test_data_needs_an_open_grade_made_with_the_approved_code(held, repo):
    # the open grade was replaced after the request
    change_on_main(repo, "open_grade.json", code="0" * 40)
    assert_refused(held, "grade the open years again")


def test_data_needs_a_frozen_bar(held, repo):
    path = repo / "bars" / "idea-one.json"
    path.write_text(path.read_text(encoding="utf-8").replace("0.25", "0.02"), encoding="utf-8")
    prices = Prices()
    with pytest.raises(NotFrozen):
        held.data("idea-one", prices)
    assert prices.calls == [] and remote_tags(repo) == {}


@pytest.mark.parametrize("file", HELD_BACK_FILES)
def test_data_needs_each_file_on_main(held, repo, file):
    path = repo / STUDY / file
    content = path.read_bytes()
    path.unlink()
    merge(repo)
    path.write_bytes(content)                       # here, but not approved
    assert_refused(held, file)


@pytest.mark.parametrize("file", HELD_BACK_FILES)
def test_data_needs_readable_files(held, repo, file):
    (repo / STUDY / file).write_text("<<<<<<< ours", encoding="utf-8")
    merge(repo)
    assert_refused(held, file)


@pytest.mark.parametrize("passed", [False, None, "true"])
def test_data_needs_a_passed_open_grade(held, repo, passed):
    change_on_main(repo, "open_grade.json", passed=passed)
    assert_refused(held, "did not pass")


def test_data_needs_an_open_grade_of_this_bar(held, repo):
    change_on_main(repo, "open_grade.json", fingerprint="0" * 64)
    assert_refused(held, "different version of the bar")


def test_data_needs_a_rebuild_that_agrees(held, repo):
    change_on_main(repo, "rebuild.json", agrees=False)
    assert_refused(held, "does not agree")


def test_data_needs_a_rebuild_of_the_present_open_grade(held, repo):
    # the open grade was replaced after the rebuild, so the two were never compared
    (repo / STUDY / "open_grade.json").unlink()
    merge(repo)
    held.record_open("idea-one", {"edge": 0.9, "late_fills": 0.0})
    merge(repo)
    assert_refused(held, "does not agree")


def test_data_needs_a_rebuild_by_someone_else(held, repo):
    change_on_main(repo, "rebuild.json", person=" First")
    assert_refused(held, "other person")


# ---- the mark ----

def test_tag_is_pushed_before_fetch_is_called(held, repo):
    seen = []

    def fetch(first, last):
        seen.append(remote_tags(repo))
        return Prices()(first, last)

    held.data("idea-one", fetch)
    assert seen == [{TAG: git(repo, "rev-parse", "origin/main")}]


def test_failed_tag_push_returns_no_data(held, repo):
    hook = repo.parent / "origin.git" / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\necho no tags today >&2\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    assert_refused(held, "no tags today")


def test_a_local_tag_does_not_count(held, repo):
    git(repo, "tag", TAG)
    with pytest.raises(HeldBackRefused, match="run data"):
        held.record_held_back("idea-one", GOOD)
    held.data("idea-one", Prices())
    assert list(remote_tags(repo)) == [TAG]


def test_same_code_may_read_again(held, repo):
    held.data("idea-one", Prices())
    first = remote_tags(repo)
    (repo / "notes.txt").write_text("main moves on", encoding="utf-8")
    merge(repo)
    other = HeldBack(Bars(clone(repo)))
    for reader in (held, other):
        assert len(reader.data("idea-one", Prices()))
    assert remote_tags(repo) == first


def test_same_code_may_read_again_after_a_squash_merge(repo):
    bars = Bars(repo)
    make_ready(bars)
    held = HeldBack(bars)
    write_code(repo)
    commit(repo)
    held.record_open("idea-one", GOOD)
    merge(repo)
    git(repo, "switch", "--quiet", "-c", "run")
    write_code(repo, "print('try')\n")
    commit(repo)
    write_code(repo)
    commit(repo)
    held.record_rebuild("idea-one", "second", GOOD)
    held.request("idea-one", "first", END)
    commit(repo)
    git(repo, "push", "--quiet", "origin", "run")
    other = clone(repo)
    git(other, "merge", "--quiet", "--squash", "origin/run")
    merge(other)
    # the first reader is still on the branch, whose commits never reached main
    assert len(held.data("idea-one", Prices()))
    assert len(HeldBack(Bars(other)).data("idea-one", Prices()))
    assert list(remote_tags(repo)) == [TAG]


@pytest.mark.parametrize("already_read", [False, True])
def test_changed_code_is_refused(held, repo, already_read):
    if already_read:
        held.data("idea-one", Prices())
    write_code(repo, "print('v2')\n")
    assert_refused(held, "not committed")
    commit(repo)
    assert_refused(held, "differs from the code in the approved request")
    git(repo, "push", "--quiet", "origin", "HEAD:main")
    assert_refused(held, "differs from the code in the approved request")


def test_code_changed_on_main_leaves_no_mark(held, repo):
    # this copy still has the approved code, but the tag would point at the changed code
    other = clone(repo)
    write_code(other, "print('v2')\n")
    merge(other)
    assert_refused(held, "on origin/main")


def approve_other_code_by_hand(repo):
    """The open grade and the request both name new code, though the first run is already marked."""
    write_code(repo, "print('v2')\n")
    commit(repo)
    for file in ("open_grade.json", "held_back_request.json"):
        change_on_main(repo, file, code=code_hash(repo))


def test_a_run_with_other_code_blocks_a_request_approved_later(held, repo):
    held.data("idea-one", Prices())
    approve_other_code_by_hand(repo)
    assert_refused(held, "after_error")


def test_end_moved_on_main_after_the_run_is_refused(held, repo):
    held.data("idea-one", Prices())
    change_on_main(repo, "held_back_request.json", end="2024-09-30")
    assert_refused(held, "different end")
    with pytest.raises(HeldBackRefused, match="different end"):
        held.record_held_back("idea-one", GOOD)
    assert not (repo / STUDY / "held_back_grade.json").exists()


def test_a_request_written_before_the_run_and_merged_after_it_is_refused(held, repo):
    git(repo, "switch", "--quiet", "-c", "late")
    held.request("idea-one", "first", date(2024, 9, 30))
    commit(repo)
    git(repo, "push", "--quiet", "origin", "late")
    git(repo, "switch", "--quiet", "main")
    first = held.data("idea-one", Prices())
    other = clone(repo)
    reader = HeldBack(Bars(other))
    pd.testing.assert_frame_equal(reader.data("idea-one", Prices()), first)
    git(other, "merge", "--quiet", "origin/late")
    git(other, "push", "--quiet", "origin", "HEAD:main")
    assert_refused(reader, "different end")
    assert_refused(held, "different end")


def test_a_second_run_is_held_to_its_own_request(held, repo):
    held.data("idea-one", Prices())
    held.request("idea-one", "first", date(2024, 5, 31), after_error="KeyError: close")
    merge(repo)
    prices = Prices()
    for _ in range(2):
        held.data("idea-one", prices)
    assert prices.calls == [(date(2023, 1, 1), date(2024, 5, 31))] * 2
    change_on_main(repo, "held_back_request.json", end="2024-09-30")
    assert_refused(held, "different end")


@pytest.mark.parametrize("same_code", [True, False])
def test_someone_else_pushes_the_tag_first(held, repo, monkeypatch, same_code):
    if same_code:
        (repo / "notes.txt").write_text("main moves on", encoding="utf-8")
        merge(repo)
        theirs = git(repo, "rev-parse", "HEAD~1")
    else:
        theirs = git(repo, "rev-list", "--max-parents=0", "HEAD")
    real = split.run_git

    def slow_push(folder, *args):
        if args[0] == "push":
            git(repo, "push", "--quiet", "origin", f"{theirs}:refs/tags/{TAG}")
        return real(folder, *args)

    monkeypatch.setattr(split, "run_git", slow_push)
    prices = Prices()
    if same_code:
        assert len(held.data("idea-one", prices))
    else:
        with pytest.raises(HeldBackRefused, match="different code"):
            held.data("idea-one", prices)
        assert prices.calls == []
    assert remote_tags(repo) == {TAG: theirs}


# ---- requests ----

def test_request_records_the_code_hash(held, repo):
    request = json.loads((repo / STUDY / "held_back_request.json").read_text(encoding="utf-8"))
    assert request["code"] == code_hash(repo)
    assert (request["person"], request["tag"], request["first_tag"], request["after_error"]) == ("first", TAG, None, "")
    assert (request["end"], request["code_changed"]) == ("2024-06-28", False)


@pytest.mark.parametrize("end", [SEAL, date(2020, 1, 1), datetime(2022, 12, 31, 23), "2024-06-28", None,
                                 date(2024, 7, 1), date(2024, 7, 2)])
def test_request_refuses_a_bad_end(held, repo, monkeypatch, end):
    # on the day itself the last price may still change
    monkeypatch.setattr(split, "_today", lambda: date(2024, 7, 1))
    before = (repo / STUDY / "held_back_request.json").read_bytes()
    with pytest.raises(ValueError, match="end"):
        held.request("idea-one", "first", end)
    assert (repo / STUDY / "held_back_request.json").read_bytes() == before


def test_request_may_end_the_day_before(held, monkeypatch):
    monkeypatch.setattr(split, "_today", lambda: date(2024, 7, 1))
    path = held.request("idea-one", "first", date(2024, 6, 30))
    assert json.loads(path.read_text(encoding="utf-8"))["end"] == "2024-06-30"


def test_code_changed_after_the_open_grade_can_be_graded_again(held, repo):
    """Follows the steps in the messages to the end, with numbers that change too."""
    first = git(repo, "log", "-1", "--format=%H", "--", f"{STUDY}/open_grade.json")
    write_code(repo, "print('v2')\n")
    commit(repo)
    steps = "take studies/idea-one/{} out through a pull request that explains why"
    with pytest.raises(HeldBackRefused, match=steps.format("open_grade.json")):
        held.request("idea-one", "first", END)
    with pytest.raises(HeldBackRefused, match=steps.format("open_grade.json")):
        held.record_open("idea-one", GOOD)

    (repo / STUDY / "open_grade.json").unlink()
    merge(repo)
    with pytest.raises(HeldBackRefused, match="open_grade.json is not on origin/main"):
        held.request("idea-one", "first", END)
    again = held.record_open("idea-one", {"edge": 0.9, "late_fills": 0.0})
    assert again["earlier_grades"] == [first]       # the removal itself holds no grade
    merge(repo)
    held.request("idea-one", "first", END)
    merge(repo)
    assert_refused(held, "does not agree")

    with pytest.raises(HeldBackRefused, match=steps.format("rebuild.json")):
        held.record_rebuild("idea-one", "second", {"edge": 0.9, "late_fills": 0.0})
    (repo / STUDY / "rebuild.json").unlink()
    merge(repo)
    held.record_rebuild("idea-one", "second", {"edge": 0.9, "late_fills": 0.0})
    merge(repo)
    assert len(held.data("idea-one", Prices()))


def test_request_needs_committed_code(held, repo):
    code = repo / STUDY / "code"
    write_code(repo, "print('v2')\n")
    with pytest.raises(HeldBackRefused, match="not committed"):
        held.request("idea-one", "first", END)
    write_code(repo)
    (code / "extra.py").write_text("", encoding="utf-8")
    with pytest.raises(HeldBackRefused, match="extra.py"):
        held.request("idea-one", "first", END)
    shutil.rmtree(code)
    commit(repo)
    with pytest.raises(HeldBackRefused, match="missing or empty"):
        held.request("idea-one", "first", END)


def test_ignored_files_count_unless_python_made_them(held, repo):
    (repo / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n*.csv\n.DS_Store\n", encoding="utf-8")
    commit(repo)
    code = repo / STUDY / "code"
    for made in ("__pycache__/run.cpython-312.pyc", "lib/__pycache__/x.cpython-312.pyc", ".pytest_cache/README.md",
                 ".pytest_cache/v/cache/nodeids", ".DS_Store", "lib/Thumbs.db", "desktop.ini"):
        (code / made).parent.mkdir(parents=True, exist_ok=True)
        (code / made).write_bytes(b"x")
    assert held.request("idea-one", "first", END) == repo / STUDY / "held_back_request.json"
    for read in ("weights.csv", "my.DS_Store", "__pycache__/weights.csv", ".pytest_cache/weights.csv", "old.pyc"):
        (code / read).write_bytes(b"1")
        with pytest.raises(HeldBackRefused, match=f"code/{read} is not committed.* outside .* changes its hash"):
            held.request("idea-one", "first", END)
        (code / read).unlink()


def test_a_committed_system_file_may_change(held, repo):
    path = repo / STUDY / "code" / ".DS_Store"
    path.write_bytes(b"1")
    commit(repo)
    path.write_bytes(b"2")
    assert held._code_here("idea-one") == code_hash(repo)
    path.unlink()
    assert held._code_here("idea-one") == code_hash(repo)


# ---- code that git status does not report as changed ----

@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_an_edit_hidden_from_git_status_is_refused(held, repo, flag):
    git(repo, "update-index", flag, f"{STUDY}/code/run.py")
    write_code(repo, "print('v2')\n")
    assert git(repo, "status", "--porcelain") == ""
    assert_refused(held, "run.py .*not committed")


def test_a_missing_file_is_refused(held, repo):
    git(repo, "update-index", "--skip-worktree", f"{STUDY}/code/run.py")
    (repo / STUDY / "code" / "run.py").unlink()
    assert_refused(held, "run.py is missing")


def test_a_code_folder_in_other_letter_case_is_refused(held, repo):
    # on a disk that ignores case, git goes on finding the committed files in it
    (repo / STUDY / "code").rename(repo / STUDY / "Code")
    (repo / STUDY / "Code" / "extra.py").write_text("", encoding="utf-8")
    assert_refused(held, "'Code'.*rename it to 'code'")


def test_a_file_in_other_letter_case_is_refused(held, repo):
    (repo / STUDY / "code" / "run.py").rename(repo / STUDY / "code" / "Run.py")
    assert_refused(held, "Run.py is not committed")


def test_a_committed_link_is_refused(held, repo):
    (repo / "shared.py").write_text("LAG = 1\n", encoding="utf-8")
    (repo / STUDY / "code" / "shared.py").symlink_to("../../../shared.py")
    commit(repo)
    with pytest.raises(HeldBackRefused, match="shared.py is a link"):
        held.request("idea-one", "first", END)


@pytest.mark.parametrize("linked", ["run.py", "."])
def test_a_link_in_place_of_the_code_is_refused(held, repo, linked):
    # the content is the same today, but nothing here would show it changing
    here = repo / STUDY / "code" / linked
    here.rename(repo / "elsewhere")
    here.symlink_to(repo / "elsewhere")
    assert_refused(held, "is a link")


def test_a_submodule_is_refused(held, repo):
    inner = repo / STUDY / "code" / "inner"
    git(repo, "init", "--quiet", str(inner))
    (inner / "x.py").write_text("", encoding="utf-8")
    commit(inner)
    (repo / ".gitmodules").write_text(
        f'[submodule "inner"]\n\tpath = {STUDY}/code/inner\n\turl = ../inner\n\tignore = all\n', encoding="utf-8")
    git(repo, "add", "--force", f"{STUDY}/code/inner")
    commit(repo)
    assert git(repo, "ls-tree", "HEAD", f"{STUDY}/code/inner").startswith("160000")
    with pytest.raises(HeldBackRefused, match="inner is another git repo"):
        held.request("idea-one", "first", END)


def test_line_endings_alone_are_no_change(held, repo):
    run = repo / STUDY / "code" / "run.py"
    run.write_bytes(run.read_bytes().replace(b"\n", b"\r\n"))
    assert len(held.data("idea-one", Prices()))


def test_a_file_committed_with_windows_line_endings_is_no_change(held, repo):
    # text=auto leaves such a file alone, although hashing it afresh would convert it
    (repo / ".gitattributes").unlink()
    write_code(repo, "print('v1')\r\n")
    commit(repo)
    (repo / ".gitattributes").write_bytes(b"* text=auto eol=lf\n")
    git(repo, "add", ".gitattributes")
    git(repo, "commit", "--quiet", "-m", "attributes")
    assert git(repo, "cat-file", "-s", f"HEAD:{STUDY}/code/run.py") == str(len("print('v1')\r\n"))
    assert held._code_here("idea-one") == code_hash(repo)


def test_names_with_accents_and_spaces_and_many_files(held, repo):
    code = repo / STUDY / "code"
    (code / "sub folder").mkdir()
    accented = "cafe\N{COMBINING ACUTE ACCENT}.py"   # the way a Mac may spell it on disk
    (code / "sub folder" / accented).write_text("", encoding="utf-8")
    for number in range(120):
        (code / f"part{number}.py").write_text(str(number), encoding="utf-8")
    commit(repo)
    assert held._code_here("idea-one") == code_hash(repo)
    (code / "part119.py").write_text("edited", encoding="utf-8")
    with pytest.raises(HeldBackRefused, match="part119.py"):
        held._code_here("idea-one")


def test_two_names_that_differ_only_in_how_an_accent_is_stored_are_refused(held, repo):
    # added through git alone, because a Mac disk cannot hold both
    one, two = "caf\N{LATIN SMALL LETTER E WITH ACUTE}.py", "cafe\N{COMBINING ACUTE ACCENT}.py"
    git(repo, "config", "core.precomposeunicode", "false")
    blob = git(repo, "rev-parse", f"HEAD:{STUDY}/code/run.py")
    for name in (one, two):
        git(repo, "update-index", "--add", "--cacheinfo", f"100644,{blob},{STUDY}/code/{name}")
    git(repo, "commit", "--quiet", "-m", "both")
    assert len(git(repo, "ls-tree", "--name-only", "HEAD", f"{STUDY}/code/").splitlines()) == 3
    with pytest.raises(HeldBackRefused) as refusal:
        held._code_here("idea-one")
    assert ascii(one)[1:-1] in str(refusal.value) and ascii(two)[1:-1] in str(refusal.value)
    with pytest.raises(HeldBackRefused, match="rename one"):        # the same check for the names on disk
        split._one_per_name([one, two])


def test_a_git_fault_is_not_taken_for_missing_code(held, repo, monkeypatch):
    held.data("idea-one", Prices())
    real = split.run_git

    def faulty(folder, *args):
        if args[0] == "ls-tree" and args[-1].endswith("/code"):
            raise GitError("git ls-tree gave no answer in 120 seconds")
        return real(folder, *args)

    monkeypatch.setattr(split, "run_git", faulty)
    with pytest.raises(GitError, match="no answer"):
        held.data("idea-one", Prices())


def test_a_rebuild_beside_the_code_changes_nothing(held, repo):
    (repo / STUDY / "rebuild").mkdir()
    (repo / STUDY / "rebuild" / "run.py").write_text("print('mine')\n", encoding="utf-8")
    assert len(held.data("idea-one", Prices()))


@pytest.mark.parametrize("person", ["", "  "])
def test_a_person_needs_a_name(held, person):
    for call in (lambda: held.request("idea-one", person, END), lambda: held.record_rebuild("idea-one", person, GOOD)):
        with pytest.raises(ValueError, match="person"):
            call()


def test_second_request_needs_an_error(held, repo):
    held.data("idea-one", Prices())
    with pytest.raises(HeldBackRefused, match="after_error"):
        held.request("idea-one", "first", END, after_error="  ")
    write_code(repo, "print('fixed')\n")
    commit(repo)
    path = held.request("idea-one", "first", END, after_error="KeyError: close")
    request = json.loads(path.read_text(encoding="utf-8"))
    assert (request["first_tag"], request["after_error"]) == (TAG, "KeyError: close")
    assert request["code_changed"] is True
    assert date.fromisoformat(request["date"])
    merge(repo)
    assert len(held.data("idea-one", Prices()))
    assert sorted(remote_tags(repo)) == [TAG, TAG + ".2"]
    grade = held.record_held_back("idea-one", GOOD)
    assert (grade["tag"], grade["after_error"]) == (TAG + ".2", "KeyError: close")


def test_a_second_request_with_the_same_code_says_so(held):
    held.data("idea-one", Prices())
    path = held.request("idea-one", "first", END, after_error="ConnectionError")
    assert json.loads(path.read_text(encoding="utf-8"))["code_changed"] is False


def test_code_changed_is_measured_from_the_first_run_too(held, repo):
    # the open years were graded again with the repaired code before the second request
    held.data("idea-one", Prices())
    write_code(repo, "print('fixed')\n")
    commit(repo)
    change_on_main(repo, "open_grade.json", code=code_hash(repo))
    path = held.request("idea-one", "first", END, after_error="KeyError: close")
    assert json.loads(path.read_text(encoding="utf-8"))["code_changed"] is True


def test_a_replaced_second_request_keeps_its_date(held, repo, monkeypatch):
    # the days allowed for the result are counted from it, and must not start again
    def ask(today, end):
        monkeypatch.setattr(split, "_today", lambda: today)
        path = held.request("idea-one", "first", end, after_error="KeyError: close")
        merge(repo)
        return json.loads(path.read_text(encoding="utf-8"))["date"]

    held.data("idea-one", Prices())
    assert ask(date(2024, 7, 10), END) == "2024-07-10"      # not the date of the first request
    assert ask(date(2024, 7, 20), date(2024, 7, 15)) == "2024-07-10"
    with pytest.raises(ValueError, match="end"):
        ask(date(2024, 7, 20), date(2024, 7, 20))
    prices = Prices()
    held.data("idea-one", prices)
    assert prices.calls == [(date(2023, 1, 1), date(2024, 7, 15))]


def test_an_error_without_a_first_run_is_refused(held):
    with pytest.raises(HeldBackRefused, match="leave after_error empty"):
        held.request("idea-one", "first", END, after_error="KeyError: close")


def test_a_second_run_needs_the_first_tag(held, repo):
    change_on_main(repo, "held_back_request.json", after_error="KeyError: close")
    assert_refused(held, "first run")


def test_third_request_refused(held, repo):
    held.data("idea-one", Prices())
    held.request("idea-one", "first", END, after_error="KeyError: close")
    merge(repo)
    held.data("idea-one", Prices())
    with pytest.raises(HeldBackRefused, match="no third"):
        held.request("idea-one", "first", END, after_error="KeyError: open")
    write_code(repo, "print('v3')\n")
    commit(repo)
    change_on_main(repo, "held_back_request.json", code=code_hash(repo))
    assert_refused(held, "no third")


@pytest.mark.parametrize("merged", [True, False])
def test_request_refused_once_there_is_a_grade(held, repo, merged):
    held.data("idea-one", Prices())
    held.record_held_back("idea-one", GOOD)
    if merged:
        merge(repo)
        (repo / STUDY / "held_back_grade.json").unlink()
    with pytest.raises(HeldBackRefused, match="held_back_grade.json"):
        held.request("idea-one", "first", END, after_error="KeyError: close")


@pytest.mark.parametrize("edge", [0.5, -0.5])
@pytest.mark.parametrize("seen", ["on the branch", "on main", "on main, from a branch behind it"])
def test_a_held_back_grade_that_was_taken_out_still_counts(held, repo, seen, edge):
    before = git(repo, "rev-parse", "HEAD")
    held.data("idea-one", Prices())
    held.record_held_back("idea-one", {"edge": edge})
    commit(repo)
    (repo / STUDY / "held_back_grade.json").unlink()
    commit(repo)
    if seen != "on the branch":
        merge_head(repo)
    if "behind" in seen:
        git(repo, "switch", "--quiet", "--detach", before)
    for call in (lambda: held.request("idea-one", "first", END, after_error="a mistake"),
                 lambda: held.record_held_back("idea-one", GOOD)):
        with pytest.raises(HeldBackRefused, match="held_back_grade.json.*used only once.*report that result"):
            call()
    assert len(held.data("idea-one", Prices()))     # the same code sees nothing new
    assert list(remote_tags(repo)) == [TAG]


@pytest.mark.parametrize("edge", [0.5, -0.5])
def test_a_reader_can_run_a_finished_study_again(held, repo, edge):
    first = held.data("idea-one", Prices())
    held.record_held_back("idea-one", {"edge": edge})
    merge(repo)
    before = remote_tags(repo)
    reader = HeldBack(Bars(clone(repo)))
    assert reader.data("idea-one", Prices()).equals(first)
    assert remote_tags(repo) == before
    with pytest.raises(HeldBackRefused, match="used only once"):
        reader.record_held_back("idea-one", GOOD)


@pytest.mark.parametrize("taken_out", [False, True])
@pytest.mark.parametrize("changed", ["code", "end"])
def test_nothing_but_the_graded_run_may_be_repeated(held, repo, changed, taken_out):
    held.data("idea-one", Prices())
    held.record_held_back("idea-one", {"edge": -0.5})
    merge(repo)
    if taken_out:
        (repo / STUDY / "held_back_grade.json").unlink()
        merge(repo)
    # a second request written by hand, since request() refuses
    if changed == "code":
        write_code(repo, "print('v2')\n")
        commit(repo)
    change_on_main(repo, "held_back_request.json", after_error="a mistake", code=code_hash(repo),
                   end="2024-06-28" if changed == "code" else "2024-07-31")
    assert_refused(held, "held_back_grade.json.*used only once.*code and the last day of that grade")


# ---- the held-back grade ----

def test_record_held_back_needs_the_tag(held, repo):
    with pytest.raises(HeldBackRefused, match="run data"):
        held.record_held_back("idea-one", GOOD)
    assert not (repo / STUDY / "held_back_grade.json").exists()
    held.data("idea-one", Prices())
    grade = held.record_held_back("idea-one", {"edge": -0.1})
    assert (grade["window"], grade["passed"], grade["tag"]) == ("held_back", False, TAG)
    assert (grade["end"], grade["code"]) == ("2024-06-28", code_hash(repo))
    assert json.loads((repo / STUDY / "held_back_grade.json").read_text(encoding="utf-8")) == grade


def test_record_held_back_needs_the_approved_code(held, repo):
    held.data("idea-one", Prices())
    write_code(repo, "print('v2')\n")
    with pytest.raises(HeldBackRefused, match="not committed"):
        held.record_held_back("idea-one", GOOD)
    commit(repo)
    with pytest.raises(HeldBackRefused, match="differs from the code in the approved request"):
        held.record_held_back("idea-one", GOOD)
    assert not (repo / STUDY / "held_back_grade.json").exists()


def test_record_held_back_needs_a_tag_on_the_approved_code(held, repo):
    held.data("idea-one", Prices())
    approve_other_code_by_hand(repo)
    with pytest.raises(HeldBackRefused, match="different code"):
        held.record_held_back("idea-one", GOOD)
    assert not (repo / STUDY / "held_back_grade.json").exists()


def test_history_only_has_open_years_only(repo):
    bars = Bars(repo)
    make_ready(bars, basis="history_only", held_back_criteria=None)
    held = HeldBack(bars)
    write_code(repo)
    commit(repo)
    assert len(held.open_data("idea-one", Prices(), date(2020, 1, 1)))
    held.record_open("idea-one", GOOD)
    merge(repo)
    assert held.record_rebuild("idea-one", "second", GOOD)["agrees"] is True
    for call in (lambda: held.request("idea-one", "first", END), lambda: held.record_held_back("idea-one", GOOD)):
        with pytest.raises(HeldBackRefused, match="history_only"):
            call()
    assert_refused(held, "history_only")


# ---- names and folders ----

def test_a_name_ending_in_2_is_not_a_second_run(held, repo):
    held.data("idea-one", Prices())
    held.request("idea-one", "first", END, after_error="KeyError: close")
    merge(repo)
    held.data("idea-one", Prices())
    make_ready(held.bars, "idea-one-2")
    write_code(repo, study="studies/idea-one-2")
    commit(repo)
    held.record_open("idea-one-2", GOOD)
    merge(repo)
    request = json.loads(held.request("idea-one-2", "first", END).read_text(encoding="utf-8"))
    assert (request["tag"], request["first_tag"]) == ("held-back/idea-one-2", None)


def test_closed_bars_use_the_closed_studies_folder(repo, private):
    held = approve(private, Bars(private, "closed/bars", ledger_repo=repo))
    assert (private / "closed/studies/idea-one/open_grade.json").exists() and not (private / "studies").exists()
    assert len(held.data("idea-one", Prices()))
    assert list(remote_tags(private)) == [TAG] and remote_tags(repo) == {}


@pytest.mark.parametrize("folder", ["closed", "ideas", "closed/ideas"])
def test_the_folder_must_be_called_bars(repo, private, folder):
    bars = Bars(private, folder, ledger_repo=repo)
    with pytest.raises(ValueError, match="a folder called bars"):
        HeldBack(bars)
