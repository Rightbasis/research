"""Tests for rightbasis.ledger. Temporary repos with a bare folder as the remote; no network."""

import csv
import io
import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pytest
from helpers import commit, copy_repo, git, merge, register

from rightbasis import ledger
from rightbasis.bars import Bars

DAY = date(2026, 1, 5)
FINGERPRINT = "ab" * 32
HEADER = ",".join(ledger.COLUMNS) + "\n"
REPORT = "studies/idea-one/README.md"


def text(repo):
    return (repo / "ledger.csv").read_bytes().decode("utf-8")


def rows(repo):
    return list(csv.DictReader(io.StringIO(text(repo), newline="")))


def write_rows(repo, changed):
    """Edit the ledger by hand, with LEDGER.md kept in step so that only the edit itself is wrong."""
    out = io.StringIO()
    writer = csv.DictWriter(out, ledger.COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(changed)
    (repo / "ledger.csv").write_bytes(out.getvalue().encode("utf-8"))
    (repo / "LEDGER.md").write_bytes(ledger.render(repo).encode("utf-8"))


def change(repo, row_id, **fields):
    changed = rows(repo)
    changed[row_id - 1].update(fields)
    write_rows(repo, changed)


def write_study(repo, file, record, name="idea-one", studies="studies"):
    """Write one of a study's records, not yet committed."""
    path = repo / studies / name / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def commit_on(repo, monkeypatch, day):
    """Commit everything late on that day, so a slip between time zones would show."""
    monkeypatch.setenv("GIT_COMMITTER_DATE", datetime.combine(day, time(23, 30), timezone.utc).isoformat())
    git(repo, "add", "--all")
    git(repo, "commit", "--quiet", "--allow-empty", "-m", "change")
    monkeypatch.delenv("GIT_COMMITTER_DATE")


def tag(repo, monkeypatch, name, day, *options):
    commit_on(repo, monkeypatch, day)
    git(repo, "tag", *options, name)


def add(repo, **row):
    """Add a row dated DAY."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ledger, "_today", lambda: DAY)
        return ledger.add(repo, **row)


def fail_open_years(repo, name="idea-one"):
    write_study(repo, "open_grade.json", {"passed": False}, name=name)
    commit(repo)


def only(problems, *words):
    """There is exactly one problem, and it says all of these."""
    assert len(problems) == 1, problems
    for word in words:
        assert word in problems[0]


@pytest.fixture(scope="module")
def started_once(make_repo, tmp_path_factory):
    repo = make_repo(tmp_path_factory.mktemp("started") / "public")
    write_rows(repo, [])
    for name in ("idea-one", "secret-idea"):
        (repo / "studies" / name).mkdir(parents=True)
        (repo / "studies" / name / "README.md").write_text("The report.\n", encoding="utf-8")
    register(Bars(repo))
    commit(repo)
    assert add(repo, bar="idea-one", title="Idea one") == 1
    assert add(repo, closed_fingerprint=FINGERPRINT) == 2
    merge(repo)
    return repo.parent


@pytest.fixture
def started(started_once, tmp_path):
    """A public repo whose ledger on main holds an open row 1 and a closed row 2, both registered.
    Each study that gets a result in these tests has its report on main already."""
    return copy_repo(started_once, tmp_path / "public")


def add_bar(repo, name, **changes):
    register(Bars(repo), name, **changes)
    commit(repo)


def private_bar(private, repo):
    """A closed bar in the private repo: its bytes and its fingerprint."""
    bars = Bars(private, "closed/bars", ledger_repo=repo)
    path = register(bars, "secret-idea", trials=7, prior_trials=3, horizon="long")
    commit(private)
    return path.read_bytes(), bars.fingerprint("secret-idea", "HEAD")


@pytest.fixture(scope="module")
def finished_closed_once(started_once, make_repo, tmp_path_factory):
    folder = tmp_path_factory.mktemp("finished")
    repo = copy_repo(started_once, folder / "public")
    content, fingerprint = private_bar(make_repo(folder / "private"), repo)
    assert add(repo, closed_fingerprint=fingerprint) == 3
    merge(repo)
    ledger.set_result(repo, 3, "failed", trials=7)
    merge(repo)
    return repo.parent, content


@pytest.fixture
def finished_closed(finished_closed_once, tmp_path):
    """Row 3 on main is a closed study that has failed. Returns the repo and its bar's bytes."""
    built, content = finished_closed_once
    return copy_repo(built, tmp_path / "public"), content


def publish_row_3(repo, content):
    (repo / "bars" / "secret-idea.json").write_bytes(content)
    fail_open_years(repo, "secret-idea")
    ledger.publish(repo, 3, "secret-idea", "Secret idea", "edge 0.01", "studies/secret-idea/README.md")


# ---- writing ----

def test_add_open_copies_the_bar(started):
    assert rows(started)[0] == {
        "id": "1", "date": "2026-01-05", "title": "Idea one", "visibility": "open", "horizon": "short",
        "owner": "first", "trials": "4", "prior_trials": "2", "basis": "held_back",
        "fingerprint": Bars(started).fingerprint("idea-one", "HEAD"), "status": "registered", "result": "",
        "report": ""}


def test_add_closed_shows_only_what_it_may(started):
    shown = {k: v for k, v in rows(started)[1].items() if v}
    assert shown == {"id": "2", "date": "2026-01-05", "title": "Closed study 2", "visibility": "closed",
                     "fingerprint": FINGERPRINT, "status": "registered"}


def test_add_dates_the_row_today(started):
    before = datetime.now(timezone.utc).date()
    ledger.add(started, closed_fingerprint="cd" * 32)
    assert before <= date.fromisoformat(rows(started)[2]["date"]) <= datetime.now(timezone.utc).date()


@pytest.mark.parametrize("given", [
    dict(), dict(bar="idea-two"), dict(bar="idea-two", title="  "), dict(title="Idea two"),
    dict(bar="idea-two", title="Idea two", closed_fingerprint="cd" * 32),
    dict(title="Idea two", closed_fingerprint="cd" * 32),
    dict(closed_fingerprint="cd" * 31), dict(closed_fingerprint="CD" * 32),
    dict(closed_fingerprint=FINGERPRINT), dict(bar="idea-one", title="Again")])
def test_add_refuses(started, given):
    add_bar(started, "idea-two")
    before = text(started)
    with pytest.raises(ValueError):
        ledger.add(started, **given)
    assert text(started) == before


def test_add_needs_a_committed_bar(started):
    register(Bars(started), "idea-two")
    with pytest.raises(FileNotFoundError, match="HEAD"):
        ledger.add(started, bar="idea-two", title="Idea two")


def test_set_result(started):
    fail_open_years(started)
    ledger.set_result(started, 1, "failed", "edge 0.02, needed 0.25", REPORT)
    ledger.set_result(started, 2, "dropped", trials=3)
    first, second = rows(started)
    assert (first["status"], first["result"], first["report"], first["trials"]) == (
        "failed", "edge 0.02, needed 0.25", REPORT, "4")
    assert (second["status"], second["result"], second["report"], second["trials"]) == ("dropped", "", "", "3")
    assert ledger.check(started, text(started), today=DAY) == []
    ledger.set_result(started, 2, "failed")         # a correction keeps the trials already given
    assert rows(started)[1]["trials"] == "3"


@pytest.mark.parametrize("args, kwargs", [
    ((1, "registered"), {}), ((1, "won"), {}), ((9, "failed"), {}),
    ((1, "failed", "edge 0.02", REPORT), dict(trials=9)),               # an open row's trials come from its bar
    ((1, "failed", "", REPORT), {}), ((1, "failed", "edge 0.02"), {}), ((1, "dropped"), {}),
    ((1, "failed", "edge 0.02", "reports/nope.md"), {}), ((1, "passed", "edge 0.3", REPORT), {}),
    ((2, "failed"), {}), ((2, "failed"), dict(trials=0)), ((2, "failed"), dict(trials=True)),
    ((2, "failed", "edge 0.02"), dict(trials=3)), ((2, "failed", "", "reports/x.md"), dict(trials=3))])
def test_set_result_refuses(started, args, kwargs):
    fail_open_years(started)
    before = text(started)
    with pytest.raises(ValueError):
        ledger.set_result(started, *args, **kwargs)
    assert text(started) == before


def test_publish(finished_closed):
    repo, content = finished_closed
    on_main = text(repo)
    publish_row_3(repo, content)
    row = rows(repo)[2]
    assert {k: row[k] for k in ("id", "date", "title", "visibility", "horizon", "owner", "trials", "prior_trials",
                                "basis", "status", "result", "report")} == {
        "id": "3", "date": "2026-01-05", "title": "Secret idea", "visibility": "open", "horizon": "long",
        "owner": "first", "trials": "7", "prior_trials": "3", "basis": "held_back", "status": "failed",
        "result": "edge 0.01", "report": "studies/secret-idea/README.md"}
    assert "salt" in json.loads(content)
    assert ledger.check(repo, on_main, today=DAY) == []


def test_publish_refuses(finished_closed):
    repo, content = finished_closed
    (repo / "bars" / "secret-idea.json").write_bytes(content)
    fail_open_years(repo, "secret-idea")
    before = text(repo)
    good = [3, "secret-idea", "Secret idea", "edge 0.01", "studies/secret-idea/README.md"]
    for place, bad, words in [(0, 1, "already open"), (0, 2, "result first"), (0, 9, "no row"),
                              (1, "idea-one", "fingerprint"), (2, " ", "title"), (3, "", "result"),
                              (4, "", "report"), (4, "reports/nope.md", "nope")]:
        args = list(good)
        args[place] = bad
        with pytest.raises(ValueError, match=words):
            ledger.publish(repo, *args)
    assert text(repo) == before


def test_every_write_keeps_the_page_in_step_and_ends_lines_with_lf(finished_closed):
    repo, content = finished_closed
    publish_row_3(repo, content)
    for name in ("ledger.csv", "LEDGER.md"):
        raw = (repo / name).read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n")
    assert (repo / "LEDGER.md").read_bytes().decode("utf-8") == ledger.render(repo)


def test_a_line_break_in_a_field_is_written_as_a_space(started):
    fail_open_years(started)
    ledger.set_result(started, 1, "failed", "edge\r\n0.02,\rneeded  0.25", REPORT)
    assert rows(started)[0]["result"] == "edge 0.02, needed 0.25"
    assert text(started).count("\n") == 3


# ---- LEDGER.md ----

def test_render_opens_with_plain_sentences_and_has_every_row(started):
    page = ledger.render(started)
    opening = page.split("|")[0]
    assert "stay" in opening and "failed" in opening and "closed" in opening.lower() and "not named" in opening
    table = [line for line in page.splitlines() if line.startswith("|")]
    assert len(table) == 2 + 2
    assert "Idea one" in table[2] and "Closed study 2" in table[3] and FINGERPRINT in table[3]


def test_render_survives_pipes_line_breaks_and_tags(started):
    change(started, 1, result="a|b\nc\\|d <!-- e", title="café")
    lines = [line for line in ledger.render(started).splitlines() if line.startswith("|")]
    assert len(lines) == 4
    assert r"a\|b c\\\|d \<!-- e" in lines[2] and "café" in lines[2]


# ---- check: the ledger as a whole ----

def test_a_clean_ledger_has_no_problems(started):
    assert ledger.check(started, text(started), today=DAY) == []
    assert ledger.check(started, None, today=DAY) == []


def test_an_empty_ledger_is_clean(repo):
    write_rows(repo, [])
    (repo / "bars").mkdir()
    (repo / "bars" / ".gitkeep").write_bytes(b"")
    commit(repo)
    assert text(repo) == HEADER
    assert ledger.check(repo, None) == []


def test_ids_must_run_in_order(started):
    on_main = text(started)
    add(started, closed_fingerprint="cd" * 32)
    change(started, 3, id="4", title="Closed study 4")
    only(ledger.check(started, on_main, today=DAY), "row 4", "3")


def test_a_row_may_not_be_removed(started):
    on_main = text(started)
    write_rows(started, rows(started)[:1])
    only(ledger.check(started, on_main, today=DAY), "row 2", "missing", "update the branch")


def test_removing_a_row_and_renumbering_is_seen(started):
    add(started, closed_fingerprint="cd" * 32)
    on_main = text(started)
    kept = rows(started)
    del kept[1]
    kept[1].update(id="2", title="Closed study 2")
    write_rows(started, kept)
    problems = ledger.check(started, on_main, today=DAY)
    assert len(problems) == 2
    assert any("row 2" in p and "fingerprint" in p for p in problems)
    assert any("row 3" in p and "missing" in p for p in problems)


def test_two_rows_may_not_share_a_fingerprint(started):
    on_main = text(started)
    add(started, closed_fingerprint="cd" * 32)
    change(started, 3, fingerprint=FINGERPRINT)
    only(ledger.check(started, on_main, today=DAY), "row 3", "row 2", "fingerprint")


def test_the_page_must_equal_render(started):
    page = started / "LEDGER.md"
    page.write_bytes(page.read_bytes().replace(b"Idea one", b"Idea won"))
    only(ledger.check(started, text(started), today=DAY), "LEDGER.md")
    page.unlink()
    only(ledger.check(started, text(started), today=DAY), "LEDGER.md")


@pytest.mark.parametrize("raw, words", [
    (None, "missing"), (b"", "columns"), (b"id,date\n", "columns"), (b"\xff\xfe", "UTF-8"),
    (HEADER.encode() + b'1,"open\n', "cannot be read")])
def test_a_ledger_that_cannot_be_read(started, raw, words):
    on_main = text(started)
    (started / "ledger.csv").unlink()
    if raw is not None:
        (started / "ledger.csv").write_bytes(raw)
    only(ledger.check(started, on_main, today=DAY), "ledger.csv", words)


def test_rows_with_the_wrong_number_of_fields(started):
    on_main = text(started)
    (started / "ledger.csv").write_bytes((on_main + "\n3,2026-01-05\n").encode("utf-8"))
    problems = ledger.check(started, on_main, today=DAY)
    assert any("line 4" in p and "blank" in p for p in problems)
    assert any("row 3" in p and "13" in p for p in problems)


def test_every_problem_is_reported(started):
    on_main = text(started)
    change(started, 1, owner="second", date="2026-01-06")
    change(started, 2, horizon="short")
    problems = ledger.check(started, on_main, today=DAY)
    assert sum("row 1" in p for p in problems) >= 2 and any("row 2" in p for p in problems)


# ---- check: rows and bars ----

def test_every_bar_needs_a_row(started):
    add_bar(started, "idea-two")
    only(ledger.check(started, text(started), today=DAY), "bars/idea-two.json", "no row")


@pytest.mark.parametrize("name", ["Idea.json", "notes.txt", "deeper/idea-two.json"])
def test_a_file_that_is_not_a_bar_cannot_hide_in_bars(started, name):
    path = started / "bars" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("{}", encoding="utf-8")
    commit(started)
    only(ledger.check(started, text(started), today=DAY), f"bars/{name}")


def test_a_bar_under_a_second_name_is_refused(started):
    copy = started / "bars" / "idea-two.json"
    copy.write_bytes((started / "bars" / "idea-one.json").read_bytes())
    commit(started)
    only(ledger.check(started, text(started), today=DAY), "bars/idea-two.json", "idea-one")


@pytest.mark.parametrize("content, words", [
    ("[]", "JSON object"), ("{oops", "JSON"), ({"owner": " "}, "owner"), ({"criteria": []}, "criteria"),
    ({"trials": 0}, "trials")])
def test_a_file_that_could_never_be_graded_is_stopped_before_it_is_merged(started, content, words):
    path = register(Bars(started), "idea-two")
    if isinstance(content, dict):
        content = json.dumps({**json.loads(path.read_text(encoding="utf-8")), **content})
    path.write_text(content, encoding="utf-8")
    commit(started)
    only(ledger.check(started, text(started), today=DAY), "bars/idea-two.json", words)
    before = text(started)
    with pytest.raises(ValueError, match=words):
        ledger.add(started, bar="idea-two", title="Idea two")
    assert text(started) == before


def test_an_edited_bar_no_longer_matches_its_row(started):
    path = started / "bars" / "idea-one.json"
    path.write_bytes(path.read_bytes().replace(b"0.25", b"0.02"))
    assert ledger.check(started, text(started), today=DAY) == []        # not committed, so not up for merging
    commit(started)
    problems = ledger.check(started, text(started), today=DAY)
    assert len(problems) == 2
    assert any("row 1" in p and "fingerprint" in p for p in problems)
    assert any("bars/idea-one.json" in p and "no row" in p for p in problems)


@pytest.mark.parametrize("column, value", [
    ("trials", "3"), ("prior_trials", "0"), ("owner", "second"), ("horizon", "long"), ("basis", "history_only")])
def test_an_open_row_must_match_its_bar(started, column, value):
    change(started, 1, **{column: value})
    only(ledger.check(started, None, today=DAY), "row 1", column.replace("_", " "), value)


def test_an_open_row_needs_a_title(started):
    change(started, 1, title="")
    only(ledger.check(started, None, today=DAY), "row 1", "title")


@pytest.mark.parametrize("column, value", [
    ("date", "5 January"), ("date", "20260105"), ("date", "2026-01-06"), ("visibility", "hidden"), ("status", "won")])
def test_fields_with_a_fixed_form(started, column, value):
    change(started, 2, **{column: value})
    only(ledger.check(started, None, today=DAY), "row 2", column, value)


# ---- check: what is new, and what may change ----

def test_a_new_row_must_be_registered(started):
    on_main = text(started)
    add_bar(started, "idea-two")
    add(started, bar="idea-two", title="Idea two")
    assert ledger.check(started, on_main, today=DAY) == []
    change(started, 3, status="dropped", result="no time", report=REPORT)
    problems = ledger.check(started, on_main, today=DAY)
    assert len(problems) == 3 and all("row 3: a new row must" in p for p in problems)


@pytest.mark.parametrize("column", ["result", "report"])
def test_a_new_row_has_no_result(started, column):
    on_main = text(started)
    add_bar(started, "idea-two")
    add(started, bar="idea-two", title="Idea two")
    change(started, 3, **{column: "something"})
    only(ledger.check(started, on_main, today=DAY), "row 3", column)


def test_with_no_ledger_on_main_every_row_is_new(started):
    ledger.set_result(started, 1, "not_established", "too few trades", REPORT)
    problems = ledger.check(started, None, today=DAY)
    assert len(problems) == 3 and all("row 1: a new row must" in p for p in problems)


def test_a_new_open_row_may_not_have_a_closed_bar(started, private):
    # A salt lets a published study do without a public held-back tag, so a new one may not have it.
    on_main = text(started)
    content, _ = private_bar(private, started)
    (started / "bars" / "secret-idea.json").write_bytes(content)
    commit(started)
    words = "its bar has a salt, so it is a closed study: enter it as closed, and publish it when it is finished"
    with pytest.raises(ValueError, match=words):
        add(started, bar="secret-idea", title="Secret idea")
    assert text(started) == on_main
    bar = json.loads(content)
    by_hand = {"id": "3", "date": "2026-01-05", "title": "Secret idea", "visibility": "open", "status": "registered",
               "fingerprint": Bars(started).fingerprint("secret-idea", "HEAD"),
               **{k: str(bar[k]) for k in ("horizon", "owner", "trials", "prior_trials", "basis")}}
    write_rows(started, [*rows(started), by_hand])
    only(ledger.check(started, on_main, today=DAY), "row 3", words)


@pytest.mark.parametrize("row_id, column, value", [
    (1, "date", "2026-01-04"), (1, "title", "A better title"), (2, "date", "2026-01-04"),
    (2, "fingerprint", "cd" * 32)])
def test_a_row_on_main_may_not_change(started, row_id, column, value):
    on_main = text(started)
    change(started, row_id, **{column: value})
    part = "If another row or result was merged before yours"
    only(ledger.check(started, on_main, today=DAY), f"row {row_id}", column, value, f"'{part}' in CONTRIBUTING.md")
    assert part in (Path(__file__).parents[1] / "CONTRIBUTING.md").read_text(encoding="utf-8")


def test_an_open_row_may_not_be_closed_again(started):
    on_main = text(started)
    row = rows(started)[0]
    blank = {k: "" for k in ("horizon", "owner", "trials", "prior_trials", "basis")}
    change(started, 1, visibility="closed", title="Closed study 1", **blank)
    assert row["visibility"] == "open"
    assert any("row 1" in p and "visibility" in p for p in ledger.check(started, on_main, today=DAY))


@pytest.mark.parametrize("final", ["passed", "failed", "not_established", "dropped"])
def test_a_final_status_never_goes_back(started, final):
    change(started, 1, status=final, result="edge 0.02", report=REPORT)
    on_main = text(started)
    change(started, 1, status="registered")
    only(ledger.check(started, on_main, today=DAY), "row 1", final, "registered")


def test_a_final_status_may_be_corrected(started):
    ledger.set_result(started, 1, "not_established", "too few trades", REPORT)
    on_main = text(started)
    fail_open_years(started)
    ledger.set_result(started, 1, "failed", "edge 0.02 after a fix", REPORT)
    assert ledger.check(started, on_main, today=DAY) == []


# ---- check: a final open row ----

@pytest.mark.parametrize("fields, words", [
    (dict(status="not_established", report=REPORT), "result"), (dict(status="dropped"), "reason"),
    (dict(status="not_established", result="too few trades"), "report"),
    *[(dict(status=status, result="no time", report=report), f"{report!r} is not a file committed under studies/id")
      for status in ("not_established", "dropped")
      for report in ("studies/idea-one/nope.md", "studies/idea-one", "ledger.csv", "studies/secret-idea/README.md",
                     "studies/idea-one/../secret-idea/README.md", "../work/studies/idea-one/README.md")],
    (dict(status="failed", result="edge 0.02", report=REPORT), "open_grade.json"),
    (dict(status="passed", result="edge 0.3", report=REPORT), "held_back_grade.json")])
def test_a_final_open_row_says_what_happened_and_where_to_read_it(started, fields, words):
    on_main = text(started)
    change(started, 1, **fields)
    only(ledger.check(started, on_main, today=DAY), "row 1", words)


def test_a_report_must_be_committed(started):
    (started / "studies" / "idea-one" / "new.md").write_text("The report.\n", encoding="utf-8")
    change(started, 1, status="not_established", result="too few trades", report="studies/idea-one/new.md")
    only(ledger.check(started, text(started), today=DAY), "row 1", "new.md")
    commit(started)
    assert ledger.check(started, text(started), today=DAY) == []


def test_a_study_may_be_dropped_with_a_reason_before_its_held_back_run(started):
    on_main = text(started)
    ledger.set_result(started, 1, "dropped", "the data is not for sale")
    assert ledger.check(started, on_main, today=DAY) == []


@pytest.mark.parametrize("name", ["held-back/idea-one", "held-back/idea-one.2"])
def test_a_study_may_not_be_dropped_after_its_held_back_run(started, monkeypatch, name):
    tag(started, monkeypatch, name, DAY)
    with pytest.raises(ValueError, match="dropped"):
        ledger.set_result(started, 1, "dropped", "no time")
    on_main = text(started)
    change(started, 1, status="dropped", result="no time")
    only(ledger.check(started, on_main, today=DAY), "row 1", "dropped", name)


def test_a_study_that_failed_its_open_years_may_not_be_dropped(started):
    on_main = text(started)
    write_study(started, "open_grade.json", {"passed": False})
    commit(started)
    with pytest.raises(ValueError, match="open_grade.json.*failed or not_established"):
        ledger.set_result(started, 1, "dropped", "no time")
    change(started, 1, status="dropped", result="no time")
    only(ledger.check(started, on_main, today=DAY), "row 1", "dropped", "open_grade.json", "failed or not_established")
    for status in ("failed", "not_established"):
        ledger.set_result(started, 1, status, "edge 0.02", REPORT)
        assert ledger.check(started, on_main, today=DAY) == []


def test_a_study_that_passed_its_open_years_may_be_dropped(started):
    on_main = text(started)
    write_study(started, "open_grade.json", {"passed": True})
    commit(started)
    ledger.set_result(started, 1, "dropped", "nobody could rebuild it")
    assert ledger.check(started, on_main, today=DAY) == []


def test_a_result_may_not_be_erased(started):
    ledger.set_result(started, 1, "not_established", "too few trades", REPORT)
    on_main = text(started)
    with pytest.raises(ValueError, match="report"):
        ledger.set_result(started, 1, "dropped", "no time")
    change(started, 1, status="dropped", result="no time", report="")
    only(ledger.check(started, on_main, today=DAY), "row 1", "report", "blank")
    change(started, 1, result="")
    problems = ledger.check(started, on_main, today=DAY)
    assert any("result" in p and "blank" in p for p in problems)
    assert any("report" in p and "blank" in p for p in problems)


@pytest.mark.parametrize("basis, needed, other", [
    ("held_back", "held_back_grade.json", "open_grade.json"),
    ("history_only", "open_grade.json", "held_back_grade.json")])
def test_passed_needs_the_grade_that_decides_it(repo, monkeypatch, basis, needed, other):
    write_rows(repo, [])
    register(Bars(repo), basis=basis, held_back_criteria=[("edge", ">", 0.0)] if basis == "held_back" else None)
    commit(repo)
    add(repo, bar="idea-one", title="Idea one")
    merge(repo)
    on_main = text(repo)
    tag(repo, monkeypatch, "held-back/idea-one", DAY)
    write_study(repo, other, {"passed": True})
    write_study(repo, "README.md", "The report.")
    commit(repo)
    start = git(repo, "rev-parse", "HEAD")
    for grade in ({"passed": False}, {}, {"passed": "true"}, None):
        git(repo, "reset", "--quiet", "--soft", start)                  # each grade is the first one
        if grade is None:
            write_study(repo, needed, {"passed": True})                 # written but not committed
        else:
            write_study(repo, needed, grade)
            commit(repo)
        change(repo, 1, status="registered", result="", report="")
        with pytest.raises(ValueError, match=needed):
            ledger.set_result(repo, 1, "passed", "edge 0.3", REPORT)
        change(repo, 1, status="passed", result="edge 0.3", report=REPORT)
        only(ledger.check(repo, on_main, today=DAY), "row 1", needed)
    commit(repo)
    ledger.set_result(repo, 1, "passed", "edge 0.3", REPORT)
    assert ledger.check(repo, on_main, today=DAY) == []


GRADES_AND_STATUSES = pytest.mark.parametrize("basis, open_years, held_back, allowed", [
    ("held_back", True, True, ["passed", "not_established"]),           # a mistake may be found later
    ("held_back", True, False, ["failed"]),
    ("held_back", True, None, ["not_established"]),                     # a run that crashed
    ("held_back", False, None, ["failed", "not_established"]),
    ("history_only", True, None, ["passed", "not_established"]),
    ("history_only", False, None, ["failed", "not_established"])])


def write_grades(repo, monkeypatch, basis, open_years, held_back, name="idea-one", studies="studies"):
    """Commit the grades of a study, with the tag of its run if its open years allowed one."""
    write_study(repo, "open_grade.json", {"passed": open_years}, name, studies)
    if held_back is not None:
        write_study(repo, "held_back_grade.json", {"passed": held_back}, name, studies)
    commit(repo)
    if basis == "held_back" and open_years:
        tag(repo, monkeypatch, f"held-back/{name}", DAY)


def offered(problem):
    """The statuses that a refusal tells the reader to give."""
    advice = problem.split("give its result as ")[1]
    return [status for status in ("passed", "failed", "not_established") if status in advice]


@GRADES_AND_STATUSES
def test_a_status_fits_the_grades_of_an_open_study(repo, monkeypatch, basis, open_years, held_back, allowed):
    write_rows(repo, [])
    register(Bars(repo), basis=basis, held_back_criteria=[("edge", ">", 0.0)] if basis == "held_back" else None)
    write_study(repo, "README.md", "The report.")
    commit(repo)
    add(repo, bar="idea-one", title="Idea one")
    on_main = text(repo)
    write_grades(repo, monkeypatch, basis, open_years, held_back)
    for status in ("passed", "failed", "not_established"):
        change(repo, 1, status="registered", result="", report="")
        if status not in allowed:
            with pytest.raises(ValueError, match=f"cannot be {status}"):
                ledger.set_result(repo, 1, status, "edge 0.02", REPORT)
        change(repo, 1, status=status, result="edge 0.02", report=REPORT)
        problems = ledger.check(repo, on_main, today=DAY)
        assert problems == [] if status in allowed else len(problems) == 1 and f"cannot be {status}" in problems[0]
    change(repo, 1, status="dropped", result="no time")
    problem, = ledger.check(repo, on_main, today=DAY)
    assert offered(problem) == allowed


def look_at_held_back(repo, monkeypatch, *grades, name="idea-one", studies="studies"):
    """Commit a held-back run and its grades, one after the other, and take the last one out again."""
    write_grades(repo, monkeypatch, "held_back", True, grades[0], name, studies)
    for passed in grades[1:]:
        write_study(repo, "held_back_grade.json", {"passed": passed}, name, studies)
        commit(repo)
    take_out(repo, "held_back_grade.json", name, studies)
    commit(repo)


@pytest.mark.parametrize("behind", [False, True])
@pytest.mark.parametrize("grades, allowed", [
    ([False], ["failed"]), ([True], ["passed", "not_established"]), ([False, True], ["failed"])])
def test_a_held_back_grade_that_was_taken_out_must_come_back_first(started, monkeypatch, grades, allowed, behind):
    on_main, before = text(started), git(started, "rev-parse", "HEAD")
    look_at_held_back(started, monkeypatch, *grades)
    if behind:                                      # only main has seen the grade
        merge_head(started)
        git(started, "switch", "--quiet", "--detach", before)
    for status in ("passed", "failed", "not_established", "dropped"):
        with pytest.raises(ValueError, match=f"cannot be {status}.*held_back_grade.json.*bring") as refusal:
            ledger.set_result(started, 1, status, "edge 0.02", REPORT)
        assert offered(str(refusal.value)) == allowed
        change(started, 1, status=status, result="edge 0.02", report=REPORT)
        only(ledger.check(started, on_main, today=DAY), "row 1", f"cannot be {status}", "bring")
        change(started, 1, status="registered", result="", report="")
    problem, = ledger.check(started, on_main, today=DAY + timedelta(days=15))
    assert "bring" in problem and offered(problem) == allowed
    write_study(started, "held_back_grade.json", {"passed": grades[0]})
    commit(started)
    for status in allowed:
        ledger.set_result(started, 1, status, "edge 0.02", REPORT)
        assert ledger.check(started, on_main, today=DAY) == []


def test_a_failed_held_back_grade_cannot_be_replaced_by_one_that_passed(started, monkeypatch):
    look_at_held_back(started, monkeypatch, False)
    write_study(started, "held_back_grade.json", {"passed": True})
    commit(started)
    for status in ("passed", "failed", "not_established", "dropped"):
        with pytest.raises(ValueError, match=f"cannot be {status}.*bring") as refusal:
            ledger.set_result(started, 1, status, "edge 0.3", REPORT)
        assert offered(str(refusal.value)) == ["failed"]


def test_a_failed_open_grade_that_was_taken_out_must_come_back_first(started):
    on_main = text(started)
    fail_open_years(started)
    take_out(started, "open_grade.json")
    commit(started)
    for status in ("passed", "failed", "not_established"):
        with pytest.raises(ValueError, match=f"cannot be {status}.*open_grade.json.*bring it back") as refusal:
            ledger.set_result(started, 1, status, "edge 0.02", REPORT)
        assert "allow" not in str(refusal.value)
        change(started, 1, status=status, result="edge 0.02", report=REPORT)
        only(ledger.check(started, on_main, today=DAY), "row 1", f"cannot be {status}", "bring it back")
        change(started, 1, status="registered", result="", report="")
    fail_open_years(started)
    ledger.set_result(started, 1, "not_established", "edge 0.02", REPORT)
    assert ledger.check(started, on_main, today=DAY) == []


@pytest.mark.parametrize("file", ["open_grade.json", "held_back_grade.json", "held_back_request.json"])
@pytest.mark.parametrize("content", [b"[]", b"{", b"\xff"])
def test_a_record_that_is_not_a_json_object_is_a_problem(started, monkeypatch, file, content):
    tag(started, monkeypatch, "held-back/idea-one", DAY)
    (started / "studies" / "idea-one" / file).write_bytes(content)
    commit_on(started, monkeypatch, DAY)
    only(ledger.check(started, text(started), today=DAY), "row 1", file, "JSON")


# ---- check: closed rows ----

@pytest.mark.parametrize("column", ["horizon", "owner", "prior_trials", "basis", "result", "report", "trials"])
def test_a_closed_row_leaks_nothing(started, column):
    change(started, 2, **{column: "4"})
    only(ledger.check(started, text(started), today=DAY), "row 2", column.replace("_", " "))


@pytest.mark.parametrize("column, value", [("title", "Gold on Mondays"), ("title", "Closed study 7"),
                                           ("fingerprint", "ab" * 31), ("fingerprint", "zz" * 32)])
def test_a_closed_row_has_a_set_title_and_a_real_fingerprint(started, column, value):
    change(started, 2, **{column: value})
    only(ledger.check(started, text(started), today=DAY), "row 2", column)


def test_a_finished_closed_row_shows_its_trials(started):
    on_main = text(started)
    ledger.set_result(started, 2, "failed", trials=5)
    assert ledger.check(started, on_main, today=DAY) == []
    on_main = text(started)
    ledger.set_result(started, 2, "failed", trials=6)
    assert ledger.check(started, on_main, today=DAY) == []              # a closed row's trials may be corrected
    change(started, 2, trials="")
    only(ledger.check(started, on_main, today=DAY), "row 2", "trials")


def test_a_closed_row_whose_bar_is_public_must_be_published(finished_closed):
    repo, content = finished_closed
    (repo / "bars" / "secret-idea.json").write_bytes(content)
    commit(repo)
    only(ledger.check(repo, text(repo), today=DAY), "row 3", "publish")


# ---- check: publishing ----

def test_publishing_needs_the_original_bar(finished_closed):
    repo, content = finished_closed
    on_main = text(repo)
    publish_row_3(repo, content)
    bar = json.loads(content)
    del bar["salt"]
    path = repo / "bars" / "secret-idea.json"
    path.write_text(json.dumps(bar), encoding="utf-8")
    commit(repo)
    problems = ledger.check(repo, on_main, today=DAY)
    assert any("row 3" in p and "fingerprint" in p for p in problems)

    # giving the row the new fingerprint does not help
    change(repo, 3, fingerprint=Bars(repo).fingerprint("secret-idea", "HEAD"))
    only(ledger.check(repo, on_main, today=DAY), "row 3", "fingerprint")


@pytest.mark.parametrize("column, value", [("date", "2026-01-06"), ("result", ""), ("report", ""),
                                           ("status", "registered")])
def test_a_half_done_publish_is_a_problem(finished_closed, column, value):
    repo, content = finished_closed
    on_main = text(repo)
    publish_row_3(repo, content)
    change(repo, 3, **{column: value})
    problems = ledger.check(repo, on_main, today=DAY)
    assert problems and all("row 3" in p for p in problems)
    assert any(column in p for p in problems)


def test_a_passed_closed_study_can_be_published_without_a_public_tag(started, private):
    # its held-back run, and so its tag, was in the private repo
    content, fingerprint = private_bar(private, started)
    add(started, closed_fingerprint=fingerprint)
    ledger.set_result(started, 3, "passed", trials=7)
    on_main = text(started)
    with pytest.raises(ValueError, match="held_back_grade.json"):
        publish_row_3(started, content)
    write_study(started, "held_back_grade.json", {"passed": True}, name="secret-idea")
    commit(started)
    ledger.publish(started, 3, "secret-idea", "Secret idea", "edge 0.3", "studies/secret-idea/README.md")
    assert ledger.check(started, on_main, today=DAY) == []


def test_publishing_does_not_lose_a_failed_held_back_grade(started, private):
    content, fingerprint = private_bar(private, started)
    add(started, closed_fingerprint=fingerprint)
    ledger.set_result(started, 3, "not_established", trials=7)
    write_study(started, "held_back_grade.json", {"passed": False}, name="secret-idea")
    commit(started)
    take_out(started, "held_back_grade.json", name="secret-idea")
    with pytest.raises(ValueError, match="cannot be not_established.*held_back_grade.json.*bring"):
        publish_row_3(started, content)


def test_an_unfinished_study_cannot_be_published(started, private):
    content, fingerprint = private_bar(private, started)
    add(started, closed_fingerprint=fingerprint)
    on_main = text(started)
    (started / "bars" / "secret-idea.json").write_bytes(content)
    commit(started)
    bar = json.loads(content)
    change(started, 3, title="Secret idea", visibility="open", result="none yet", report="none yet",
           **{k: str(bar[k]) for k in ("horizon", "owner", "trials", "prior_trials", "basis")})
    only(ledger.check(started, on_main, today=DAY), "row 3", "registered")


# ---- check: 14 days to report ----

def ask_again(repo, **request):
    """Commit a request for a second run, as a pull request branch would hold it."""
    write_study(repo, "held_back_request.json", {"after_error": "KeyError: close", **request})
    commit(repo)


@pytest.mark.parametrize("name, options", [
    ("held-back/idea-one", []), ("held-back/idea-one", ["-a", "-m", "note"]), ("held-back/idea-one.2", [])])
def test_a_result_is_due_14_days_after_the_tag(started, monkeypatch, name, options):
    tag(started, monkeypatch, name, DAY, *options)
    main = text(started)
    assert ledger.check(started, main, today=DAY + timedelta(days=14)) == []
    only(ledger.check(started, main, today=DAY + timedelta(days=15)), "row 1", "2026-01-05", "14 days")
    ledger.set_result(started, 1, "not_established", "it crashed", REPORT)
    assert ledger.check(started, main, today=DAY + timedelta(days=99)) == []


def test_a_second_request_in_a_pull_request_clears_an_overdue_row(started, monkeypatch):
    tag(started, monkeypatch, "held-back/idea-one", DAY)
    main, asked = text(started), DAY + timedelta(days=20)
    only(ledger.check(started, main, today=asked), "row 1", "2026-01-05")
    git(started, "switch", "--quiet", "-c", "second-run")
    ask_again(started, date=asked.isoformat())
    assert ledger.check(started, main, today=asked) == []
    assert ledger.check(started, main, today=asked + timedelta(days=14)) == []
    only(ledger.check(started, main, today=asked + timedelta(days=15)), "row 1", "2026-01-25")


def test_the_second_tag_restarts_the_14_days(started, monkeypatch):
    tag(started, monkeypatch, "held-back/idea-one", DAY)
    ask_again(started, date="2026-01-10")
    tag(started, monkeypatch, "held-back/idea-one.2", DAY + timedelta(days=10))
    main = text(started)
    for asked in ("2026-01-10", "2026-01-28", "2099-01-01"):            # the run has begun, so the request is history
        write_study(started, "held_back_request.json", {"after_error": "KeyError: close", "date": asked, "end": "x"})
        commit(started)
        assert ledger.check(started, main, today=DAY + timedelta(days=24)) == []
        only(ledger.check(started, main, today=DAY + timedelta(days=25)), "row 1", "2026-01-15")


def test_a_second_request_may_not_move_later_than_the_one_on_main(started, monkeypatch):
    tag(started, monkeypatch, "held-back/idea-one", DAY)
    ask_again(started, date="2026-01-10")
    git(started, "push", "--quiet", "origin", "HEAD:main")
    main, day = text(started), date(2026, 1, 20)
    assert ledger.check(started, main, today=day) == []
    ask_again(started, date="2026-01-09")
    assert ledger.check(started, main, today=day) == []
    ask_again(started, date="2026-01-11")
    only(ledger.check(started, main, today=day), "row 1", "2026-01-11", "2026-01-10")


@pytest.mark.parametrize("options", [[], ["-a", "-m", "note"]])
@pytest.mark.parametrize("name, words", [
    ("idea-one", "row 1"), ("idea-one.2", "row 1"), ("no-such-bar", "no-such-bar")])
def test_a_held_back_tag_needs_a_commit_date(started, name, words, options):
    git(started, "tag", *options, f"held-back/{name}", "HEAD^{tree}")
    only(ledger.check(started, text(started), today=DAY), words, f"held-back/{name}", "date")


def test_a_held_back_tag_may_not_be_from_the_future(started, monkeypatch):
    tag(started, monkeypatch, "held-back/idea-one", DAY + timedelta(days=1))
    only(ledger.check(started, text(started), today=DAY), "row 1", "held-back/idea-one", "future")
    assert ledger.check(started, text(started), today=DAY + timedelta(days=1)) == []


@pytest.mark.parametrize("file, record, status", [
    ("held_back_grade.json", {"passed": False}, "failed"),
    ("held_back_request.json", {"after_error": "KeyError: close", "date": "2026-01-05"}, "not_established")])
def test_a_held_back_run_without_its_tag_is_a_problem(started, monkeypatch, file, record, status):
    write_study(started, file, record)
    commit(started)
    only(ledger.check(started, text(started), today=DAY), "row 1", file, "held-back/idea-one")
    ledger.set_result(started, 1, status, "edge 0.02", REPORT)
    only(ledger.check(started, text(started), today=DAY), "row 1", file, "held-back/idea-one")
    tag(started, monkeypatch, "held-back/idea-one", DAY)
    assert ledger.check(started, text(started), today=DAY) == []


def test_a_first_request_needs_no_tag_yet(started):
    ask_again(started, date="2026-01-05", after_error="")
    assert ledger.check(started, text(started), today=DAY) == []


def test_a_failed_open_grade_is_due_too(started, monkeypatch):
    write_study(started, "open_grade.json", {"passed": True})
    commit_on(started, monkeypatch, DAY - timedelta(days=30))
    main = text(started)
    assert ledger.check(started, main, today=DAY) == []
    write_study(started, "open_grade.json", {"passed": False})
    commit_on(started, monkeypatch, DAY)
    write_study(started, "open_grade.json", {"passed": False, "note": "touched"})      # does not move the day
    commit_on(started, monkeypatch, DAY + timedelta(days=9))
    assert ledger.check(started, main, today=DAY + timedelta(days=14)) == []
    only(ledger.check(started, main, today=DAY + timedelta(days=15)), "row 1", "2026-01-05", "open_grade.json")
    ledger.set_result(started, 1, "failed", "edge 0.02", REPORT)
    assert ledger.check(started, main, today=DAY + timedelta(days=99)) == []


def take_out(repo, file, name="idea-one", studies="studies"):
    (repo / studies / name / file).unlink()


def test_taking_a_failed_open_grade_out_changes_nothing(started, monkeypatch):
    main = text(started)
    write_study(started, "open_grade.json", {"passed": False})
    commit_on(started, monkeypatch, DAY)
    take_out(started, "open_grade.json")
    commit_on(started, monkeypatch, DAY + timedelta(days=2))
    assert ledger.check(started, main, today=DAY + timedelta(days=14)) == []
    only(ledger.check(started, main, today=DAY + timedelta(days=15)), "row 1", "2026-01-05", "open_grade.json",
         "taking the file out", "bring it back", "failed or not_established")
    with pytest.raises(ValueError, match="dropped.*open_grade.json.*bring it back.*failed or not_established"):
        ledger.set_result(started, 1, "dropped", "no time")
    change(started, 1, status="dropped", result="no time")
    only(ledger.check(started, main, today=DAY), "row 1", "dropped", "open_grade.json", "bring it back")

    # and a second failure does not start the days again
    change(started, 1, status="registered", result="")
    write_study(started, "open_grade.json", {"passed": False, "second": "try"})
    commit_on(started, monkeypatch, DAY + timedelta(days=9))
    only(ledger.check(started, main, today=DAY + timedelta(days=15)), "row 1", "2026-01-05", "open_grade.json")


def test_a_later_grade_that_passes_ends_the_days_of_a_failed_one(started, monkeypatch):
    main = text(started)
    write_study(started, "open_grade.json", {"passed": False})
    commit_on(started, monkeypatch, DAY)
    write_study(started, "open_grade.json", {"passed": True})
    commit_on(started, monkeypatch, DAY + timedelta(days=9))
    assert ledger.check(started, main, today=DAY + timedelta(days=99)) == []
    ledger.set_result(started, 1, "dropped", "nobody could rebuild it")
    assert ledger.check(started, main, today=DAY + timedelta(days=99)) == []


@pytest.mark.parametrize("gone", [False, True])
@pytest.mark.parametrize("passed", [False, True])
def test_the_open_grade_of_a_history_only_study_is_its_last_look(started, monkeypatch, passed, gone):
    add_bar(started, "old-idea", basis="history_only", held_back_criteria=None)
    add(started, bar="old-idea", title="Old idea")
    merge(started)
    main = text(started)
    assert ledger.check(started, main, today=DAY + timedelta(days=99)) == []
    write_study(started, "open_grade.json", {"passed": passed}, name="old-idea")
    commit_on(started, monkeypatch, DAY)
    write_study(started, "open_grade.json", {"passed": passed, "note": "touched"}, name="old-idea")
    commit_on(started, monkeypatch, DAY + timedelta(days=5))
    if gone:
        take_out(started, "open_grade.json", name="old-idea")
        commit_on(started, monkeypatch, DAY + timedelta(days=9))
    words = ["row 3", "studies/old-idea/open_grade.json", "last look", *(["bring it back"] if gone else [])]
    assert ledger.check(started, main, today=DAY + timedelta(days=14)) == []
    only(ledger.check(started, main, today=DAY + timedelta(days=15)), "2026-01-05", "14 days", *words)
    with pytest.raises(ValueError, match="dropped.*last look") as refusal:
        ledger.set_result(started, 3, "dropped", "no time")
    assert offered(str(refusal.value)) == ["passed" if passed else "failed", "not_established"]
    change(started, 3, status="dropped", result="no time")
    only(ledger.check(started, main, today=DAY), "dropped", *words)


def test_a_failed_open_grade_may_not_be_from_the_future(started, monkeypatch):
    write_study(started, "open_grade.json", {"passed": False})
    commit_on(started, monkeypatch, DAY + timedelta(days=1))
    only(ledger.check(started, text(started), today=DAY), "row 1", "open_grade.json", "future")


@pytest.mark.parametrize("after_error", ["", "  ", None])
def test_a_first_request_gives_no_extra_time(started, monkeypatch, after_error):
    tag(started, monkeypatch, "held-back/idea-one", DAY)
    ask_again(started, date="2026-01-18", after_error=after_error)
    only(ledger.check(started, text(started), today=DAY + timedelta(days=15)), "row 1", "2026-01-05")


def test_an_uncommitted_request_gives_no_extra_time(started, monkeypatch):
    tag(started, monkeypatch, "held-back/idea-one", DAY)
    ask_again(started, date="2026-01-18", after_error="")
    path = started / "studies" / "idea-one" / "held_back_request.json"
    path.write_text(json.dumps({"after_error": "KeyError: close", "date": "2026-01-18"}), encoding="utf-8")
    only(ledger.check(started, text(started), today=DAY + timedelta(days=15)), "row 1", "2026-01-05")


@pytest.mark.parametrize("request_date", [{}, {"date": "soon"}, {"date": 5}, {"date": "2099-01-01"}])
def test_a_second_request_without_a_usable_date_is_a_problem(started, monkeypatch, request_date):
    # A date in the future would put the result off for as long as anyone liked.
    tag(started, monkeypatch, "held-back/idea-one", DAY)
    ask_again(started, **request_date)
    only(ledger.check(started, text(started), today=DAY + timedelta(days=1)), "row 1", "held_back_request.json", "date")


def test_a_bar_whose_name_ends_in_2_keeps_its_own_tag(started, monkeypatch):
    add_bar(started, "idea-one-2")
    add(started, bar="idea-one-2", title="Another idea")
    commit(started)
    tag(started, monkeypatch, "held-back/idea-one-2", DAY)
    only(ledger.check(started, text(started), today=DAY + timedelta(days=15)), "row 3")


def test_the_clock_is_used_when_no_day_is_given(started, monkeypatch):
    tag(started, monkeypatch, "held-back/idea-one", datetime.now(timezone.utc).date() - timedelta(days=15))
    only(ledger.check(started, text(started)), "row 1")


# ---- check_closed ----

@pytest.fixture
def public(started):
    """The public repo with row 2 no longer closed, since no private bar has its made-up fingerprint."""
    change(started, 2, visibility="open")
    merge(started)
    return started


@pytest.fixture
def closed_row(public, private):
    """Row 3 on public main is a closed study, still registered, whose bar is on the private main."""
    _, fingerprint = private_bar(private, public)
    merge_head(private)
    add(public, closed_fingerprint=fingerprint)
    merge(public)
    return private, public


def merge_head(repo):
    git(repo, "push", "--quiet", "origin", "HEAD:main")


def write_closed(repo, file, record, name="secret-idea"):
    write_study(repo, file, record, name=name, studies="closed/studies")


def test_a_closed_study_that_has_seen_nothing_is_not_due(closed_row):
    private, public = closed_row
    write_closed(private, "open_grade.json", {"passed": True})
    commit(private)
    assert ledger.check_closed(private, public, today=DAY + timedelta(days=99)) == []


@pytest.mark.parametrize("look", ["run", "failed", "failed and taken out"])
def test_a_closed_study_has_the_same_14_days(closed_row, monkeypatch, look):
    private, public = closed_row
    if look == "run":
        tag(private, monkeypatch, "held-back/secret-idea", DAY)
    else:
        write_closed(private, "open_grade.json", {"passed": False})
        commit_on(private, monkeypatch, DAY)
    if look == "failed and taken out":
        take_out(private, "open_grade.json", name="secret-idea", studies="closed/studies")
        commit_on(private, monkeypatch, DAY + timedelta(days=2))
    assert ledger.check_closed(private, public, today=DAY + timedelta(days=14)) == []
    late = DAY + timedelta(days=15)
    only(ledger.check_closed(private, public, today=late), "row 3", "secret-idea", "2026-01-05", "14 days",
         "held-back/secret-idea" if look == "run" else "closed/studies/secret-idea/open_grade.json")

    # only what is on the public main counts
    ledger.set_result(public, 3, "not_established", trials=7)
    commit(public)
    assert len(ledger.check_closed(private, public, today=late)) == 1
    merge_head(public)
    if look == "failed and taken out":
        only(ledger.check_closed(private, public, today=late), "row 3", "cannot be not_established", "bring it back")
        write_closed(private, "open_grade.json", {"passed": False})
        commit(private)
    assert ledger.check_closed(private, public, today=late) == []


def close_row_3(public, status, trials=7):
    ledger.set_result(public, 3, status, trials=trials)
    merge(public)


@pytest.mark.parametrize("look", ["run", "failed", "failed and taken out"])
def test_a_closed_study_may_not_be_dropped_after_a_look(closed_row, monkeypatch, look):
    private, public = closed_row
    close_row_3(public, "dropped")
    assert ledger.check_closed(private, public, today=DAY) == []
    if look == "run":
        tag(private, monkeypatch, "held-back/secret-idea", DAY)
    else:
        write_closed(private, "open_grade.json", {"passed": False})
        commit_on(private, monkeypatch, DAY)
    if look == "failed and taken out":
        take_out(private, "open_grade.json", name="secret-idea", studies="closed/studies")
        commit(private)
    only(ledger.check_closed(private, public, today=DAY), "row 3", "secret-idea", "dropped",
         "held-back/secret-idea" if look == "run" else "closed/studies/secret-idea/open_grade.json")
    if look == "failed and taken out":
        write_closed(private, "open_grade.json", {"passed": False})
        commit(private)
    close_row_3(public, "not_established")
    assert ledger.check_closed(private, public, today=DAY) == []


def test_a_closed_history_only_study_may_not_be_dropped_after_its_open_grade(public, private):
    bars = Bars(private, "closed/bars", ledger_repo=public)
    register(bars, "old-idea", basis="history_only", held_back_criteria=None)
    commit(private)
    add(public, closed_fingerprint=bars.fingerprint("old-idea", "HEAD"))
    close_row_3(public, "dropped", trials=4)
    write_closed(private, "open_grade.json", {"passed": True}, name="old-idea")
    commit(private)
    only(ledger.check_closed(private, public, today=DAY), "row 3", "old-idea", "dropped", "last look")
    close_row_3(public, "passed", trials=4)
    assert ledger.check_closed(private, public, today=DAY) == []


@pytest.mark.parametrize("basis, needed, other", [
    ("held_back", "held_back_grade.json", "open_grade.json"),
    ("history_only", "open_grade.json", "held_back_grade.json")])
def test_a_closed_study_passed_only_if_its_deciding_grade_says_so(public, private, monkeypatch, basis, needed, other):
    bars = Bars(private, "closed/bars", ledger_repo=public)
    register(bars, "idea-two", basis=basis, held_back_criteria=[("edge", ">", 0.0)] if basis == "held_back" else None)
    write_closed(private, other, {"passed": True}, name="idea-two")
    tag(private, monkeypatch, "held-back/idea-two", DAY)
    add(public, closed_fingerprint=bars.fingerprint("idea-two", "HEAD"))
    close_row_3(public, "passed", trials=4)
    path = f"closed/studies/idea-two/{needed}"
    only(ledger.check_closed(private, public, today=DAY), "row 3", "idea-two", "passed", path)
    write_closed(private, needed, {"passed": False}, name="idea-two")
    commit(private)
    only(ledger.check_closed(private, public, today=DAY), "row 3", "idea-two", "passed", path)
    git(private, "reset", "--quiet", "--soft", "HEAD~1")                # as if that grade had never been there
    write_closed(private, needed, {"passed": True}, name="idea-two")
    commit(private)
    assert ledger.check_closed(private, public, today=DAY) == []


@GRADES_AND_STATUSES
def test_a_status_fits_the_grades_of_a_closed_study(
        public, private, monkeypatch, basis, open_years, held_back, allowed):
    bars = Bars(private, "closed/bars", ledger_repo=public)
    register(bars, "idea-two", basis=basis, held_back_criteria=[("edge", ">", 0.0)] if basis == "held_back" else None)
    write_grades(private, monkeypatch, basis, open_years, held_back, "idea-two", "closed/studies")
    add(public, closed_fingerprint=bars.fingerprint("idea-two", "HEAD"))
    for status in ("passed", "failed", "not_established"):
        close_row_3(public, status, trials=4)
        problems = ledger.check_closed(private, public, today=DAY)
        assert problems == [] if status in allowed else len(problems) == 1 and f"cannot be {status}" in problems[0]
    close_row_3(public, "dropped", trials=4)
    problem, = ledger.check_closed(private, public, today=DAY)
    assert offered(problem) == allowed


@pytest.mark.parametrize("passed, allowed", [(False, ["failed"]), (True, ["passed", "not_established"])])
def test_a_closed_held_back_grade_that_was_taken_out_must_come_back(closed_row, monkeypatch, passed, allowed):
    private, public = closed_row
    look_at_held_back(private, monkeypatch, passed, name="secret-idea", studies="closed/studies")
    for status in ("passed", "failed", "not_established", "dropped"):
        close_row_3(public, status)
        problem, = ledger.check_closed(private, public, today=DAY)
        assert f"cannot be {status}" in problem and "bring" in problem and offered(problem) == allowed
    write_closed(private, "held_back_grade.json", {"passed": passed})
    commit(private)
    close_row_3(public, allowed[0])
    assert ledger.check_closed(private, public, today=DAY) == []


def test_a_finished_closed_row_shows_the_tries_of_its_bar(closed_row):
    private, public = closed_row
    close_row_3(public, "not_established", trials=5)
    only(ledger.check_closed(private, public, today=DAY), "row 3", "secret-idea", "5", "7", "trials",
         "set_result in the public repo")


@pytest.mark.parametrize("how", ["edited", "deleted"])
@pytest.mark.parametrize("status", ["registered", "not_established"])
def test_a_closed_row_needs_its_bar(closed_row, how, status):
    private, public = closed_row
    if status != "registered":
        close_row_3(public, status)
    path = private / "closed" / "bars" / "secret-idea.json"
    if how == "edited":
        path.write_bytes(path.read_bytes().replace(b"0.25", b"0.02"))
    else:
        path.unlink()
    assert ledger.check_closed(private, public, today=DAY) == []         # not committed, so not up for merging
    commit(private)
    only(ledger.check_closed(private, public, today=DAY), "row 3", "no bar in closed/bars/", "merge main into it",
         "bring the original back")


def test_a_published_study_is_left_to_the_public_check(closed_row):
    # its records may have moved to the public repo with it
    private, public = closed_row
    close_row_3(public, "passed")
    assert len(ledger.check_closed(private, public, today=DAY)) == 1
    change(public, 3, visibility="open", title="Secret idea")
    merge(public)
    assert ledger.check_closed(private, public, today=DAY) == []


def test_a_closed_history_only_study_is_due_after_its_open_grade(public, private, monkeypatch):
    bars = Bars(private, "closed/bars", ledger_repo=public)
    register(bars, "old-idea", basis="history_only", held_back_criteria=None)
    commit(private)
    add(public, closed_fingerprint=bars.fingerprint("old-idea", "HEAD"))
    merge(public)
    write_closed(private, "open_grade.json", {"passed": True}, name="old-idea")
    commit_on(private, monkeypatch, DAY)
    assert ledger.check_closed(private, public, today=DAY + timedelta(days=14)) == []
    only(ledger.check_closed(private, public, today=DAY + timedelta(days=15)), "row 3", "old-idea", "last look")


def test_a_second_request_of_a_closed_study_is_compared_with_the_private_main(closed_row, monkeypatch):
    private, public = closed_row
    tag(private, monkeypatch, "held-back/secret-idea", DAY)
    write_closed(private, "held_back_request.json", {"after_error": "KeyError: close", "date": "2026-01-15"})
    merge(private)
    assert ledger.check_closed(private, public, today=date(2026, 1, 29)) == []
    only(ledger.check_closed(private, public, today=date(2026, 1, 30)), "row 3", "2026-01-15")
    write_closed(private, "held_back_request.json", {"after_error": "KeyError: close", "date": "2026-01-20"})
    commit(private)
    only(ledger.check_closed(private, public, today=date(2026, 1, 29)), "row 3", "2026-01-20", "2026-01-15")


def test_a_closed_run_needs_its_tag_and_a_date(closed_row):
    private, public = closed_row
    write_closed(private, "held_back_grade.json", {"passed": True})
    commit(private)
    only(ledger.check_closed(private, public, today=DAY), "row 3", "secret-idea", "tag held-back/secret-idea")
    git(private, "tag", "held-back/secret-idea", "HEAD^{tree}")
    only(ledger.check_closed(private, public, today=DAY), "row 3", "secret-idea", "no date")


def test_a_closed_record_that_cannot_be_read_is_a_problem(closed_row, monkeypatch):
    private, public = closed_row
    write_closed(private, "open_grade.json", [])
    commit_on(private, monkeypatch, DAY)
    only(ledger.check_closed(private, public, today=DAY), "row 3", "closed/studies/secret-idea/open_grade.json", "JSON")


def test_a_closed_bar_without_a_row_is_not_a_problem(closed_row, monkeypatch):
    private, public = closed_row
    register(Bars(private, "closed/bars", ledger_repo=public), "next-idea")
    (private / "closed" / "bars" / ".gitkeep").write_bytes(b"")
    tag(private, monkeypatch, "held-back/next-idea", DAY)
    assert ledger.check_closed(private, public, today=DAY + timedelta(days=99)) == []


def test_no_closed_bar_has_a_row_before_the_public_ledger_exists(private, repo, monkeypatch):
    private_bar(private, repo)
    tag(private, monkeypatch, "held-back/secret-idea", DAY)
    assert ledger.check_closed(private, repo, today=DAY + timedelta(days=99)) == []


def test_a_file_in_closed_bars_that_is_not_a_bar_is_a_problem(closed_row):
    private, public = closed_row
    bar = json.loads((private / "closed" / "bars" / "secret-idea.json").read_text(encoding="utf-8"))
    del bar["salt"]
    (private / "closed" / "bars" / "secret-idea.json").write_text(json.dumps(bar), encoding="utf-8")
    (private / "closed" / "bars" / "notes.txt").write_text("a note", encoding="utf-8")
    commit(private)
    problems = ledger.check_closed(private, public, today=DAY)
    assert len(problems) == 3 and any("row 3: no bar" in p for p in problems)
    assert any("closed/bars/notes.txt" in p for p in problems)
    assert any("closed/bars/secret-idea.json" in p and "salt" in p for p in problems)


def test_a_public_ledger_that_cannot_be_read_is_a_problem(closed_row):
    private, public = closed_row
    (public / "ledger.csv").write_text("id,date\n", encoding="utf-8")
    merge(public)
    only(ledger.check_closed(private, public, today=DAY), "origin/main", "columns")


# ---- the command ----

def run_check(repo, monkeypatch, capsys, *options):
    monkeypatch.chdir(repo)
    code = ledger.main(["check", *options])
    return code, capsys.readouterr().out


def test_command_compares_with_origin_main(started, monkeypatch, capsys):
    assert run_check(started, monkeypatch, capsys)[0] == 0
    change(started, 1, date="2026-01-06")
    change(started, 2, horizon="short")
    code, out = run_check(started, monkeypatch, capsys)
    assert code == 1 and "row 1" in out and "row 2" in out


def test_command_accepts_a_main_that_never_had_a_ledger(repo, monkeypatch, capsys):
    write_rows(repo, [])
    commit(repo)
    assert run_check(repo, monkeypatch, capsys)[0] == 0


def test_command_fails_without_origin_main(started, monkeypatch, capsys):
    git(started, "update-ref", "-d", "refs/remotes/origin/main")
    code, out = run_check(started, monkeypatch, capsys)
    assert code == 1 and "origin/main" in out


def test_command_fails_if_main_has_lost_its_ledger(started, monkeypatch, capsys):
    # A side branch from before the ledger is merged in as well, since git log follows only such a
    # branch by default and would then report that the file never existed.
    first = git(started, "rev-list", "--max-parents=0", "HEAD")
    kept = text(started)
    git(started, "rm", "--quiet", "ledger.csv")
    git(started, "commit", "--quiet", "-m", "lose it")
    tree = git(started, "rev-parse", "HEAD^{tree}")
    joined = git(started, "commit-tree", tree, "-p", "HEAD", "-p", first, "-m", "join")
    git(started, "push", "--quiet", "origin", f"{joined}:refs/heads/main")
    (started / "ledger.csv").write_bytes(kept.encode("utf-8"))
    code, out = run_check(started, monkeypatch, capsys)
    assert code == 1 and "origin/main" in out and "ledger.csv" in out


def test_command_can_compare_with_main_as_it_was_before_a_push(started, monkeypatch, capsys):
    before = git(started, "rev-parse", "HEAD")
    write_rows(started, rows(started)[:1])
    merge(started)                                  # now main is what is being checked
    assert run_check(started, monkeypatch, capsys, "--main", "")[0] == 0        # empty means origin/main
    code, out = run_check(started, monkeypatch, capsys, "--main", before)
    assert code == 1 and "row 2" in out and "missing" in out


def test_command_when_the_push_made_main(started, monkeypatch, capsys):
    # GitHub gives zeros for the commit before a branch existed, so every row is new
    assert run_check(started, monkeypatch, capsys, "--main", "0" * 40)[0] == 0
    ledger.set_result(started, 1, "not_established", "too few trades", REPORT)
    code, out = run_check(started, monkeypatch, capsys, "--main", "0" * 40)
    assert code == 1 and "a new row must" in out


def test_command_fails_if_the_commit_before_a_push_is_gone(started, monkeypatch, capsys):
    code, out = run_check(started, monkeypatch, capsys, "--main", "1" * 40)
    assert code == 1 and "could not be read" in out


def run_check_closed(repo, monkeypatch, capsys, *options):
    monkeypatch.chdir(repo)
    code = ledger.main(["check-closed", *options])
    return code, capsys.readouterr().out


def test_command_check_closed(closed_row, monkeypatch, capsys):
    private, public = closed_row
    git(private.parent, "clone", "--quiet", str(public.parent / "origin.git"), "research")
    assert run_check_closed(private, monkeypatch, capsys)[0] == 0               # ../research is the default
    tag(private, monkeypatch, "held-back/secret-idea", DAY)
    for options in ([], [str(public)]):
        code, out = run_check_closed(private, monkeypatch, capsys, *options)
        assert code == 1 and "row 3" in out and "secret-idea" in out


@pytest.mark.parametrize("path", ["../nowhere", ".", "../origin.git"])
def test_command_check_closed_fails_if_it_cannot_check(closed_row, monkeypatch, capsys, path):
    code, out = run_check_closed(closed_row[0], monkeypatch, capsys, path)
    assert code == 1 and "could not be checked" in out


def test_command_check_closed_fails_without_the_public_main(closed_row, monkeypatch, capsys):
    private, public = closed_row
    git(public, "update-ref", "-d", "refs/remotes/origin/main")
    code, out = run_check_closed(private, monkeypatch, capsys, str(public))
    assert code == 1 and "could not be checked" in out


def test_command_has_no_way_to_write(capsys):
    with pytest.raises(SystemExit) as stop:
        ledger.main(["add"])
    assert stop.value.code != 0
    capsys.readouterr()
