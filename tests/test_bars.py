"""Tests for rightbasis.bars. Temporary repos with a bare folder as the remote; no network."""

import hashlib
import json

import numpy as np
import pytest
from helpers import GOOD, clone, commit, git, make_ready, merge, register, write_ledger

from rightbasis.bars import Bars, GitError, NotFrozen, NotInLedger, run_git


def lower_the_bar(path):
    text = path.read_text(encoding="utf-8")
    assert "0.25" in text
    path.write_bytes(text.replace("0.25", "0.02").encode("utf-8"))


# ---- states ----

def test_absent(repo):
    assert Bars(repo).state("idea-one")[0] == "absent"
    with pytest.raises(NotFrozen, match="register"):
        Bars(repo).grade("idea-one", GOOD, "open")


def test_uncommitted_is_draft(repo):
    bars = Bars(repo)
    register(bars)
    assert bars.state("idea-one")[0] == "draft"
    git(repo, "add", "--all")                       # staged is still not committed
    assert bars.state("idea-one")[0] == "draft"
    with pytest.raises(NotFrozen, match="draft"):
        bars.grade("idea-one", GOOD, "open")


def test_on_a_branch_is_proposed(repo):
    bars = Bars(repo)
    git(repo, "switch", "--quiet", "-c", "idea")
    register(bars)
    commit(repo)
    assert bars.state("idea-one")[0] == "proposed"
    git(repo, "push", "--quiet", "origin", "idea")
    assert bars.state("idea-one")[0] == "proposed"
    with pytest.raises(NotFrozen, match="pull request"):
        bars.grade("idea-one", GOOD, "open")


def test_merged_is_frozen(repo):
    bars = Bars(repo)
    make_ready(bars)
    assert bars.state("idea-one")[0] == "frozen"
    assert bars.grade("idea-one", GOOD, "open")["passed"] is True


def test_a_squash_merge_made_elsewhere_is_seen(repo):
    bars = Bars(repo)
    git(repo, "switch", "--quiet", "-c", "idea")
    register(bars)
    commit(repo)
    write_ledger(repo, bars.fingerprint("idea-one", "HEAD"))
    commit(repo)
    git(repo, "push", "--quiet", "origin", "idea")
    other = clone(repo)
    git(other, "merge", "--quiet", "--squash", "origin/idea")
    merge(other)
    assert bars.state("idea-one")[0] == "frozen"
    assert bars.grade("idea-one", GOOD, "open")["passed"] is True


def test_main_is_fetched_even_when_the_repo_follows_only_another_branch(repo):
    bars = Bars(repo)
    git(repo, "config", "remote.origin.fetch", "+refs/heads/idea:refs/remotes/origin/idea")
    register(bars)
    other = clone(repo)
    (other / "bars").mkdir()
    (other / "bars" / "idea-one.json").write_bytes((repo / "bars" / "idea-one.json").read_bytes())
    merge(other)
    assert bars.state("idea-one")[0] == "frozen"


@pytest.mark.parametrize("committed, state", [(True, "proposed"), (False, "draft")])
def test_edit_after_merge_is_caught(repo, committed, state):
    bars = Bars(repo)
    path = make_ready(bars)
    lower_the_bar(path)
    if committed:
        commit(repo)
    assert bars.state("idea-one")[0] == state
    with pytest.raises(NotFrozen, match="differs"):
        bars.grade("idea-one", GOOD, "open")


def test_a_bar_changed_on_main_is_caught(repo):
    bars = Bars(repo)
    make_ready(bars)
    other = clone(repo)
    lower_the_bar(other / "bars" / "idea-one.json")
    merge(other)
    with pytest.raises(NotFrozen, match="differs"):
        bars.grade("idea-one", GOOD, "open")


def test_a_bar_missing_from_this_copy_is_refused(repo):
    bars = Bars(repo)
    make_ready(bars).unlink()
    state, detail = bars.state("idea-one")
    assert state == "absent" and "origin/main" in detail
    with pytest.raises(NotFrozen):
        bars.require_ready("idea-one")


@pytest.mark.parametrize("kind", ["tag", "branch"])
def test_a_local_name_cannot_stand_in_for_main(repo, kind):
    # git looks up a tag or local branch called origin/main before the real one
    bars = Bars(repo)
    register(bars)
    commit(repo)
    git(repo, kind, "origin/main", "HEAD")
    assert bars.state("idea-one")[0] == "proposed"
    with pytest.raises(FileNotFoundError):
        bars.fingerprint("idea-one")
    with pytest.raises(NotFrozen):
        bars.grade("idea-one", GOOD, "open")


def test_a_forged_copy_of_main_is_undone_by_the_fetch(repo):
    bars = Bars(repo)
    lower_the_bar(make_ready(bars))
    commit(repo)
    write_ledger(repo, bars.fingerprint("idea-one", "HEAD"))
    commit(repo)
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    with pytest.raises(NotFrozen, match="differs"):
        bars.grade("idea-one", GOOD, "open")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    assert bars.state("idea-one")[0] == "proposed"


def test_a_local_replacement_of_main_is_ignored(repo):
    # git replace makes every ordinary git command show another commit in place of main's
    bars = Bars(repo)
    lower_the_bar(make_ready(bars))
    commit(repo)
    write_ledger(repo, bars.fingerprint("idea-one", "HEAD"))
    commit(repo)
    fake = git(repo, "commit-tree", "HEAD^{tree}", "-m", "fake")
    git(repo, "replace", git(repo, "rev-parse", "refs/remotes/origin/main"), fake)
    assert "0.02" in git(repo, "show", "origin/main:bars/idea-one.json")
    with pytest.raises(NotFrozen, match="differs"):
        bars.grade("idea-one", GOOD, "open")
    assert bars.state("idea-one")[0] == "proposed"


def test_a_failed_fetch_is_a_refusal(repo):
    bars = Bars(repo)
    make_ready(bars)
    assert "last fetch" not in bars.state("idea-one")[1]
    git(repo, "remote", "set-url", "origin", str(repo.parent / "gone.git"))
    state, detail = bars.state("idea-one")
    assert state == "frozen" and "last fetch" in detail
    with pytest.raises(NotFrozen, match="could not be reached"):
        bars.require_ready("idea-one")
    with pytest.raises(NotFrozen, match="could not be reached"):
        bars.grade("idea-one", GOOD, "open")


def test_a_damaged_main_is_an_error_not_a_missing_bar(repo):
    bars = Bars(repo)
    make_ready(bars)
    (repo / ".git/refs/remotes/origin/main").write_text("1" * 40 + "\n", encoding="utf-8")
    with pytest.raises(GitError):
        bars.fingerprint("idea-one")
    with pytest.raises(GitError):
        register(bars, "idea-two")


def test_a_failed_ledger_fetch_is_a_refusal(repo, private):
    bars = Bars(private, "closed/bars", ledger_repo=repo)
    make_ready(bars)
    git(repo, "remote", "set-url", "origin", str(repo.parent / "gone.git"))
    with pytest.raises(NotFrozen, match="could not be reached"):
        bars.require_ready("idea-one")


# ---- the ledger ----

@pytest.mark.parametrize("closed", [False, True])
def test_grade_needs_a_ledger_row(repo, private, closed):
    bars = Bars(private, "closed/bars", ledger_repo=repo) if closed else Bars(repo)
    register(bars)
    merge(bars.root)
    with pytest.raises(NotInLedger, match="ledger.csv"):     # no ledger at all
        bars.grade("idea-one", GOOD, "open")
    fingerprint = bars.fingerprint("idea-one")
    write_ledger(repo, "0" * 64)
    merge(repo)
    with pytest.raises(NotInLedger, match=fingerprint):      # a row for some other bar
        bars.grade("idea-one", GOOD, "open")
    write_ledger(repo, fingerprint)
    commit(repo)
    with pytest.raises(NotInLedger):                         # the row is here but not on main
        bars.grade("idea-one", GOOD, "open")
    git(repo, "push", "--quiet", "origin", "HEAD:main")
    assert bars.grade("idea-one", GOOD, "open")["fingerprint"] == fingerprint


def test_only_the_fingerprint_column_counts(repo):
    bars = Bars(repo)
    register(bars)
    merge(repo)
    write_ledger(repo, bars.fingerprint("idea-one"), column="title")
    merge(repo)
    with pytest.raises(NotInLedger):
        bars.require_ready("idea-one")


def test_a_ledger_row_merged_elsewhere_is_seen(repo, private):
    bars = Bars(private, "closed/bars", ledger_repo=repo)
    register(bars)
    merge(private)
    other = clone(repo)
    write_ledger(other, bars.fingerprint("idea-one"))
    merge(other)
    assert bars.require_ready("idea-one")["name"] == "idea-one"


# ---- grading ----

def test_grade_reads_the_bar_from_main(repo):
    # A clean filter makes git see the lowered bar as unchanged, so only reading main gives 0.25.
    bars = Bars(repo)
    path = make_ready(bars)
    git(repo, "config", "filter.mask.clean", "sed s/0.02/0.25/")
    (repo / ".git" / "info" / "attributes").write_text("bars/*.json filter=mask\n", encoding="utf-8")
    lower_the_bar(path)
    assert bars.state("idea-one")[0] == "frozen"
    graded = bars.grade("idea-one", {"edge": 0.1, "late_fills": 0.0}, "open")
    assert graded["criteria"][0]["threshold"] == 0.25 and graded["passed"] is False


def test_require_ready_returns_the_bar_on_main(repo):
    bars = Bars(repo)
    path = make_ready(bars)
    assert bars.require_ready("idea-one") == json.loads(path.read_text(encoding="utf-8"))


def test_a_copy_under_another_name_is_refused(repo):
    # the copy has the same bytes, so the original's ledger row would cover it
    bars = Bars(repo)
    path = make_ready(bars)
    path.with_name("idea-two.json").write_bytes(path.read_bytes())
    merge(repo)
    with pytest.raises(NotFrozen, match="a bar named 'idea-one'"):
        bars.require_ready("idea-two")


def test_grade_result(repo):
    bars = Bars(repo)
    make_ready(bars)
    assert bars.grade("idea-one", {"edge": 0.25, "late_fills": 0.06, "turnover": 9}, "open") == {
        "name": "idea-one", "window": "open", "fingerprint": bars.fingerprint("idea-one"), "passed": False,
        "criteria": [
            {"metric": "edge", "operator": ">=", "threshold": 0.25, "value": 0.25, "passed": True},
            {"metric": "late_fills", "operator": "<=", "threshold": 0.05, "value": 0.06, "passed": False}],
        "extra_results": ["turnover"]}


def test_unmatched_results_of_any_type_are_listed(repo):
    bars = Bars(repo)
    make_ready(bars)
    graded = bars.grade("idea-one", {**GOOD, 3: 1.0, "turnover": 9, None: 2.0}, "open")
    assert graded["passed"] is True and graded["extra_results"] == ["3", "None", "turnover"]


def test_each_window_has_its_own_criteria(repo):
    bars = Bars(repo)
    make_ready(bars)
    assert bars.grade("idea-one", {"edge": 0.1}, "held_back")["passed"] is True
    assert bars.grade("idea-one", {"edge": 0.1, "late_fills": 0.0}, "open")["passed"] is False
    with pytest.raises(ValueError, match="window"):
        bars.grade("idea-one", GOOD, "all")


def test_history_only_has_no_held_back_window(repo):
    bars = Bars(repo)
    make_ready(bars, basis="history_only", held_back_criteria=None)
    assert bars.grade("idea-one", GOOD, "open")["passed"] is True
    with pytest.raises(ValueError, match="history_only"):
        bars.grade("idea-one", GOOD, "held_back")


def test_missing_metric_fails(repo):
    bars = Bars(repo)
    make_ready(bars)
    graded = bars.grade("idea-one", {"edge": 0.5}, "open")
    assert graded["passed"] is False
    assert [c["passed"] for c in graded["criteria"]] == [True, False]
    assert graded["criteria"][1]["value"] is None


def test_only_finite_numbers_can_pass(repo):
    unusable = [float("nan"), float("inf"), float("-inf"), None, "0.5", True, [1.0], np.nan, 10 ** 400]
    usable = [0, 0.5, np.float32(0.5), np.int64(1)]
    results = {f"m{i}": value for i, value in enumerate(unusable + usable)}
    bars = Bars(repo)
    make_ready(bars, criteria=[(metric, ">=", -1.0) for metric in results])
    graded = bars.grade("idea-one", results, "open")
    assert graded["passed"] is False
    assert [c["passed"] for c in graded["criteria"]] == [False] * len(unusable) + [True] * len(usable)
    assert all(c["value"] is None for c in graded["criteria"][:len(unusable)])
    json.dumps(graded, allow_nan=False)             # the grade can always be saved


def test_operators(repo):
    passes = {">": [False, False, True], ">=": [False, True, True], "<": [True, False, False],
              "<=": [True, True, False], "==": [False, True, False]}
    bars = Bars(repo)
    make_ready(bars, criteria=[("edge", operator, 1.0) for operator in passes])
    for i, value in enumerate((0.0, 1.0, 2.0)):
        graded = bars.grade("idea-one", {"edge": value}, "open")
        assert [c["passed"] for c in graded["criteria"]] == [expected[i] for expected in passes.values()]


def merge_by_hand(bars, texts):
    """Merge bars whose files were changed by hand, each with its ledger row. {name: file text}"""
    for name, text in texts.items():
        register(bars, name).write_text(text, encoding="utf-8")
    merge(bars.root)
    write_ledger(bars.ledger_repo, *map(bars.fingerprint, texts))
    merge(bars.ledger_repo)


def test_a_merged_file_that_is_not_a_proper_bar_is_refused(repo):
    bars = Bars(repo)
    good = json.loads(register(bars, "sample").read_text(encoding="utf-8"))
    no_basis = {k: v for k, v in good.items() if k != "basis"}
    cases = {
        "sound": (good, None), "salted": ({**good, "salt": "ab" * 16}, None),    # a published closed bar
        "no-basis": (no_basis, "no basis"), "odd-basis": ({**good, "basis": "hunch"}, "hunch"),
        "no-trials": ({**good, "trials": 0}, "trials"), "no-criteria": ({**good, "criteria": []}, "criteria is empty"),
        "odd-criteria": ({**good, "criteria": {"edge": 1}}, "criteria must be a list"),
        "no-held-back": ({**good, "held_back_criteria": None}, "held_back_criteria"),
        "no-owner": ({**good, "owner": " "}, "owner"), "no-date": ({**good, "registered": 5}, "registered"),
        "a-list": ([good], "JSON object"), "not-json": ("{oops", "valid JSON"),
    }
    merge_by_hand(bars, {name: json.dumps({**bar, "name": name} if isinstance(bar, dict) else bar)
                         if name != "not-json" else bar for name, (bar, _) in cases.items()})
    for name, (_, problem) in cases.items():
        assert bars.state(name)[0] == "frozen"
        if problem is None:
            assert bars.grade(name, GOOD, "open")["passed"] is True
            continue
        with pytest.raises(NotFrozen, match=problem) as refusal:
            bars.grade(name, GOOD, "open")
        assert "\n" not in str(refusal.value) and "new name" in str(refusal.value)


def test_a_merged_closed_bar_needs_its_salt(repo, private):
    bars = Bars(private, "closed/bars", ledger_repo=repo)
    good = json.loads(register(bars, "sample").read_text(encoding="utf-8"))
    no_salt = {k: v for k, v in good.items() if k != "salt"}
    merge_by_hand(bars, {"none": json.dumps({**no_salt, "name": "none"}),
                         "short": json.dumps({**good, "name": "short", "salt": "ab"})})
    for name in ("none", "short"):
        with pytest.raises(NotFrozen, match="salt"):
            bars.require_ready(name)


# ---- registering ----

def test_register_writes_the_whole_bar(repo):
    path = register(Bars(repo), notes="café")
    assert path == repo / "bars" / "idea-one.json"
    raw = path.read_bytes()
    bar = json.loads(raw)
    registered = bar.pop("registered")
    assert len(registered) == 10 and registered[4] == registered[7] == "-"
    assert bar == {
        "name": "idea-one", "hypothesis": "the edge is real",
        "criteria": [["edge", ">=", 0.25], ["late_fills", "<=", 0.05]],
        "held_back_criteria": [["edge", ">", 0.0]], "trials": 4, "prior_trials": 2, "horizon": "short",
        "owner": "first", "basis": "held_back", "rebuild_tolerance": 0.01, "notes": "café"}
    text = json.dumps({**bar, "registered": registered}, indent=2, sort_keys=True, ensure_ascii=False)
    assert raw == (text + "\n").encode("utf-8")


@pytest.mark.parametrize("changes", [
    dict(trials=0), dict(trials=1.5), dict(trials=True), dict(prior_trials=-1),
    dict(horizon="medium"), dict(basis="hunch"), dict(owner=""), dict(hypothesis=" "),
    dict(criteria=[]), dict(criteria=[("edge", "=>", 1)]), dict(criteria=[("", ">", 1)]),
    dict(criteria=[("edge", ">", float("nan"))]), dict(criteria=[("edge", ">", "1")]),
    dict(held_back_criteria=None), dict(held_back_criteria=[]),
    dict(held_back_criteria=[("edge", "!=", 1)]), dict(basis="history_only"),
    dict(rebuild_tolerance=-0.01), dict(rebuild_tolerance=float("nan")), dict(rebuild_tolerance=1.0)])
def test_register_refuses(empty_repo, changes):
    with pytest.raises(ValueError):
        register(Bars(empty_repo), **changes)
    assert not (empty_repo / "bars").exists()


@pytest.mark.parametrize("name", ["", "Idea", "idea_one", "idea one", "../idea", "a/b", "idea.json", "idea\n"])
def test_bad_names_are_refused_everywhere(empty_repo, name):
    bars = Bars(empty_repo)
    for call in (lambda: register(bars, name), lambda: bars.state(name), lambda: bars.fingerprint(name),
                 lambda: bars.require_ready(name), lambda: bars.grade(name, GOOD, "open")):
        with pytest.raises(ValueError, match="lower-case"):
            call()


def test_register_refuses_an_existing_name(repo):
    bars = Bars(repo)
    path = register(bars)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        register(bars, trials=9)
    assert path.read_bytes() == before
    merge(repo)
    path.unlink()                                   # deleting the file does not free the name
    with pytest.raises(FileExistsError):
        register(bars)


def test_a_closed_name_that_is_public_already_is_refused(repo, private):
    register(Bars(repo))
    merge(repo)
    with pytest.raises(FileExistsError, match="public.*new name"):
        register(Bars(private, "closed/bars", ledger_repo=repo))
    assert not (private / "closed").exists()


# ---- open and closed ----

def test_closed_comes_from_the_folder(repo, private, make_repo, tmp_path):
    bars = Bars(private, "closed/bars", ledger_repo=repo)
    assert bars.closed is True and Bars(repo).closed is False
    assert "salt" not in json.loads(register(Bars(repo)).read_text(encoding="utf-8"))

    # the same bar in two repos: only the salt differs, and it changes the fingerprint
    twin = Bars(make_repo(tmp_path / "twin"), "closed/bars", ledger_repo=repo)
    first, second = (json.loads(register(b).read_text(encoding="utf-8")) for b in (bars, twin))
    salts = {first.pop("salt"), second.pop("salt")}
    assert first == second
    assert len(salts) == 2 and all(len(salt) == 32 for salt in salts)
    commit(bars.root)
    commit(twin.root)
    assert bars.fingerprint("idea-one", "HEAD") != twin.fingerprint("idea-one", "HEAD")


@pytest.mark.parametrize("folder", ["closed/bars", "closed"])
def test_a_closed_folder_needs_a_ledger_repo(tmp_path, folder):
    with pytest.raises(ValueError, match="ledger_repo"):
        Bars(tmp_path, folder)


def test_a_closed_bar_cannot_use_a_ledger_in_its_own_repo(private):
    for same in (private, clone(private)):
        with pytest.raises(ValueError, match="public"):
            Bars(private, "closed/bars", ledger_repo=same)


@pytest.mark.parametrize("ours, theirs, same", [
    ("https://example.invalid/team/private.git", "git@example.invalid:team/private.git", True),
    ("https://example.invalid/team/private", "ssh://git@example.invalid:22/Team/private.git/", True),
    ("https://example.invalid/123/private", "git@example.invalid:123/private.git", True),
    ("https://name@example.invalid/team/private", "https://example.invalid/team/private/", True),
    ("https://example.invalid/team/private", "https://example.invalid/team/public", False)])
def test_two_spellings_of_one_remote_are_the_same_repo(tmp_path, ours, theirs, same):
    folders = []
    for name, url in (("ours", ours), ("theirs", theirs)):
        git(tmp_path, "init", "--quiet", name)
        git(tmp_path / name, "remote", "add", "origin", url)
        folders.append(tmp_path / name)
    if same:
        with pytest.raises(ValueError, match="public"):
            Bars(folders[0], "closed/bars", ledger_repo=folders[1])
    else:
        assert Bars(folders[0], "closed/bars", ledger_repo=folders[1]).closed


def test_a_folder_inside_a_repo_is_not_a_root(repo, private, tmp_path):
    # private/closed with folder "bars" is the closed folder under an open name
    (private / "closed").mkdir()
    with pytest.raises(ValueError, match="root must be the top folder"):
        Bars(private / "closed", "bars")
    (repo / "inside").mkdir()
    with pytest.raises(ValueError, match="ledger_repo must be the top folder"):
        Bars(private, "closed/bars", ledger_repo=repo / "inside")
    with pytest.raises(ValueError, match="root must be the top folder"):
        Bars(tmp_path)                              # not a repo at all


@pytest.mark.parametrize("folder", ["", "/bars", "../bars", "./closed/bars", "Closed/bars", "closed\\bars", "bars/"])
def test_a_folder_that_could_hide_closed_is_refused(tmp_path, folder):
    with pytest.raises(ValueError, match="folder"):
        Bars(tmp_path, folder)


# ---- fingerprints and git ----

def test_fingerprint_is_the_sha256_of_the_bytes(repo):
    bars = Bars(repo)
    path = register(bars)
    commit(repo)
    assert bars.fingerprint("idea-one", "HEAD") == hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(FileNotFoundError, match="origin/main"):
        bars.fingerprint("idea-one")


def test_fingerprint_ignores_local_line_endings(repo):
    bars = Bars(repo)
    path = make_ready(bars)
    before = bars.fingerprint("idea-one")
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert bars.fingerprint("idea-one") == before
    assert bars.state("idea-one")[0] == "frozen"
    assert bars.grade("idea-one", GOOD, "open")["fingerprint"] == before


def test_run_git_raises_with_gits_own_message(repo):
    with pytest.raises(GitError, match="no-such-branch"):
        run_git(repo, "switch", "no-such-branch")


def test_run_git_turns_off_prompts(tmp_path):
    assert run_git(tmp_path, "-c", "alias.prompt=!echo $GIT_TERMINAL_PROMPT", "prompt").strip() == b"0"


def test_run_git_ignores_an_outer_repo_setting(repo, private, monkeypatch):
    # git sets GIT_DIR while a hook runs, which would point every command at one repo
    monkeypatch.setenv("GIT_DIR", str(private / ".git"))
    assert run_git(repo, "rev-parse", "--show-toplevel").decode().strip().endswith("public/work")


def test_a_variable_cannot_swap_in_another_repo(repo, make_repo, tmp_path, monkeypatch):
    # in the other repo the same bar is merged and in the ledger; here it is only a draft
    other = make_repo(tmp_path / "other")
    path = make_ready(Bars(other))
    (repo / "bars").mkdir()
    (repo / "bars" / "idea-one.json").write_bytes(path.read_bytes())
    monkeypatch.setenv("GIT_COMMON_DIR", str(other / ".git"))
    bars = Bars(repo)
    with pytest.raises(NotFrozen, match="draft"):
        bars.grade("idea-one", GOOD, "open")
    assert bars.state("idea-one")[0] == "draft"


def test_every_variable_git_calls_local_is_dropped(empty_repo, monkeypatch):
    for name in git(empty_repo, "rev-parse", "--local-env-vars").split():
        monkeypatch.setenv(name, "from-outside")
    printed = run_git(empty_repo, "-c", "alias.show-env=!env", "show-env").decode("utf-8", "replace")
    assert "GIT_TERMINAL_PROMPT=0" in printed and "from-outside" not in printed
