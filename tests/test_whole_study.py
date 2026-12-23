"""Made-up studies walked through every step of CONTRIBUTING.md, by two people with a clone each.

The commands and Python blocks are read out of CONTRIBUTING.md and run as they stand there, so the
guide cannot drift away from the code. Only what a real study would change is changed: names, the
fingerprint, and for the failing study its prices and its result. No network: the remotes are bare folders.
"""

import csv
import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import git
from rightbasis.bars import Bars
from rightbasis.ledger import COLUMNS, render

REPO = Path(__file__).resolve().parents[1]
CARD, BAR, OPEN, REBUILD, RUN, REPORT = (
    "### 1. Idea card", "### 3. Pass bar", "### 4. Test", "### 5. Rebuild", "### 6. One run on 2023 onward",
    "### 7. Report")
MERGE, CLOSED, PUBLISH = (
    "### How a change reaches the main branch", "### Running a closed study", "### Publishing a closed study")
FAILING = {"n % 7": "-n % 7"}                      # prices that fall on six days of seven
CRASHING = {"    change = ": "    assert prices.index[0].year < 2023, 'a mistake in the code'\n    change = "}


def read_blocks():
    """{heading: [(language, text)]} for the fenced blocks of CONTRIBUTING.md."""
    blocks, heading, language, lines = {}, "", None, []
    for line in (REPO / "CONTRIBUTING.md").read_text(encoding="utf-8").splitlines():
        if language is None and line.startswith("#"):
            heading = line
        elif line.startswith("```") and language is None:
            language, lines = line[3:], []
        elif line == "```":
            blocks.setdefault(heading, []).append((language, "\n".join(lines) + "\n"))
            language = None
        elif language is not None:
            lines.append(line)
    return blocks


BLOCKS = read_blocks()


def command(folder, args):
    if args[0] == "python":
        args = [sys.executable, *args[1:]]
    return subprocess.run(args, cwd=folder, capture_output=True, text=True, encoding="utf-8")


class Person:
    """Someone with a clone, who does what the guide says."""

    def __init__(self, name, origin, folder, changes=None, check="check"):
        git(origin.parent, "clone", "--quiet", str(origin), str(folder))
        git(folder, "config", "user.name", name)
        self.name, self.folder, self.changes, self.check_command = name, folder, changes or {}, check
        self.done = []                             # the (heading, number) of each block followed

    def follow(self, heading, number, **changes):
        """Do one block of the guide and return what it printed."""
        self.done.append((heading, number))
        language, text = BLOCKS[heading][number]
        for old, new in {**self.changes, **changes}.items():
            text = text.replace(old, new)
        if language == "python":
            file = re.match(r"# (\S+\.py)\n", text)
            if file:
                path = self.folder / file[1]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
                return ""
            commands = [["python", "-c", text]]
        else:
            commands = [shlex.split(line) for line in text.splitlines()]
        printed = ""
        for args in commands:
            done = command(self.folder, args)
            if args[:2] == ["git", "merge"]:       # the guide says that it stops with a conflict
                assert done.returncode == 1 and "CONFLICT" in done.stdout, done.stdout + done.stderr
                continue
            assert done.returncode == 0, f"{self.name}, {heading}: {args}\n{done.stdout}{done.stderr}"
            printed += done.stdout
        return printed

    def start(self, branch):
        self.follow(MERGE, 0, **{"my-change": branch})

    def send(self, approver, squash=False):
        """Push the branch; the approver merges it as GitHub would, and both update."""
        self.follow(MERGE, 1)
        branch = git(self.folder, "branch", "--show-current")
        there = approver.folder
        git(there, "fetch", "--quiet", "--tags", "origin")
        git(there, "switch", "--quiet", "--detach", "origin/main")
        if squash:
            git(there, "merge", "--quiet", "--squash", f"origin/{branch}")
            git(there, "commit", "--quiet", "-m", branch)
        else:
            git(there, "merge", "--quiet", "--no-ff", "-m", f"merge {branch}", f"origin/{branch}")
        approver.check()                           # what the workflow checks before a public merge
        git(there, "push", "--quiet", "origin", "HEAD:main")
        for person in (self, approver):
            person.follow(MERGE, 2)

    def check(self):
        done = command(self.folder, ["python", "-m", "rightbasis.ledger", self.check_command])
        clean = {"check": "The ledger is clean.\n", "check-closed": "The closed studies are in order.\n"}
        assert (done.returncode, done.stdout) == (0, clean[self.check_command]), done.stdout + done.stderr

    def row(self, number=1):
        with open(self.folder / "ledger.csv", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))[number - 1]


def make_origin(folder, name, public=True):
    """A bare repo whose main holds what a new study needs, and for the public one an empty ledger."""
    bare, seed = folder / f"{name}.git", folder / f"{name}-seed"
    git(folder, "init", "--quiet", "--bare", "-b", "main", str(bare))
    git(folder, "init", "--quiet", "-b", "main", str(seed))
    for file in (".gitattributes", ".gitignore"):
        shutil.copy(REPO / file, seed / file)
    inside = seed if public else seed / "closed"
    for template in ("ideas/TEMPLATE.md", "studies/TEMPLATE/README.md"):
        (inside / template).parent.mkdir(parents=True)
        shutil.copy(REPO / template, inside / template)
    if public:
        (seed / "bars").mkdir()
        (seed / "bars/.gitkeep").touch()
        (seed / "ledger.csv").write_bytes((",".join(COLUMNS) + "\n").encode())
        (seed / "LEDGER.md").write_bytes(render(seed).encode())
    git(seed, "add", "--all")
    git(seed, "commit", "--quiet", "-m", "start")
    git(seed, "push", "--quiet", str(bare), "main")
    return bare


def make_pair(folder, origin, name="research", **options):
    people = []
    for person in ("ana", "ben"):
        (folder / person).mkdir(exist_ok=True)
        people.append(Person(person, origin, folder / person / name, **options))
    return people


# ---- the steps, as both an open and a closed study take them ----

def write_card(person, top, name):
    shutil.copy(top / "ideas/TEMPLATE.md", top / f"ideas/{name}.md")
    person.follow(CARD, 0)


def open_years(ana, ben, top, name, squash=False):
    ana.start("open-years")
    shutil.copytree(top / "studies/TEMPLATE", top / "studies" / name)
    for number in range(3):
        ana.follow(OPEN, number)
    ana.send(ben, squash)


def rebuild(ana, ben, squash=False):
    ben.start("rebuild")
    for number in range(2):
        ben.follow(REBUILD, number)
    ben.send(ana, squash)


def ask(ana, ben, squash=False, **changes):
    ana.follow(RUN, 0, **changes)
    ana.follow(RUN, 1)
    ana.send(ben, squash)


def held_back_run(ana, ben, top, name, squash=False):
    ana.start("request")
    ask(ana, ben, squash)
    ana.start("run")
    ana.follow(RUN, 2)
    grade = json.loads((top / "studies" / name / "held_back_grade.json").read_text(encoding="utf-8"))
    assert grade["passed"] is True
    assert ben.follow(RUN, 3) == f"{{'up_days': {grade['criteria'][0]['value']}}}\n"
    ana.send(ben, squash)


def write_report(person, top, name):
    path = top / "studies" / name / "README.md"
    path.write_text(path.read_text(encoding="utf-8").replace("[title]", "More up days than down days"),
                    encoding="utf-8")
    person.follow(REPORT, 0)


# ---- the walks ----

def test_an_open_study_that_passes(tmp_path):
    origin = make_origin(tmp_path, "research")
    ana, ben = make_pair(tmp_path, origin)
    ana.start("card")
    write_card(ana, ana.folder, "idea-one")
    ana.send(ben)

    ana.start("bar")
    for number in range(4):
        ana.follow(BAR, number)
    assert Bars(ana.folder).state("idea-one")[0] == "proposed"
    ana.send(ben)
    assert Bars(ben.folder).state("idea-one")[0] == "frozen"
    assert ben.row()["status"] == "registered"

    open_years(ana, ben, ana.folder, "idea-one")
    rebuild(ana, ben)
    held_back_run(ana, ben, ana.folder, "idea-one")
    assert git(ana.folder, "ls-remote", "--tags", "origin").endswith("refs/tags/held-back/idea-one")

    ana.start("report")
    write_report(ana, ana.folder, "idea-one")
    ana.follow(REPORT, 1)
    ana.follow(REPORT, 2)
    ana.send(ben)
    assert (ben.row()["status"], ben.row()["report"]) == ("passed", "studies/idea-one/README.md")
    ben.check()

    # A reader with a fresh copy gets the numbers of the held-back grade, as README promises.
    (tmp_path / "reader").mkdir()
    reader = Person("reader", origin, tmp_path / "reader" / "research")
    grade = json.loads((reader.folder / "studies/idea-one/held_back_grade.json").read_text(encoding="utf-8"))
    assert reader.follow(RUN, 3) == f"{{'up_days': {grade['criteria'][0]['value']}}}\n"

    # Every block of these steps was needed, and each person met them in the guide's order.
    steps = (CARD, BAR, OPEN, REBUILD, RUN, REPORT)
    in_guide = [(heading, number) for heading in BLOCKS if heading in steps for number in range(len(BLOCKS[heading]))]
    by_person = [[block for block in person.done if block[0] in steps] for person in (ana, ben)]
    assert sorted(by_person[0] + by_person[1], key=in_guide.index) == in_guide
    assert all(done == sorted(done, key=in_guide.index) for done in by_person)


def test_a_study_that_fails_its_open_years(tmp_path):
    origin = make_origin(tmp_path, "research")
    ana, ben = make_pair(tmp_path, origin, changes=FAILING)
    ana.start("bar")
    for number in range(4):
        ana.follow(BAR, number)
    ana.send(ben, squash=True)
    open_years(ana, ben, ana.folder, "idea-one", squash=True)
    rebuild(ana, ben, squash=True)

    ana.start("report")
    write_report(ana, ana.folder, "idea-one")
    with pytest.raises(AssertionError, match="cannot be passed"):
        ana.follow(REPORT, 1)
    ana.follow(REPORT, 1, **{'"passed"': '"failed"', "0.86, needed above 0.5": "0.14, needed 0.52"})
    ana.follow(REPORT, 2)
    ana.send(ben, squash=True)
    assert (ben.row()["status"], ben.row()["result"]) == ("failed", "up_days 0.14, needed 0.52")
    assert git(ana.folder, "ls-remote", "--tags", "origin") == ""
    ben.check()


def test_a_held_back_run_that_crashes(tmp_path):
    origin = make_origin(tmp_path, "research")
    ana, ben = make_pair(tmp_path, origin)
    ana.start("bar")
    for number in range(4):
        ana.follow(BAR, number)
    ana.send(ben)
    ana.changes = CRASHING
    open_years(ana, ben, ana.folder, "idea-one")
    rebuild(ana, ben)
    ana.start("request")
    ask(ana, ben)
    ana.start("run")
    with pytest.raises(AssertionError, match="a mistake in the code"):
        ana.follow(RUN, 2)

    # The code must change: commit the change, ask again and name the error, then run the new code.
    ana.changes = {}
    ana.start("second-request")
    ana.follow(OPEN, 0)
    git(ana.folder, "commit", "--quiet", "--all", "-m", "fix the mistake")
    ask(ana, ben, **{"end=date(2025, 12, 31)": 'end=date(2025, 12, 31), after_error="a mistake in the code"'})
    ana.start("second-run")
    ana.follow(RUN, 2)
    ana.send(ben)
    tags = git(ana.folder, "ls-remote", "--tags", "origin").split()[1::2]
    assert tags == ["refs/tags/held-back/idea-one", "refs/tags/held-back/idea-one.2"]

    ana.start("report")
    write_report(ana, ana.folder, "idea-one")
    ana.follow(REPORT, 1)
    ana.follow(REPORT, 2)
    ana.send(ben)
    assert ben.row()["status"] == "passed"
    ben.check()


def test_two_ledger_changes_at_the_same_time(tmp_path):
    origin = make_origin(tmp_path, "research")
    ana, ben = make_pair(tmp_path, origin)
    ben.changes = {"idea-one": "idea-two", '"ana"': '"ben"'}
    for person in (ana, ben):
        person.start("bar-" + person.name)
        for number in range(4):
            person.follow(BAR, number)
    ana.send(ben)
    git(ben.folder, "switch", "--quiet", "bar-ben")
    ben.follow(MERGE, 3)
    assert ben.follow(BAR, 2) == "2\n"
    ben.follow(MERGE, 4)
    ben.send(ana)
    assert [ana.row(number)["owner"] for number in (1, 2)] == ["ana", "ben"]

    dropped = {'"passed"': '"dropped"', "up_days 0.86, needed above 0.5": "no time",
               ', report="studies/idea-one/README.md"': "", ', report="studies/idea-two/README.md"': ""}
    ana.changes, ben.changes = dropped, {**ben.changes, "(\".\"), 1,": "(\".\"), 2,", **dropped}
    for person in (ana, ben):
        person.start("result-" + person.name)
        person.follow(REPORT, 1)
        person.follow(REPORT, 2)
    ana.send(ben)
    git(ben.folder, "switch", "--quiet", "result-ben")
    ben.follow(MERGE, 3)
    ben.follow(REPORT, 1)
    ben.follow(MERGE, 4)
    ben.send(ana)
    assert [ana.row(number)["status"] for number in (1, 2)] == ["dropped", "dropped"]
    ana.check()


def test_a_closed_study_that_is_published(tmp_path):
    public, private = make_origin(tmp_path, "research"), make_origin(tmp_path, "research-private", public=False)
    ana, ben = make_pair(tmp_path, public)
    closed = {'Bars(Path("."))': 'Bars(Path("."), folder="closed/bars", ledger_repo=Path("../research"))',
              "studies/idea-one": "closed/studies/idea-one", "ideas/idea-one": "closed/ideas/idea-one",
              "git add bars": "git add closed/bars", "idea-one": "idea-two",
              "rightbasis.ledger check": "rightbasis.ledger check-closed"}
    ana_private, ben_private = make_pair(tmp_path, private, "research-private", changes=closed,
                                         check="check-closed")
    top = ana_private.folder / "closed"

    ana_private.start("card")
    write_card(ana_private, top, "idea-two")
    ana_private.send(ben_private)
    ana_private.start("bar")
    ana_private.follow(BAR, 0)
    ana_private.follow(BAR, 1)
    ana_private.send(ben_private)

    fingerprint = ana_private.follow(CLOSED, 0).strip()
    ana.start("ledger-1")
    assert ana.follow(CLOSED, 1, FINGERPRINT=fingerprint) == "1\n"
    ana.follow(CLOSED, 2)
    ana.send(ben)

    open_years(ana_private, ben_private, top, "idea-two", squash=True)
    rebuild(ana_private, ben_private, squash=True)
    held_back_run(ana_private, ben_private, top, "idea-two", squash=True)
    ana_private.start("report")
    write_report(ana_private, top, "idea-two")
    ana_private.send(ben_private)

    ana.start("ledger-1-result")
    ana.follow(CLOSED, 3)
    ana.follow(CLOSED, 2)
    ana.send(ben)
    ana_private.check()
    assert "idea-two" not in (ben.folder / "ledger.csv").read_text(encoding="utf-8")
    assert (ben.row()["title"], ben.row()["status"], ben.row()["trials"]) == ("Closed study 1", "passed", "3")

    ana.start("publish")
    shutil.copy(top / "bars/idea-two.json", ana.folder / "bars")
    shutil.copy(top / "ideas/idea-two.md", ana.folder / "ideas")
    shutil.copytree(top / "studies/idea-two", ana.folder / "studies/idea-two")
    for number in range(3):
        ana.follow(PUBLISH, number)
    ana.send(ben)
    row = ben.row()
    assert (row["visibility"], row["status"], row["fingerprint"]) == ("open", "passed", fingerprint)
    ben.check()


def test_the_pricing_example_gives_the_verdict_the_guide_names():
    (_, text), = BLOCKS["### 2. Price it"]
    done = command(REPO, shlex.split(text))
    assert done.returncode == 3 and "CANNOT TEST" in done.stdout
