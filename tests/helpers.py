"""What several test files need: small repos with a bare folder as their remote, and bars in them."""

import csv
import shutil
import subprocess

COLUMNS = ("id,date,title,visibility,horizon,owner,trials,prior_trials,basis,fingerprint,status,"
           "result,report").split(",")
GOOD = {"edge": 0.5, "late_fills": 0.0}


def git(cwd, *args):
    done = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, f"git {args}: {done.stderr}"
    return done.stdout.strip()


def build_repo(folder):
    """A work repo whose origin is a bare repo, with one commit on main."""
    bare, work = folder / "origin.git", folder / "work"
    folder.mkdir()
    git(folder, "init", "--quiet", "--bare", "-b", "main", str(bare))
    git(folder, "init", "--quiet", "-b", "main", str(work))
    git(work, "remote", "add", "origin", str(bare))
    (work / ".gitattributes").write_bytes(b"* text eol=lf\n")
    merge(work)
    return work


def copy_repo(built, folder):
    """Copy a folder with a work repo and its origin, which is much quicker than building them again."""
    shutil.copytree(built, folder)
    git(folder / "work", "remote", "set-url", "origin", str(folder / "origin.git"))
    return folder / "work"


def clone(repo):
    """The other person's copy."""
    copy = repo.parent / "second"
    git(repo.parent, "clone", "--quiet", str(repo.parent / "origin.git"), str(copy))
    return copy


def commit(repo):
    git(repo, "add", "--all")
    git(repo, "commit", "--quiet", "-m", "change")


def merge(repo):
    """Commit everything and land it on main, as an approved pull request would."""
    commit(repo)
    git(repo, "push", "--quiet", "origin", "HEAD:main")


def register(bars, name="idea-one", **changes):
    given = dict(hypothesis="the edge is real", criteria=[("edge", ">=", 0.25), ("late_fills", "<=", 0.05)],
                 trials=4, prior_trials=2, horizon="short", owner="first",
                 held_back_criteria=[("edge", ">", 0.0)])
    given.update(changes)
    return bars.register(name, **given)


def write_ledger(repo, *fingerprints, column="fingerprint"):
    with open(repo / "ledger.csv", "w", encoding="utf-8", newline="") as f:
        rows = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        rows.writeheader()
        for number, value in enumerate(fingerprints, 1):
            rows.writerow({"id": number, column: value})


def make_ready(bars, name="idea-one", **changes):
    """Register a bar, merge it, then merge its ledger row."""
    path = register(bars, name, **changes)
    merge(bars.root)
    write_ledger(bars.ledger_repo, bars.fingerprint(name))
    merge(bars.ledger_repo)
    return path
