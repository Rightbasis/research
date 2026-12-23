"""Pass bars: what counts as success, written down before the test and fixed by two people.

One person writes a bar and the other approves the pull request that puts it on origin/main.
Only then can a result be graded against it, so nobody can test an idea and then quietly
change what counted as success. A bar is in one of four states:

  absent    no such file in this copy
  draft     written, but this content is not committed
  proposed  committed, but not what is on origin/main
  frozen    on origin/main, and the file here has the same content as far as git is concerned

Grading also needs the public ledger to list the bar's fingerprint, so a test cannot be run,
fail and go unmentioned. A bar in a folder under closed/ is kept private and shows the ledger
only its fingerprint. It carries a random salt, because otherwise anyone could guess the
wording of a bar and check the guess against the fingerprint.

There is no option to grade a bar that is not frozen.

    bars = Bars(Path("."))
    bars.register("idea-one", hypothesis="...", criteria=[("edge", ">=", 0.25)],
                  held_back_criteria=[("edge", ">", 0.0)],
                  trials=4, prior_trials=2, horizon="short", owner="...")
    # commit it on a branch, open a pull request, have it approved, then run the test
    bars.grade("idea-one", {"edge": 0.5}, window="open")

Standard library and the git program only.
"""

import csv
import functools
import hashlib
import io
import json
import math
import numbers
import os
import re
import secrets
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path

OPERATORS = {
    ">": lambda value, threshold: value > threshold,
    ">=": lambda value, threshold: value >= threshold,
    "<": lambda value, threshold: value < threshold,
    "<=": lambda value, threshold: value <= threshold,
    "==": lambda value, threshold: value == threshold,
}
HORIZONS = ("short", "long")                       # short: holds under a month
BASES = ("held_back", "history_only")
CRITERIA_BY_WINDOW = {"open": "criteria", "held_back": "held_back_criteria"}
LEDGER_FILE = "ledger.csv"
REMOTE = "origin"
LEDGER_MAIN = f"{REMOTE}/main"
MAIN_REF = f"refs/remotes/{LEDGER_MAIN}"           # in full, as the short name could also be a local tag or branch
# A study's records, and the tags that mark its held-back runs.
OPEN_GRADE = "open_grade.json"
REBUILD = "rebuild.json"
REQUEST = "held_back_request.json"
HELD_BACK_GRADE = "held_back_grade.json"
TAG_FOLDER = "held-back/"
FIELDS = ("name", "registered", "hypothesis", "criteria", "held_back_criteria", "trials", "prior_trials",
          "horizon", "owner", "basis", "rebuild_tolerance", "notes")
GIT_TIMEOUT_SECONDS = 120


class GitError(RuntimeError):
    """A git command failed. The message is git's own; exit_code is None if git gave no answer."""

    def __init__(self, message: str, exit_code: int | None = None):
        super().__init__(message)
        self.exit_code = exit_code


class NotFrozen(RuntimeError):
    """There is no valid, approved bar on main, or that could not be checked."""


class NotInLedger(RuntimeError):
    """The bar is frozen, but the public ledger does not list its fingerprint."""


@functools.cache
def _repo_variables() -> frozenset[str]:
    """The environment variables that point git at some other repo, objects or settings."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    done = subprocess.run(["git", "rev-parse", "--local-env-vars"], capture_output=True, text=True, env=env, check=True)
    return frozenset(done.stdout.split())


def run_git(repo: Path, *args: str) -> bytes:
    """Run one git command in repo and return what it printed. Raises GitError if it fails.

    The answer comes from repo itself: variables that would swap in another repo are dropped,
    and so are local `git replace` entries, which can make main appear to hold another file."""
    env = {k: v for k, v in os.environ.items() if k not in _repo_variables()}
    env["GIT_TERMINAL_PROMPT"] = "0"               # a password prompt would hang an unattended run
    try:
        done = subprocess.run(["git", "--no-replace-objects", "-C", str(repo), *args], capture_output=True, env=env,
                              stdin=subprocess.DEVNULL, timeout=GIT_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        raise GitError(f"git {args[0]} gave no answer in {GIT_TIMEOUT_SECONDS} seconds") from None
    if done.returncode != 0:
        message = (done.stderr or done.stdout).decode("utf-8", "replace").strip()
        raise GitError(message or f"git {args[0]} failed with exit code {done.returncode}", done.returncode)
    return done.stdout


def run_tags(name: str) -> tuple[str, str]:
    """The tags for a study's held-back run and for a second run after a crash.

    A bar name has no dot, so no study's first tag looks like another's second."""
    return f"{TAG_FOLDER}{name}", f"{TAG_FOLDER}{name}.2"


def _fetch(repo: Path) -> None:
    # The branch is spelled out because a clone can be set up to follow other branches only,
    # and a plain fetch would then succeed and leave main out of date.
    run_git(repo, "fetch", "--quiet", "--no-tags", REMOTE, f"+refs/heads/main:{MAIN_REF}")


def _ref_exists(repo: Path, ref: str) -> bool:
    try:
        run_git(repo, "rev-parse", "--verify", "--quiet", ref)
    except GitError as err:
        if err.exit_code == 1:                     # git's answer for "no such ref"; real faults give 128
            return False
        raise
    return True


def _blob_id(repo: Path, ref: str, path: str) -> str | None:
    """Git's id for the file at ref, or None if the file or the ref is not there."""
    try:
        listed = run_git(repo, "ls-tree", ref, "--", path).split()
    except GitError:
        if _ref_exists(repo, ref):
            raise
        return None
    return listed[2].decode() if listed else None


def _read_blob(repo: Path, blob: str) -> bytes:
    return run_git(repo, "cat-file", "blob", blob)


def _read_at(repo: Path, ref: str, path: str) -> bytes | None:
    """The file's exact bytes at ref, or None if the file or the ref is not there."""
    blob = _blob_id(repo, ref, path)
    return None if blob is None else _read_blob(repo, blob)


def _checked_top(label: str, path: Path) -> Path:
    """path in full, once it is known to be the top folder of a git repo."""
    try:
        top = run_git(path, "rev-parse", "--show-toplevel").decode("utf-8").rstrip("\r\n")
    except GitError as err:
        raise ValueError(f"{label} must be the top folder of a git repo (git said: {_one_line(err)})") from err
    if not os.path.samefile(top, path):
        raise ValueError(f"{label} must be the top folder of its git repo, not a folder inside it")
    return Path(path).resolve()


def _remote_address(repo: Path) -> str | None:
    """Where the remote points, written so that the https and ssh forms of one address match."""
    try:
        url = run_git(repo, "remote", "get-url", REMOTE).decode("utf-8").strip()
    except GitError:                               # no such remote, so a later fetch will be refused
        return None
    address, had_scheme = re.subn(r"^[a-z+]+://", "", url, flags=re.IGNORECASE)
    address = re.sub(r"^[^@/]*@", "", address)     # the user name
    if had_scheme:                                 # without one, host:123/x means a folder called 123
        address = re.sub(r"^([^:/]+):\d+/", r"\1/", address)
    address = re.sub(r"[:/\\]+", "/", address).strip("/")
    return address.removesuffix(".git").casefold()


def _one_line(err: Exception) -> str:
    return " ".join(str(err).split())


def _finite(value) -> float | None:
    """value as a float, or None if it is not a usable number. True and "0.5" are not numbers."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _checked_criteria(label: str, criteria) -> list[list]:
    if not criteria:
        raise ValueError(f"{label} is empty, and a bar with nothing to pass is not a bar")
    if not (isinstance(criteria, (list, tuple))
            and all(isinstance(c, (list, tuple)) and len(c) == 3 for c in criteria)):
        raise ValueError(f"{label} must be a list of (metric, operator, threshold)")
    checked = []
    for metric, operator, threshold in criteria:
        if not isinstance(metric, str) or not metric:
            raise ValueError(f"{label}: a metric needs a name, got {metric!r}")
        if not isinstance(operator, str) or operator not in OPERATORS:
            raise ValueError(f"{label}: unknown operator {operator!r}; use one of {', '.join(OPERATORS)}")
        if _finite(threshold) is None:
            raise ValueError(f"{label}: the threshold for {metric} must be a finite number, got {threshold!r}")
        checked.append([metric, operator, _finite(threshold)])
    return checked


def _check_count(label: str, value, least: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < least:
        raise ValueError(f"{label} must be a whole number of at least {least}, got {value!r}")


def _check_bar(bar, name: str, closed: bool) -> None:
    """Raise ValueError unless bar is a complete bar called name.

    Used when a bar is registered and again when it is read from main, because a file can be
    edited by hand before it is merged."""
    if not isinstance(bar, dict):
        raise ValueError("a bar must be a JSON object with named fields")
    missing = [field for field in FIELDS if field not in bar]
    if missing:
        raise ValueError(f"it has no {', '.join(missing)}")
    # A copy under a second name has the same fingerprint, so one ledger row would cover both.
    if bar["name"] != name:
        raise ValueError(f"it is a bar named {bar['name']!r}, not {name!r}")
    try:
        date.fromisoformat(bar["registered"])
    except (TypeError, ValueError):
        raise ValueError(f"registered must be a date such as 2026-01-31, got {bar['registered']!r}") from None
    for field in ("hypothesis", "owner"):
        if not isinstance(bar[field], str) or not bar[field].strip():
            raise ValueError(f"{field} must be filled in, got {bar[field]!r}")
    if not isinstance(bar["notes"], str):
        raise ValueError(f"notes must be text, got {bar['notes']!r}")
    _check_count("trials", bar["trials"], 1)
    _check_count("prior_trials", bar["prior_trials"], 0)
    if bar["horizon"] not in HORIZONS:
        raise ValueError(f"horizon must be short or long, got {bar['horizon']!r}")
    if bar["basis"] not in BASES:
        raise ValueError(f"basis must be held_back or history_only, got {bar['basis']!r}")
    _checked_criteria("criteria", bar["criteria"])
    if bar["basis"] == "held_back":
        _checked_criteria("held_back_criteria", bar["held_back_criteria"])
    elif bar["held_back_criteria"] is not None:
        raise ValueError("held_back_criteria does not fit basis history_only, which has no held-back years")
    tolerance = _finite(bar["rebuild_tolerance"])
    if tolerance is None or not 0 <= tolerance < 1:
        raise ValueError(f"rebuild_tolerance must be at least 0 and below 1, got {bar['rebuild_tolerance']!r}")
    # An open bar may have a salt too: a closed bar that is later published keeps its own.
    if closed and not re.fullmatch(r"[0-9a-f]{32}", str(bar.get("salt"))):
        raise ValueError("it is in a closed folder without a proper salt, so its wording could be guessed "
                         "from its fingerprint")


class Bars:
    """The bars in one folder of one repo.

    root         the top folder of the repo that holds the bars, not a folder inside it
    folder       where the bars are; under closed/ they are private and salted
    ledger_repo  the repo with the public ledger; None means this one, which closed bars refuse
    """

    def __init__(self, root: Path, folder: str = "bars", ledger_repo: Path | None = None):
        # Strict, because "./closed/bars" or "Closed/bars" could be the closed folder on disk
        # without being recognised as closed, and the bar would then get no salt.
        if not re.fullmatch(r"[a-z0-9-]+(/[a-z0-9-]+)*", folder):
            raise ValueError("folder must be lower-case names joined by /, such as bars or closed/bars, "
                             f"got {folder!r}")
        self.folder = folder
        self.closed = folder.split("/")[0] == "closed"
        if self.closed and ledger_repo is None:
            raise ValueError("a closed folder needs ledger_repo, the repo that holds the public ledger")
        # From a folder further down, closed/bars could be given as plain bars and pass as open.
        self.root = _checked_top("root", root)
        self.ledger_repo = self.root if ledger_repo is None else _checked_top("ledger_repo", ledger_repo)
        # A second clone of the private research repo is as private as the first, so compare remotes too.
        ours = _remote_address(self.root) if self.closed else None
        if self.closed and (self.ledger_repo == self.root
                            or ours is not None and ours == _remote_address(self.ledger_repo)):
            raise ValueError("closed bars need ledger_repo to be a different, public repo, because nobody else "
                             "can see a ledger kept beside the bars")

    def register(self, name: str, hypothesis: str, criteria: list[tuple[str, str, float]],
                 trials: int, prior_trials: int, horizon: str, owner: str,
                 basis: str = "held_back",
                 held_back_criteria: list[tuple[str, str, float]] | None = None,
                 rebuild_tolerance: float = 0.01, notes: str = "") -> Path:
        """Write a new bar as a draft and return its path. Never replaces an existing one.

        criteria            (metric, operator, threshold) for the open years; every one must pass
        held_back_criteria  the same for the held-back years, which are far shorter and so need
                            their own; required for held_back, refused for history_only
        trials              every variant this project tries, abandoned ones included
        prior_trials        variants tried earlier on the same family of ideas; any correction
                            for many tries uses the sum of the two
        horizon             short (holds under a month) or long
        rebuild_tolerance   how far, as a share, the other person's rebuild may differ; fixed
                            here, before anyone has seen a result
        """
        path = self.root / self._file(name)
        bar = {
            "name": name, "registered": datetime.now(timezone.utc).date().isoformat(),
            "hypothesis": hypothesis, "criteria": _checked_criteria("criteria", criteria),
            "held_back_criteria": (None if held_back_criteria is None
                                   else _checked_criteria("held_back_criteria", held_back_criteria)),
            "trials": trials, "prior_trials": prior_trials, "horizon": horizon, "owner": owner,
            "basis": basis, "rebuild_tolerance": rebuild_tolerance, "notes": notes,
        }
        if self.closed:
            bar["salt"] = secrets.token_hex(16)
        _check_bar(bar, name, self.closed)
        content = (json.dumps(bar, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")

        taken = f"a bar named {name!r} already exists; pick a new name, so that both stay on the record"
        if _blob_id(self.root, MAIN_REF, self._file(name)) is not None:
            raise FileExistsError(taken)
        # When a closed study is published its bar goes to bars/, under the name its fingerprint covers.
        if self.closed and _blob_id(self.ledger_repo, MAIN_REF, f"bars/{name}.json") is not None:
            raise FileExistsError(f"the public repo already has a bar named {name!r}, so this one could never be "
                                  "published; pick a new name")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(path, "xb") as f:            # bytes, so Windows cannot change the line ends
                f.write(content)
        except FileExistsError:
            raise FileExistsError(taken) from None
        return path

    def state(self, name: str) -> tuple[str, str]:
        """(state, detail), where state is absent, draft, proposed or frozen.

        Works offline from the last fetch, and the detail then says so."""
        self._file(name)                           # refuse a bad name before going to the network
        try:
            _fetch(self.root)
        except GitError:
            state, detail = self._state_as_fetched(name)
            return state, f"{detail} (as of the last fetch: the remote could not be reached)"
        return self._state_as_fetched(name)

    def fingerprint(self, name: str, ref: str = LEDGER_MAIN) -> str:
        """SHA-256 of the bar's bytes at ref, as last fetched. The working copy is never read."""
        full_ref = MAIN_REF if ref == LEDGER_MAIN else ref
        content = _read_at(self.root, full_ref, self._file(name))
        if content is None:
            raise FileNotFoundError(f"there is no bar named {name!r} on {ref}")
        return hashlib.sha256(content).hexdigest()

    def require_ready(self, name: str) -> dict:
        """The bar exactly as it is on main, once it is frozen and in the public ledger.

        Raises NotFrozen or NotInLedger otherwise. Needs the remote: an old copy of main cannot
        show that the bar has changed since."""
        return self._ready(name)[0]

    def grade(self, name: str, results: dict[str, float], window: str) -> dict:
        """Score results against the bar on main. Every criterion must pass.

        window is open or held_back. A criterion whose result is missing or is not a finite
        number fails, and its value is None. Results that match no criterion are named in
        extra_results, since one of them may be a misspelt metric."""
        if window not in CRITERIA_BY_WINDOW:
            raise ValueError(f"window must be open or held_back, got {window!r}")
        bar, fingerprint = self._ready(name)
        if window == "held_back" and bar["basis"] == "history_only":
            raise ValueError(f"bar {name!r} has basis history_only, so it has no held-back window to grade")
        graded = []
        for metric, operator, threshold in bar[CRITERIA_BY_WINDOW[window]]:
            value = _finite(results.get(metric))
            graded.append({"metric": metric, "operator": operator, "threshold": threshold, "value": value,
                           "passed": value is not None and OPERATORS[operator](value, threshold)})
        return {"name": name, "window": window, "fingerprint": fingerprint,
                "passed": all(c["passed"] for c in graded), "criteria": graded,
                "extra_results": sorted(str(key) for key in set(results) - {c["metric"] for c in graded})}

    def _file(self, name: str) -> str:
        if not re.fullmatch(r"[a-z0-9-]+", name):
            raise ValueError(f"a bar name may use only lower-case letters, digits and hyphens, got {name!r}")
        return f"{self.folder}/{name}.json"

    def _ready(self, name: str) -> tuple[dict, str]:
        """(bar, fingerprint), both from one read of main, or NotFrozen or NotInLedger."""
        file = self._file(name)
        self._fetch_or_refuse(name, self.root)
        if self.ledger_repo != self.root:
            self._fetch_or_refuse(name, self.ledger_repo)
        approved = _blob_id(self.root, MAIN_REF, file)
        state, detail = self._state_against(approved, file)
        if state != "frozen":
            raise NotFrozen(f"bar {name!r} is {state}, not frozen: {detail}")
        content = _read_blob(self.root, approved)
        try:
            bar = json.loads(content)
        except ValueError:
            raise NotFrozen(f"the file for bar {name!r} on {LEDGER_MAIN} is not valid JSON, so register the bar "
                            "again under a new name") from None
        try:
            _check_bar(bar, name, self.closed)
        except ValueError as err:
            raise NotFrozen(f"the file for bar {name!r} on {LEDGER_MAIN} is not a proper bar, so register one under a "
                            f"new name: {err}") from err
        fingerprint = hashlib.sha256(content).hexdigest()
        if fingerprint not in self._ledger_fingerprints():
            raise NotInLedger(f"bar {name!r} is frozen but {LEDGER_FILE} on the ledger's {LEDGER_MAIN} does "
                              f"not list its fingerprint {fingerprint}; add its row and have it merged first")
        return bar, fingerprint

    def _state_as_fetched(self, name: str) -> tuple[str, str]:
        file = self._file(name)
        return self._state_against(_blob_id(self.root, MAIN_REF, file), file)

    def _state_against(self, approved: str | None, file: str) -> tuple[str, str]:
        """The state of the file here, given git's id for the one on main."""
        if not (self.root / file).exists():
            if approved:
                return "absent", f"it is on {LEDGER_MAIN} but not in this copy, so update this copy"
            return "absent", "there is no such bar, so register it first"
        # hash-object applies git's own line-ending rules, so only a real edit changes the id.
        here = run_git(self.root, "hash-object", "--", file).decode().strip()
        if here == approved:
            return "frozen", f"on {LEDGER_MAIN}, and unchanged here"
        state = "proposed" if here == _blob_id(self.root, "HEAD", file) else "draft"
        if approved:
            return state, (f"this copy differs from the approved bar on {LEDGER_MAIN}, so restore that one "
                           "or register a new name")
        if state == "proposed":
            return state, f"it is committed but not on {LEDGER_MAIN}, so have its pull request approved and merged"
        return state, "it is not committed, so commit it on a branch and open a pull request"

    def _fetch_or_refuse(self, name: str, repo: Path) -> None:
        try:
            _fetch(repo)
        except GitError as err:
            whose = "ledger's remote" if repo != self.root else "remote"
            raise NotFrozen(f"bar {name!r} cannot be checked because the {whose} could not be reached, so try again "
                            f"when it can (git said: {_one_line(err)})") from err

    def _ledger_fingerprints(self) -> set[str]:
        content = _read_at(self.ledger_repo, MAIN_REF, LEDGER_FILE)
        if content is None:
            return set()
        rows = csv.DictReader(io.StringIO(content.decode("utf-8"), newline=""))
        return {row.get("fingerprint") for row in rows}
