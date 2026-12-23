"""Fixtures for every test file. Each test gets its own copies, so none can see what another did."""

import pytest
from helpers import build_repo, copy_repo, git

from rightbasis.bars import _repo_variables


@pytest.fixture(scope="session", autouse=True)
def plain_git(tmp_path_factory):
    """Keep this machine's git settings, such as signing or autocrlf, out of the tests, and the variables
    that git sets while a hook runs, which would make the helpers work on the real repo."""
    settings = tmp_path_factory.mktemp("settings") / "gitconfig"
    settings.write_text("[user]\n\tname = Test\n\temail = test@example.invalid\n", encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        for name in _repo_variables():             # GIT_DIR, GIT_WORK_TREE, GIT_INDEX_FILE and the like
            patch.delenv(name, raising=False)
        patch.setenv("GIT_CONFIG_GLOBAL", str(settings))
        patch.setenv("GIT_CONFIG_NOSYSTEM", "1")
        yield


@pytest.fixture(scope="session")
def make_repo(plain_git, tmp_path_factory):
    """make_repo(folder) puts a new work repo and its origin in folder. They are built once and copied."""
    built = build_repo(tmp_path_factory.mktemp("built") / "repo").parent
    return lambda folder: copy_repo(built, folder)


@pytest.fixture
def repo(make_repo, tmp_path):
    return make_repo(tmp_path / "public")


@pytest.fixture
def private(make_repo, tmp_path):
    return make_repo(tmp_path / "private")


@pytest.fixture
def empty_repo(tmp_path):
    """For checks that need no commit and no remote."""
    git(tmp_path, "init", "--quiet", "-b", "main", "empty")
    return tmp_path / "empty"
