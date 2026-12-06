"""runmeta's clean-tree guard against the repo's own .gitignore, in a throwaway git repository."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from conftest import ROOT
from critic_handoff import runmeta

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def git(repo, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


@pytest.fixture
def checkout(tmp_path):
    """A new repository holding a copy of the repo's .gitignore (excluded itself, so the tree starts clean) and no
    global excludes file: only the repo's ignore rules decide what is untracked."""
    repo = tmp_path / "checkout"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "core.excludesFile", str(tmp_path / "no-global-excludes"))
    shutil.copyfile(ROOT / ".gitignore", repo / ".gitignore")
    (repo / ".git" / "info").mkdir(exist_ok=True)
    with open(repo / ".git" / "info" / "exclude", "a", encoding="utf-8") as f:
        f.write("\n/.gitignore\n")
    assert runmeta.git_status_lines(repo) == []
    return repo


def test_an_untracked_log_does_not_make_the_tree_dirty(checkout):
    # Colab runs `python scripts/train_opsd.py ... | tee van-s0.log` from the repo root: tee creates the log first
    (checkout / "van-s0.log").write_text("tee'd output\n", encoding="utf-8")
    (checkout / "logs").mkdir()
    (checkout / "logs" / "critic_smoke.log").write_text("tee'd output\n", encoding="utf-8")
    assert runmeta.git_status_lines(checkout) == []
    assert runmeta.require_clean_tree(False, root=checkout) == []

    (checkout / "notes.txt").write_text("not a log\n", encoding="utf-8")  # any other untracked file still counts
    with pytest.raises(runmeta.DirtyTreeError, match="notes.txt") as err:
        runmeta.require_clean_tree(False, root=checkout)
    assert ".log" not in str(err.value)
