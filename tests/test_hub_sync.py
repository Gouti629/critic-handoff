from __future__ import annotations

from types import SimpleNamespace

import pytest

from conftest import load_script

hub_sync = load_script("hub_sync")


class FakeApi:
    def __init__(self, private=True):
        self.private = private
        self.calls = []

    def create_repo(self, repo_id, **kwargs):
        self.calls.append(("create_repo", repo_id, kwargs))

    def repo_info(self, repo_id, **kwargs):
        return SimpleNamespace(private=self.private)

    def upload_folder(self, **kwargs):
        self.calls.append(("upload_folder", kwargs))

    def whoami(self):
        return {"name": "someone"}


def test_push_creates_a_private_dataset_repo_and_uploads(tmp_path):
    run_dir = tmp_path / "phase0"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text("{}", encoding="utf-8")
    api = FakeApi()
    assert hub_sync.push("me/runs", run_dir, message="phase0 teacher done", api=api) == "phase0"
    assert api.calls[0] == ("create_repo", "me/runs", {"repo_type": "dataset", "private": True, "exist_ok": True})
    upload = api.calls[1][1]
    assert upload["repo_id"] == "me/runs" and upload["repo_type"] == "dataset"
    assert upload["folder_path"] == str(run_dir) and upload["path_in_repo"] == "phase0"
    assert upload["commit_message"] == "phase0 teacher done"
    assert "*.tmp" in upload["ignore_patterns"]


def test_push_refuses_public_repos_and_missing_dirs(tmp_path):
    with pytest.raises(hub_sync.HubError, match="PUBLIC"):
        hub_sync.push("me/runs", tmp_path, api=FakeApi(private=False))
    with pytest.raises(hub_sync.HubError, match="not a directory"):
        hub_sync.push("me/runs", tmp_path / "missing", api=FakeApi())


def test_check(tmp_path):
    assert hub_sync.check("me/runs", api=FakeApi()) == "someone"
    with pytest.raises(hub_sync.HubError):
        hub_sync.check("me/runs", api=FakeApi(private=False))
