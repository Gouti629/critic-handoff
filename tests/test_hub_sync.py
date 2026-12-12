from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from conftest import load_script

hub_sync = load_script("hub_sync")


class FakeApi:
    def __init__(self, private=True, error=None):
        self.private, self.error = private, error
        self.calls = []

    def create_repo(self, repo_id, **kwargs):
        self.calls.append(("create_repo", repo_id, kwargs))

    def repo_info(self, repo_id, **kwargs):
        self.calls.append(("repo_info", repo_id, kwargs))
        if self.error is not None:
            raise self.error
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
    upload = api.calls[-1][1]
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


def test_push_excludes_extra_patterns(tmp_path, monkeypatch):
    api = FakeApi()
    hub_sync.push("me/runs", tmp_path, path_in_repo="phaseA/van-s0", api=api, exclude=["resume/**"])
    upload = api.calls[-1][1]
    assert upload["path_in_repo"] == "phaseA/van-s0"
    assert upload["ignore_patterns"] == [*hub_sync.IGNORE_PATTERNS, "resume/**"]
    seen = {}
    monkeypatch.setattr(hub_sync, "push", lambda *args, **kwargs: seen.update(args=args, kwargs=kwargs) or "x")
    assert hub_sync.main(["push", "--repo", "me/runs", "--path", str(tmp_path), "--exclude", "resume/**",
                          "--exclude", "adapter_current/**"]) == 0
    assert seen["kwargs"]["exclude"] == ["resume/**", "adapter_current/**"]


def test_pull_fails_loudly_when_the_repo_cannot_be_read(tmp_path, monkeypatch):
    """Without the check, snapshot_download with no login falls back to the local folder and 'pulls' nothing."""
    import huggingface_hub

    downloads = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: downloads.append(kwargs))
    with pytest.raises(hub_sync.HubError, match="cannot read dataset repo me/runs"):
        hub_sync.pull("me/runs", "phase0", tmp_path, api=FakeApi(error=PermissionError("401 Unauthorized")))
    assert downloads == []
    assert hub_sync.pull("me/runs", "phase0", tmp_path, api=FakeApi()) == tmp_path / "phase0"
    assert downloads[0]["repo_id"] == "me/runs" and downloads[0]["allow_patterns"] == ["phase0/**"]


def test_pull_can_take_only_some_files_and_push_can_delete_remote_ones(tmp_path, monkeypatch):
    """The critic pulls a window's rollout files (not the whole run) and prunes non-selected LRs on the Hub."""
    import huggingface_hub

    downloads = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: downloads.append(kwargs))
    hub_sync.pull("me/runs", "phaseA/van-s0", tmp_path, api=FakeApi(),
                  include=["rollouts/step_0000.parquet", "adapters/step_0050/**"])
    assert downloads[-1]["allow_patterns"] == ["phaseA/van-s0/rollouts/step_0000.parquet",
                                               "phaseA/van-s0/adapters/step_0050/**"]
    hub_sync.pull("me/runs", "phase0", tmp_path, api=FakeApi())
    assert downloads[-1]["allow_patterns"] == ["phase0/**"]  # unchanged without include
    api = FakeApi()
    hub_sync.push("me/runs", tmp_path, path_in_repo="critic/van-s0/w0-49", api=api, delete=["lr_1e-05/resume/**"])
    assert api.calls[-1][1]["delete_patterns"] == ["lr_1e-05/resume/**"]
    hub_sync.push("me/runs", tmp_path, api=api)
    assert "delete_patterns" not in api.calls[-1][1]
    seen = {}
    monkeypatch.setattr(hub_sync, "pull", lambda *args, **kwargs: seen.update(pull=kwargs) or tmp_path)
    monkeypatch.setattr(hub_sync, "push", lambda *args, **kwargs: seen.update(push=kwargs) or "x")
    assert hub_sync.main(["pull", "--repo", "me/runs", "--path", "phaseA/van-s0", "--include", "a", "--include",
                          "b/**"]) == 0
    assert hub_sync.main(["push", "--repo", "me/runs", "--path", str(tmp_path), "--delete", "x/**"]) == 0
    assert seen["pull"]["include"] == ["a", "b/**"] and seen["push"]["delete"] == ["x/**"]


def test_push_can_upload_only_some_files(tmp_path, monkeypatch):
    """Phase A pushes run_meta.json and timing.json alone once the final status is written."""
    api = FakeApi()
    hub_sync.push("me/runs", tmp_path, path_in_repo="phaseA/van-s0", api=api,
                  include=["run_meta.json", "timing.json"])
    assert api.calls[-1][1]["allow_patterns"] == ["run_meta.json", "timing.json"]
    hub_sync.push("me/runs", tmp_path, api=api)
    assert "allow_patterns" not in api.calls[-1][1]  # everything without include
    seen = {}
    monkeypatch.setattr(hub_sync, "push", lambda *args, **kwargs: seen.update(kwargs) or "x")
    assert hub_sync.main(["push", "--repo", "me/runs", "--path", str(tmp_path), "--include", "run_meta.json"]) == 0
    assert seen["include"] == ["run_meta.json"]


def test_exists_answers_per_file_and_fails_loudly_when_the_repo_cannot_be_read(capsys, monkeypatch):
    """Phase B refuses a fresh start over a run the Hub holds: it asks which of the run's files are there."""

    class Holding(FakeApi):
        def __init__(self, files, **kwargs):
            super().__init__(**kwargs)
            self.files = set(files)

        def file_exists(self, repo_id, filename, repo_type=None):
            self.calls.append(("file_exists", repo_id, filename, repo_type))
            return filename in self.files

    api = Holding({"phaseB/b2-ramp10-van-s0/metrics.jsonl"})
    assert hub_sync.exists("me/runs", "phaseB/b2-ramp10-van-s0/", ["resume/state.json", "metrics.jsonl"],
                           api=api) == {"resume/state.json": False, "metrics.jsonl": True}
    assert ("file_exists", "me/runs", "phaseB/b2-ramp10-van-s0/resume/state.json", "dataset") in api.calls
    with pytest.raises(hub_sync.HubError, match="cannot read dataset repo me/runs"):
        hub_sync.exists("me/runs", "phaseB/x", ["metrics.jsonl"], api=Holding((), error=PermissionError("401")))
    monkeypatch.setattr(hub_sync, "_api", lambda api=None: Holding({"phaseB/x/metrics.jsonl"}))
    assert hub_sync.main(["exists", "--repo", "me/runs", "--path", "phaseB/x", "--file", "metrics.jsonl",
                          "--file", "resume/state.json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"metrics.jsonl": True, "resume/state.json": False}
    monkeypatch.setattr(hub_sync, "_api", lambda api=None: Holding((), error=PermissionError("401")))
    assert hub_sync.main(["exists", "--repo", "me/runs", "--path", "phaseB/x", "--file", "metrics.jsonl"]) == 1
