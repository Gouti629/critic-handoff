#!/usr/bin/env python
"""Push run directories to, or pull them from, a private Hugging Face dataset repo.

  python scripts/hub_sync.py push  --repo USER/critic-handoff-runs [--path runs/phase0] [--message MSG]
                                   [--path_in_repo DIR] [--exclude PATTERN ...] [--delete PATTERN ...]
                                   [--include PATTERN ...]
  python scripts/hub_sync.py pull  --repo USER/critic-handoff-runs [--path phase0] [--dest runs]
                                   [--include PATTERN ...]
  python scripts/hub_sync.py check --repo USER/critic-handoff-runs
  python scripts/hub_sync.py exists --repo USER/critic-handoff-runs --path phaseB/<run> --file metrics.jsonl ...

A local run dir runs/<name> is stored at <name>/ in the repo, so `pull --path <name>` restores runs/<name>.
Patterns are globs relative to the run dir: --exclude skips local files, --delete removes remote files in the
same commit, --include pushes or pulls only the matching files. `exists` prints a JSON object {file: true|false}
for the files (relative to --path) that the repo holds.
The repo is created private if missing (create_repo(exist_ok=True)); if it already exists and is public,
uploads are refused. Auth: the HF_TOKEN environment variable or `huggingface-cli login`. `pull` first checks
that the repo is reachable, so a missing login fails instead of "pulling" nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

IGNORE_PATTERNS = ["*.tmp", "**/*.tmp", "**/__pycache__/**", "*.lock"]


class HubError(RuntimeError):
    pass


def _api(api=None):
    if api is not None:
        return api
    from huggingface_hub import HfApi

    return HfApi()


def ensure_private_repo(repo_id: str, api=None) -> None:
    api = _api(api)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    info = api.repo_info(repo_id, repo_type="dataset")
    if not getattr(info, "private", False):
        raise HubError(f"dataset repo {repo_id} exists and is PUBLIC; refusing to upload run outputs to it. "
                       "Make it private on the Hub, or use another repo.")


def push(repo_id: str, path: str | Path = "runs/phase0", path_in_repo: str | None = None,
         message: str | None = None, api=None, exclude: Sequence[str] = (), delete: Sequence[str] = (),
         include: Sequence[str] = ()) -> str:
    """Upload a local run dir to <path_in_repo> (default: the dir's name) in the dataset repo.

    ``exclude``: extra glob patterns (relative to the run dir, e.g. "resume/**") that are not uploaded.
    ``delete``: glob patterns (relative to <path_in_repo>) of remote files deleted in the same commit.
    ``include``: glob patterns (relative to the run dir); when given, only matching files are uploaded.
    """
    api = _api(api)
    local = Path(path)
    if not local.is_dir():
        raise HubError(f"{local} is not a directory")
    ensure_private_repo(repo_id, api)
    target = path_in_repo or local.resolve().name
    kwargs = {"delete_patterns": list(delete)} if delete else {}
    if include:
        kwargs["allow_patterns"] = list(include)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(local),
        path_in_repo=target,
        commit_message=message or f"sync {target}",
        ignore_patterns=[*IGNORE_PATTERNS, *exclude],
        **kwargs,
    )
    return target


def pull(repo_id: str, path: str | None = "phase0", dest: str | Path = "runs", api=None,
         include: Sequence[str] = ()) -> Path:
    """Download <path>/ from the dataset repo into <dest>/<path> (everything if path is empty).

    ``include``: glob patterns relative to <path> (e.g. "rollouts/step_0000.parquet"); only those are pulled.
    """
    # Without this check a missing login is silent: snapshot_download falls back to whatever is already in
    # the local folder and returns as if it had pulled.
    try:
        _api(api).repo_info(repo_id, repo_type="dataset")
    except Exception as exc:
        raise HubError(f"cannot read dataset repo {repo_id} ({type(exc).__name__}: {exc}). Log in with "
                       "`huggingface-cli login` or set HF_TOKEN, and check the repo name.") from exc
    from huggingface_hub import snapshot_download

    base = path.strip("/") if path else ""
    if include:
        allow = [f"{base}/{p.lstrip('/')}" if base else p.lstrip("/") for p in include]
    else:
        allow = [f"{base}/**"] if base else None
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(dest), allow_patterns=allow)
    return Path(dest) / (path or "")


def check(repo_id: str, api=None) -> str:
    """Verify credentials and that the repo exists (creating it) and is private. Returns the user name."""
    api = _api(api)
    user = api.whoami().get("name", "?")
    ensure_private_repo(repo_id, api)
    return user


def exists(repo_id: str, path: str, files: Sequence[str], api=None) -> dict[str, bool]:
    """{file: whether the dataset repo holds <path>/<file>} for each of ``files``. A repo that cannot be read is an
    error (HubError), never an empty answer: Phase B refuses to start over a run the Hub holds."""
    api = _api(api)
    try:
        api.repo_info(repo_id, repo_type="dataset")
    except Exception as exc:
        raise HubError(f"cannot read dataset repo {repo_id} ({type(exc).__name__}: {exc})") from exc
    base = path.strip("/")
    return {f: bool(api.file_exists(repo_id, f"{base}/{f.lstrip('/')}" if base else f.lstrip("/"),
                                    repo_type="dataset")) for f in files}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    p_push = sub.add_parser("push", help="upload a run dir")
    p_push.add_argument("--repo", required=True)
    p_push.add_argument("--path", default="runs/phase0", help="local run dir (default runs/phase0)")
    p_push.add_argument("--path_in_repo", default=None, help="target folder in the repo (default: dir name)")
    p_push.add_argument("--message", default=None)
    p_push.add_argument("--exclude", action="append", default=[], metavar="PATTERN",
                        help="glob relative to the run dir that is not uploaded (repeatable), e.g. 'resume/**'")
    p_push.add_argument("--delete", action="append", default=[], metavar="PATTERN",
                        help="glob relative to --path_in_repo of remote files to delete in the same commit")
    p_push.add_argument("--include", action="append", default=[], metavar="PATTERN",
                        help="glob relative to the run dir: upload only matching files (repeatable)")
    p_pull = sub.add_parser("pull", help="download a run dir")
    p_pull.add_argument("--repo", required=True)
    p_pull.add_argument("--path", default="phase0", help="folder in the repo (default phase0; '' = all)")
    p_pull.add_argument("--dest", default="runs", help="local parent dir (default runs)")
    p_pull.add_argument("--include", action="append", default=[], metavar="PATTERN",
                        help="glob relative to --path: pull only matching files (repeatable)")
    p_check = sub.add_parser("check", help="verify auth and that the repo is private")
    p_check.add_argument("--repo", required=True)
    p_exists = sub.add_parser("exists", help="print {file: true|false} for files under --path in the repo")
    p_exists.add_argument("--repo", required=True)
    p_exists.add_argument("--path", required=True, help="folder in the repo, e.g. phaseB/b2-ramp10-van-s0")
    p_exists.add_argument("--file", action="append", required=True, metavar="FILE",
                          help="file relative to --path (repeatable), e.g. resume/state.json")
    args = parser.parse_args(argv)

    try:
        if args.action == "push":
            target = push(args.repo, args.path, args.path_in_repo, args.message, exclude=args.exclude,
                          delete=args.delete, include=args.include)
            print(f"pushed {args.path} -> {args.repo}:{target}")
        elif args.action == "pull":
            local = pull(args.repo, args.path, args.dest, include=args.include)
            print(f"pulled {args.repo}:{args.path or '/'} -> {local}")
        elif args.action == "exists":
            print(json.dumps(exists(args.repo, args.path, args.file)))
        else:
            user = check(args.repo)
            print(f"ok: logged in as {user}; {args.repo} is a private dataset repo")
    except HubError as exc:
        print(f"hub_sync: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
