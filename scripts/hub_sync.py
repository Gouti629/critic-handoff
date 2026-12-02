#!/usr/bin/env python
"""Push run directories to, or pull them from, a private Hugging Face dataset repo.

  python scripts/hub_sync.py push  --repo USER/critic-handoff-runs [--path runs/phase0] [--message MSG]
  python scripts/hub_sync.py pull  --repo USER/critic-handoff-runs [--path phase0] [--dest runs]
  python scripts/hub_sync.py check --repo USER/critic-handoff-runs

A local run dir runs/<name> is stored at <name>/ in the repo, so `pull --path <name>` restores runs/<name>.
The repo is created private if missing (create_repo(exist_ok=True)); if it already exists and is public,
uploads are refused. Auth: the HF_TOKEN environment variable or `huggingface-cli login`.
"""

from __future__ import annotations

import argparse
import sys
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
         message: str | None = None, api=None) -> str:
    """Upload a local run dir to <path_in_repo> (default: the dir's name) in the dataset repo."""
    api = _api(api)
    local = Path(path)
    if not local.is_dir():
        raise HubError(f"{local} is not a directory")
    ensure_private_repo(repo_id, api)
    target = path_in_repo or local.resolve().name
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(local),
        path_in_repo=target,
        commit_message=message or f"sync {target}",
        ignore_patterns=IGNORE_PATTERNS,
    )
    return target


def pull(repo_id: str, path: str | None = "phase0", dest: str | Path = "runs") -> Path:
    """Download <path>/ from the dataset repo into <dest>/<path> (everything if path is empty)."""
    from huggingface_hub import snapshot_download

    allow = [f"{path.strip('/')}/**"] if path else None
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(dest), allow_patterns=allow)
    return Path(dest) / (path or "")


def check(repo_id: str, api=None) -> str:
    """Verify credentials and that the repo exists (creating it) and is private. Returns the user name."""
    api = _api(api)
    user = api.whoami().get("name", "?")
    ensure_private_repo(repo_id, api)
    return user


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    p_push = sub.add_parser("push", help="upload a run dir")
    p_push.add_argument("--repo", required=True)
    p_push.add_argument("--path", default="runs/phase0", help="local run dir (default runs/phase0)")
    p_push.add_argument("--path_in_repo", default=None, help="target folder in the repo (default: dir name)")
    p_push.add_argument("--message", default=None)
    p_pull = sub.add_parser("pull", help="download a run dir")
    p_pull.add_argument("--repo", required=True)
    p_pull.add_argument("--path", default="phase0", help="folder in the repo (default phase0; '' = all)")
    p_pull.add_argument("--dest", default="runs", help="local parent dir (default runs)")
    p_check = sub.add_parser("check", help="verify auth and that the repo is private")
    p_check.add_argument("--repo", required=True)
    args = parser.parse_args(argv)

    try:
        if args.action == "push":
            target = push(args.repo, args.path, args.path_in_repo, args.message)
            print(f"pushed {args.path} -> {args.repo}:{target}")
        elif args.action == "pull":
            local = pull(args.repo, args.path, args.dest)
            print(f"pulled {args.repo}:{args.path or '/'} -> {local}")
        else:
            user = check(args.repo)
            print(f"ok: logged in as {user}; {args.repo} is a private dataset repo")
    except HubError as exc:
        print(f"hub_sync: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
