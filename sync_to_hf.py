"""Sync research docs, code, constructed probe data, checkpoints, and results to HuggingFace."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_id", type=str, default="UUUooUUU/trimodal-jev-toxicity-isolation")
    parser.add_argument("--local_dir", type=str, default=".")
    parser.add_argument("--path_in_repo", type=str, default="")
    parser.add_argument("--private", action="store_true", default=True)
    parser.add_argument("--message", type=str, default="Sync trimodal toxicity isolation research resources")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(Path(args.local_dir).resolve()),
        path_in_repo=args.path_in_repo,
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=args.message,
        ignore_patterns=["__pycache__/*", "*.pyc", ".git/*", ".DS_Store"],
    )
    print(f"Synced {args.local_dir} -> https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
