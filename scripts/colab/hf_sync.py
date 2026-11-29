#!/usr/bin/env python3
"""HF dataset transfer for Colab hosts (same scope rules as scripts/a100/revision.slurm).

  hf_sync.py pull --include PAT [PAT ...]      download files matching PAT that are missing here
  hf_sync.py push --include PAT [PAT ...]      upload matching files (resumable upload_large_folder)
  --allow-checkpoints                          also move checkpoint-* dirs (and, on pull, weights):
                                               only for the 14B sweep bracket (D-075, user decision)

Paths are repository-relative: the dataset mirrors the repository layout. Resume state,
locks and checkpoints never leave the host; weights are never downloaded. A push is refused
when a matching file contains a token pattern or the HF token itself (the dataset is public).
HF_TOKEN comes from the environment or <repo>/.hf_token.
"""
import argparse
import fnmatch
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = os.environ.get("RCG_HF_REPO", "PhucInAI/code-review-comment-generation")
EXCLUDE = ["*/checkpoint-*", "*/.pool/*", "*.lock", "*/test_progress/*", "*.progress/*", ".cache/*"]
WEIGHTS = ["*.safetensors", "*.bin", "*.pt", "*.pth"]
TOKEN_RE = re.compile(rb"hf_[A-Za-z0-9]{30,}")


def token():
    value = os.environ.get("HF_TOKEN")
    if not value and (ROOT / ".hf_token").exists():
        value = (ROOT / ".hf_token").read_text().strip()
    if not value:
        sys.exit("HF_TOKEN missing (environment or .hf_token)")
    return value


def matches(path, include, exclude):
    return any(fnmatch.fnmatch(path, p) for p in include) and not any(fnmatch.fnmatch(path, p) for p in exclude)


def pull(include, exclude):
    from huggingface_hub import HfApi, snapshot_download
    import glob
    files = HfApi(token=token()).list_repo_files(REPO, repo_type="dataset")
    wanted = [f for f in files if matches(f, include, exclude)]
    missing = [f for f in wanted if not (ROOT / f).exists()]
    print(f"HF {REPO}: {len(files)} files, {len(wanted)} in scope, {len(missing)} to download", flush=True)
    for start in range(0, len(missing), 500):
        snapshot_download(REPO, repo_type="dataset", local_dir=ROOT, token=token(),
                          allow_patterns=[glob.escape(f) for f in missing[start:start + 500]])
    return 0


def push(include, exclude):
    from huggingface_hub import HfApi
    secret = token().encode()
    files = [p for p in ROOT.rglob("*") if p.is_file()
             and matches(str(p.relative_to(ROOT)), include, exclude)]
    leaks = []
    for p in files:
        if p.suffix in (".safetensors", ".bin", ".pt", ".pth"):
            continue
        try:
            data = p.read_bytes()
        except OSError:
            continue
        if secret in data or TOKEN_RE.search(data):
            leaks.append(str(p))
    if leaks:
        print("Possible secret in files to push; push refused:", *leaks, sep="\n    ")
        return 4
    print(f"push {len(files)} files ({' '.join(include)}) -> https://huggingface.co/datasets/{REPO}", flush=True)
    if not files:
        return 0
    HfApi(token=token()).upload_large_folder(
        repo_id=REPO, repo_type="dataset", folder_path=str(ROOT), allow_patterns=include,
        ignore_patterns=exclude, num_workers=int(os.environ.get("RCG_HF_UPLOAD_WORKERS", "4")),
        print_report=False)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["pull", "push"])
    parser.add_argument("--include", nargs="+", required=True)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--allow-checkpoints", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    exclude = [p for p in EXCLUDE if not (args.allow_checkpoints and p == "*/checkpoint-*")] + args.exclude
    if args.action == "pull":
        return pull(args.include, exclude + ([] if args.allow_checkpoints else WEIGHTS))
    return push(args.include, exclude)


if __name__ == "__main__":
    sys.exit(main())
