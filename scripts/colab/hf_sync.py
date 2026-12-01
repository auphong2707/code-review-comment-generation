#!/usr/bin/env python3
"""HF dataset transfer for Colab hosts (same scope rules as scripts/a100/revision.slurm).

  hf_sync.py pull --include PAT [PAT ...]      download files matching PAT that are missing here
  hf_sync.py push --include PAT [PAT ...]      upload matching files (resumable upload_large_folder)
  --allow-checkpoints                          also move checkpoint-* dirs (and, on pull, weights):
                                               only for the 14B sweep bracket (D-075, user decision)
  --prune-checkpoints                          push only: after the upload, delete remote checkpoint-N dirs
                                               that no longer exist here (a run moving between VMs, D-079);
                                               a run with no local checkpoint is never pruned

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


CHECKPOINT_RE = re.compile(r"^(.*)/checkpoint-(\d+)/")


def run_dirs(include):
    """Literal run directories named as `<run>/*` (the 14B sweep bracket); globs are not runs."""
    return [p[:-2] for p in include if p.endswith("/*") and not any(c in p[:-2] for c in "*?[")]


def local_valid_steps(run):
    """Steps of local checkpoint dirs whose recovery_complete.json manifest matches the files."""
    import json
    steps = []
    for ckpt in (ROOT / run).glob("checkpoint-*"):
        step = ckpt.name.removeprefix("checkpoint-")
        try:
            files = json.loads((ckpt / "recovery_complete.json").read_text())["files"]
            if step.isdigit() and files and all((ckpt / n).is_file() and (ckpt / n).stat().st_size == size
                                                for n, size in files.items()):
                steps.append(int(step))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return sorted(steps)


def remote_steps(files, run):
    """Steps of remote checkpoint dirs under `run` that carry a recovery_complete.json."""
    return sorted({int(m.group(2)) for f in files if f.endswith("/recovery_complete.json")
                   for m in [CHECKPOINT_RE.match(f)] if m and m.group(1) == run})


def drop_invalid_checkpoints(run):
    """After a pull: a half-uploaded checkpoint dir would make resume refuse; remove it."""
    import shutil
    valid = set(local_valid_steps(run))
    for ckpt in (ROOT / run).glob("checkpoint-*"):
        step = ckpt.name.removeprefix("checkpoint-")
        if step.isdigit() and int(step) not in valid:
            print(f"removing incomplete {ckpt.relative_to(ROOT)}", flush=True)
            shutil.rmtree(ckpt)


def pull(include, exclude, checkpoints=False):
    from huggingface_hub import HfApi, snapshot_download
    import glob
    files = HfApi(token=token()).list_repo_files(REPO, repo_type="dataset")
    runs = run_dirs(include) if checkpoints else []
    for run in runs:   # a newer copy elsewhere (the run moved VMs): replace, never mix, the local one
        local, remote = local_valid_steps(run), remote_steps(files, run)
        if remote and (not local or remote[-1] > local[-1]) and (ROOT / run).exists():
            import shutil
            print(f"{run}: HF step {remote[-1]} is newer than local {local[-1] if local else 'none'}; replacing", flush=True)
            shutil.rmtree(ROOT / run)
    wanted = [f for f in files if matches(f, include, exclude)]
    missing = [f for f in wanted if not (ROOT / f).exists()]
    print(f"HF {REPO}: {len(files)} files, {len(wanted)} in scope, {len(missing)} to download", flush=True)
    for start in range(0, len(missing), 500):
        snapshot_download(REPO, repo_type="dataset", local_dir=ROOT, token=token(),
                          allow_patterns=[glob.escape(f) for f in missing[start:start + 500]])
    for run in runs:
        drop_invalid_checkpoints(run)
    return 0


def push(include, exclude, checkpoints=False):
    from huggingface_hub import HfApi
    secret = token().encode()
    refused = []
    if checkpoints:
        remote = HfApi(token=token()).list_repo_files(REPO, repo_type="dataset")
        for run in run_dirs(include):
            local, steps = local_valid_steps(run), remote_steps(remote, run)
            if steps and (not local or local[-1] < steps[-1]):   # another VM moved this run further
                print(f"{run}: local step {local[-1] if local else 'none'} < HF step {steps[-1]}; "
                      "stale copy, not pushed", flush=True)
                include = [p for p in include if p != run + "/*"]; refused.append(run)
                continue
            valid = set(local)
            exclude = exclude + [f"{run}/{c.name}/*" for c in (ROOT / run).glob("checkpoint-*")
                                 if not (c.name.removeprefix("checkpoint-").isdigit()
                                         and int(c.name.removeprefix("checkpoint-")) in valid)]
        if not include:
            return 5
    newer = float(os.environ.get("RCG_PUSH_NEWER_THAN") or 0)   # only files this host wrote (vm_run)
    files = [p for p in ROOT.rglob("*") if p.is_file()
             and matches(str(p.relative_to(ROOT)), include, exclude) and p.stat().st_mtime > newer]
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
    import glob
    allow = [glob.escape(str(p.relative_to(ROOT))) for p in files] if newer else include
    HfApi(token=token()).upload_large_folder(
        repo_id=REPO, repo_type="dataset", folder_path=str(ROOT), allow_patterns=allow,
        ignore_patterns=exclude, num_workers=int(os.environ.get("RCG_HF_UPLOAD_WORKERS", "4")),
        print_report=False)
    return 5 if refused else 0


def prune(include):
    """Delete remote checkpoint dirs of `include` runs that this host rotated away. Only steps
    older than this host's newest valid local step are touched, so a stale VM never deletes a
    newer VM's progress; a run without a valid local checkpoint is never pruned."""
    from huggingface_hub import CommitOperationDelete, HfApi
    api = HfApi(token=token())
    files = api.list_repo_files(REPO, repo_type="dataset")
    stale = []
    for run in run_dirs(include):
        local = local_valid_steps(run)
        if not local:
            continue
        keep = set(local)
        stale += [f for f in files for m in [CHECKPOINT_RE.match(f)]
                  if m and m.group(1) == run and int(m.group(2)) not in keep and int(m.group(2)) < local[-1]]
    print(f"prune {len(stale)} remote file(s) of rotated checkpoints", flush=True)
    if stale:
        api.create_commit(repo_id=REPO, repo_type="dataset", commit_message="Prune rotated recovery checkpoints",
                          operations=[CommitOperationDelete(path_in_repo=f) for f in stale])
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["pull", "push"])
    parser.add_argument("--include", nargs="+", required=True)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--allow-checkpoints", action="store_true")
    parser.add_argument("--prune-checkpoints", action="store_true")
    args = parser.parse_args()
    if args.prune_checkpoints and not (args.action == "push" and args.allow_checkpoints):
        parser.error("--prune-checkpoints needs push --allow-checkpoints")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    exclude = [p for p in EXCLUDE if not (args.allow_checkpoints and p == "*/checkpoint-*")] + args.exclude
    if args.action == "pull":
        return pull(args.include, exclude + ([] if args.allow_checkpoints else WEIGHTS), args.allow_checkpoints)
    rc = push(args.include, exclude, args.allow_checkpoints)
    return prune(args.include) if rc == 0 and args.prune_checkpoints else rc


if __name__ == "__main__":
    sys.exit(main())
