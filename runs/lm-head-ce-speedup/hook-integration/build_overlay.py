"""Materialize only changed files over the existing GIFT base checkout."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess


BASE = "a1cf6bf8d"
REVIEW = "eef663e43"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def files_below(root):
    return {
        path.relative_to(root): path
        for folder in ("torchtitan", "tests")
        for path in (root / folder).rglob("*")
        if path.is_file() and not path.name.startswith("._")
    }


def patch_paths(patch, out, git_env):
    stat = subprocess.check_output(
        ["git", "apply", "--numstat", "-z", str(patch)], cwd=out, env=git_env
    )
    paths = {Path(item.decode().split("\t", 2)[2]) for item in stat.split(b"\0") if item}
    if any(path.parts[0] not in ("torchtitan", "tests") or ".." in path.parts for path in paths):
        raise ValueError(f"Unexpected path in {patch}")
    return paths


def build(base, pinned, patch, out):
    revision = git(base, "rev-parse", "HEAD").decode().strip()
    if not revision.startswith(BASE):
        raise RuntimeError(f"Expected base {BASE}, got {revision}")
    source_files = {}
    for value in git(base, "ls-tree", "-r", "--name-only", "-z", "HEAD", "torchtitan", "tests").split(b"\0"):
        if value:
            path = Path(value.decode())
            source_files[path] = base / path
    pinned_files = files_below(pinned)
    for value in git(base, "diff", "--name-only", "-z", "HEAD", "--", "torchtitan", "tests").split(b"\0"):
        if value and Path(value.decode()) not in pinned_files:
            raise RuntimeError(f"Unpinned changed base file: {value.decode()}")
    source_files.update(pinned_files)
    out.mkdir(parents=True)
    git_env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(out.resolve().parent))
    patched = patch_paths(patch, out, git_env) if patch is not None else set()
    for relative, source in source_files.items():
        dest = out / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if relative in pinned_files or relative in patched:
            shutil.copyfile(source, dest)
        else:
            dest.symlink_to(source)
    if patch is not None:
        subprocess.run(["git", "apply", "--check", str(patch)], cwd=out, env=git_env, check=True)
        subprocess.run(["git", "apply", str(patch)], cwd=out, env=git_env, check=True)
    (out / "source.txt").write_text(
        f"base={revision}\nreview={REVIEW}\n" + "".join(
            f"{hashlib.sha256((out / relative).read_bytes()).hexdigest()}  {relative}\n"
            for relative in sorted(set(pinned_files) | patched)
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--pinned", type=Path, required=True)
    parser.add_argument("--patch", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(
        args.base.resolve(),
        args.pinned,
        args.patch.resolve() if args.patch is not None else None,
        args.out,
    )
