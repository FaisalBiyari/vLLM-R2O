# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Export and verify the full committed R2O delta without checking out files."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

UPSTREAM = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def full_sha(value, length=40):
    require(re.fullmatch("[0-9a-f]{" + str(length) + "}", value),
            f"expected a full lowercase {length}-digit hex digest")
    return value


def git(repo, *args, data=None, index=None):
    # Do not inherit an alternate repository, index, replace refs or injected
    # Git config. The selected local repository/config and Git binary are
    # trusted inputs; no checkout, hooks, network fetch or external diff.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_ATTR_NOSYSTEM="1", GIT_NO_REPLACE_OBJECTS="1",
               GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0",
               GIT_NO_LAZY_FETCH="1")
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    command = ["git", "-C", str(repo), "-c", "core.hooksPath=" + os.devnull,
               "-c", "core.attributesFile=" + os.devnull,
               "-c", "core.fsmonitor=false", "-c", "apply.ignoreWhitespace=no",
               *args]
    return subprocess.run(command, input=data, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, env=env, check=True).stdout


def commit_tree(repo, revision):
    full_sha(revision)
    actual = git(repo, "rev-parse", "--verify", revision + "^{commit}").decode().strip()
    require(actual == revision, "not the exact requested commit")
    return full_sha(git(repo, "rev-parse", revision + "^{tree}").decode().strip())


def verify_patch(repo, base, expected_tree, patch, expected_sha256):
    """Reproduce a trusted expected tree in an isolated temporary index."""
    commit_tree(repo, base)
    full_sha(expected_tree)
    full_sha(expected_sha256, 64)
    require(hashlib.sha256(patch).hexdigest() == expected_sha256, "patch digest mismatch")
    require(bool(patch), "empty patch")
    with tempfile.TemporaryDirectory(prefix="r2o-port-index-") as tmp:
        index = Path(tmp) / "index"
        git(repo, "read-tree", base, index=index)
        git(repo, "apply", "--cached", "--check", "--whitespace=nowarn", "-", data=patch,
            index=index)
        git(repo, "apply", "--cached", "--whitespace=nowarn", "-", data=patch,
            index=index)
        actual = git(repo, "write-tree", index=index).decode().strip()
        require(actual == expected_tree, "reconstructed tree mismatch")
    return actual


def verify_from_base_only(repo, base, revision, expected_tree, patch, sha256):
    """Round-trip using only the pinned base snapshot, not the target objects."""
    require(bool(patch), "empty patch")
    source = Path(repo).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="r2o-port-base-") as tmp:
        scratch = Path(tmp) / "base.git"
        git(Path(tmp), "init", "--bare", "--object-format=sha1", "--template=",
            str(scratch))
        # Fetch a single base snapshot from the trusted local source. No
        # network transport, clone hardlinks, alternates or target history.
        git(scratch, "-c", "protocol.allow=never", "-c", "protocol.file.allow=always",
            "fetch", "--no-tags", "--no-recurse-submodules", "--depth=1",
            "--no-write-fetch-head", "--", str(source), base)
        require(not (scratch / "objects/info/alternates").exists(),
                "base verification must not use alternate objects")
        require(commit_tree(scratch, base) == commit_tree(source, base),
                "isolated base tree mismatch")
        missing = git(scratch, "cat-file", "--batch-check",
                      data=f"{revision}\n{expected_tree}\n".encode()).decode().splitlines()
        require(missing == [f"{revision} missing", f"{expected_tree} missing"],
                "base verification unexpectedly contains target objects")
        return verify_patch(scratch, base, expected_tree, patch, sha256)


def export_patch(repo, base, revision, output):
    require(git(repo, "rev-parse", "--is-shallow-repository").strip() == b"false",
            "export requires a full, non-shallow source repository")
    base_tree = commit_tree(repo, base)
    target_tree = commit_tree(repo, revision)
    git(repo, "merge-base", "--is-ancestor", base, revision)
    patch = git(repo, "diff", "--binary", "--full-index", "--no-ext-diff",
                "--no-textconv", "--no-renames", "--no-color", "--no-relative",
                "--src-prefix=a/", "--dst-prefix=b/", "--ignore-submodules=none",
                "--submodule=short", base, revision, "--")
    sha256 = hashlib.sha256(patch).hexdigest()
    verify_from_base_only(repo, base, revision, target_tree, patch, sha256)
    manifest = {"schema": 1, "base": base, "base_tree": base_tree,
                "revision": revision, "tree": target_tree, "patch_sha256": sha256}
    # Publish only after exact tree reproduction. Never overwrite existing
    # evidence; the parent must already exist and be trusted.
    output = Path(output)
    output.mkdir(mode=0o700)
    with (output / "r2o.patch").open("xb") as f:
        f.write(patch)
    with (output / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--base", default=UPSTREAM,
                        help="full reviewed ancestor commit SHA")
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--revision", required=True)
    export.add_argument("--output", required=True, type=Path)
    verify = sub.add_parser("verify")
    verify.add_argument("--patch", required=True, type=Path)
    verify.add_argument("--tree", required=True)
    verify.add_argument("--sha256", required=True)
    args = parser.parse_args()
    try:
        if args.command == "export":
            print(json.dumps(export_patch(args.repo, args.base, args.revision, args.output)))
        else:
            print("PASS: " + verify_patch(args.repo, args.base, args.tree,
                                          args.patch.read_bytes(), args.sha256))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"R2O port verification failed: {exc}\n")


if __name__ == "__main__":
    main()
