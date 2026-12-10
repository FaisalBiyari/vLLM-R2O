# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preliminary hosted source/history audit; never a release qualification pass."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

VERSION = "8.30.1"
BASE = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
MAX_BLOB = 128 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def isolated_env(home):
    return {"PATH": "/usr/bin:/bin", "HOME": str(home), "LANG": "C.UTF-8",
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_NO_REPLACE_OBJECTS": "1", "GIT_NO_LAZY_FETCH": "1",
            "GIT_TERMINAL_PROMPT": "0"}


def git(repo, env, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args],
                                   env=env, stderr=subprocess.DEVNULL)


def source_inventory(repo, revision, env, destination):
    """Materialize exact Git blobs, never execute or follow repository symlinks."""
    destination.mkdir(mode=0o700)
    rows = git(repo, env, "ls-tree", "-r", "-z", revision).split(b"\0")
    manifest = []
    with subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"],
                          env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as process:
        try:
            for row in rows:
                if not row:
                    continue
                meta, name = row.split(b"\t", 1)
                mode, kind, oid = meta.decode("ascii").split()
                require(kind == "blob" and mode in ("100644", "100755", "120000"),
                        "unsupported Git tree entry")
                require(re.fullmatch(r"[0-9a-f]{40}", oid), "unexpected object identity")
                name = name.decode("utf-8")
                parts = name.split("/")
                require(all(part not in ("", ".", "..", ".git") for part in parts),
                        "unsafe Git path")
                target = destination.joinpath(*parts)
                process.stdin.write(oid.encode() + b"\n")
                process.stdin.flush()
                header = process.stdout.readline().decode("ascii").split()
                require(len(header) == 3 and header[:2] == [oid, "blob"],
                        "missing Git blob")
                size = int(header[2])
                require(0 <= size <= MAX_BLOB, "oversized Git blob")
                data = process.stdout.read(size)
                require(len(data) == size and process.stdout.read(1) == b"\n",
                        "truncated Git blob")
                require(hashlib.sha1(b"blob " + str(size).encode() + b"\0" + data)
                        .hexdigest() == oid, "Git blob mismatch")
                target.parent.mkdir(parents=True, exist_ok=True)
                # A Git symlink is scanned as inert link-target text.
                with target.open("xb") as handle:
                    handle.write(data)
                manifest.append({"path": name, "mode": mode, "git_blob": oid,
                                 "size": size, "sha256": hashlib.sha256(data).hexdigest(),
                                 "spdx_header_observed": bool(re.search(
                                     rb"SPDX-License-Identifier:", data[:8192]))})
            process.stdin.close()
            require(process.wait(timeout=60) == 0, "Git blob read failed")
        except BaseException:
            process.kill()
            raise
    require(bool(manifest), "empty source tree")
    return manifest


def findings_records(path, code):
    require(code in (0, 10), "scanner execution failed")
    require(path.is_file() and not path.is_symlink()
            and path.stat().st_size <= 128 * 1024 * 1024, "missing/oversized scanner report")
    findings = json.loads(path.read_text())
    if findings is None:
        findings = []
    require(isinstance(findings, list) and all(isinstance(row, dict) for row in findings),
            "malformed scanner report")
    require((code == 0) == (not findings), "scanner status/report disagreement")
    return findings


def findings_count(path, code):
    return len(findings_records(path, code))


def tree_identity(repo, env, revision):
    identities = {}
    for row in git(repo, env, "ls-tree", "-r", "-z", revision).split(b"\0"):
        if row:
            meta, name = row.split(b"\t", 1)
            mode, kind, oid = meta.decode("ascii").split()
            if kind == "blob":
                identities[name.decode("utf-8")] = (mode, oid)
    return identities


def history_origins(findings, base_commits, reachable_commits):
    result = {"reachable_from_upstream_base": 0,
              "outside_upstream_base_history": 0, "unclassified": 0}
    for row in findings:
        commit = row.get("Commit")
        if isinstance(commit, str) and commit in base_commits:
            result["reachable_from_upstream_base"] += 1
        elif isinstance(commit, str) and commit in reachable_commits:
            result["outside_upstream_base_history"] += 1
        else:
            result["unclassified"] += 1
    return result


def source_path(row, candidate, source):
    value = row.get("File")
    if not isinstance(value, str) or not value or "\x00" in value:
        return None
    path = Path(value)
    candidates = set()
    if not path.is_absolute() and ".." not in path.parts:
        candidates.add(path.as_posix())
        if path.parts and path.parts[0] == source.name:
            candidates.add(Path(*path.parts[1:]).as_posix())
    elif path.is_absolute() and ".." not in path.parts and path.is_relative_to(source):
        candidates.add(path.relative_to(source).as_posix())
    matched = candidates.intersection(candidate)
    return matched.pop() if len(matched) == 1 else None


def source_origins(findings, base, candidate, source):
    result = {"unchanged_at_upstream_base": 0,
              "different_or_new_path": 0, "unclassified": 0}
    for row in findings:
        name = source_path(row, candidate, source)
        if name is None:
            result["unclassified"] += 1
        elif candidate[name] == base.get(name):
            result["unchanged_at_upstream_base"] += 1
        else:
            result["different_or_new_path"] += 1
    return result


def safe_locator(row, commit, blob):
    """Allowlist scanner-generated rule IDs, Git IDs and line numbers only."""
    rule = row.get("RuleID")
    first, last = row.get("StartLine"), row.get("EndLine")
    if not (isinstance(rule, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", rule)
            and isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit)
            and isinstance(blob, str) and re.fullmatch(r"[0-9a-f]{40}", blob)
            and type(first) is int and type(last) is int
            and 1 <= first <= last <= 100_000_000):
        return None
    return {"commit": commit, "blob": blob, "rule": rule,
            "first_line": first, "last_line": last}


def historical_blob(repo, env, commit, row):
    name = row.get("File")
    if (not isinstance(name, str) or not name or "\x00" in name
            or name.startswith("/") or any(p in ("", ".", "..", ".git") for p in name.split("/"))):
        return None
    raw = git(repo, env, "ls-tree", "-r", "-z", commit, "--", ":(literal)" + name)
    entries = raw.split(b"\0")
    if len(entries) != 2 or not entries[0]:
        return None
    meta, path = entries[0].split(b"\t", 1)
    mode, kind, oid = meta.decode("ascii").split()
    if kind != "blob" or os.fsdecode(path) != name:
        return None
    return oid


def private_locators(repo, env, revision, source, current_rows, history_rows,
                     base, candidate, base_commits, reachable):
    """Prioritize fork differences, without exporting names or secret material."""
    result = {"current": [], "history": [], "current_unlocated": 0,
              "history_unlocated": 0}
    for row in current_rows:
        name = source_path(row, candidate, source)
        if name is not None and candidate[name] == base.get(name):
            continue
        locator = safe_locator(row, revision, candidate[name][1]) if name is not None else None
        if locator is None:
            result["current_unlocated"] += 1
        else:
            result["current"].append(locator)
    for row in history_rows:
        commit = row.get("Commit")
        if isinstance(commit, str) and commit in base_commits:
            continue
        blob = (historical_blob(repo, env, commit, row)
                if isinstance(commit, str) and commit in reachable else None)
        locator = safe_locator(row, commit, blob)
        if locator is None:
            result["history_unlocated"] += 1
        else:
            result["history"].append(locator)
    return result


def scan(scanner, env, work, mode, source):
    report = work / (mode + ".json")
    command = [str(scanner), mode, str(source), "--config", str(work / "rules.toml"),
               "--gitleaks-ignore-path", str(work / "empty.ignore"),
               "--ignore-gitleaks-allow", "--redact=100", "--exit-code=10",
               "--report-format=json", "--report-path", str(report)]
    if mode == "git":
        command += ["--log-opts=--all --full-history -m"]
    with (work / (mode + ".log")).open("xb") as log:
        result = subprocess.run(command, cwd=work, env=env, stdout=log,
                                stderr=subprocess.STDOUT, timeout=900, check=False)
    return findings_records(report, result.returncode)


def run(repo, revision, scanner, output, work):
    require(re.fullmatch(r"[0-9a-f]{40}", revision), "invalid revision")
    env = isolated_env(work)
    require(git(repo, env, "rev-parse", "HEAD").decode().strip() == revision,
            "checkout mismatch")
    require(git(repo, env, "rev-parse", "--is-shallow-repository").strip() == b"false",
            "shallow checkout")
    for name in ("objects/info/alternates", "objects/info/http-alternates"):
        path = git(repo, env, "rev-parse", "--path-format=absolute", "--git-path", name)
        require(not Path(os.fsdecode(path.rstrip(b"\n"))).exists(), "alternate object store")
    config = subprocess.run(["git", "-C", str(repo), "config", "--get-regexp",
                             r"^(extensions\.partialclone|remote\..*\.promisor)$"],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    require(config.returncode == 1, "partial/promisor checkout or configuration error")
    tree = git(repo, env, "rev-parse", revision + "^{tree}").decode().strip()
    refs = git(repo, env, "for-each-ref", "--format=%(refname) %(objectname)")
    require(bool(refs), "missing local refs")
    git(repo, env, "fsck", "--full", "--no-reflogs")
    reachable = set(git(repo, env, "rev-list", "--all", revision).decode().splitlines())
    upstream = set(git(repo, env, "rev-list", BASE).decode().splitlines())
    require(bool(upstream) and upstream <= reachable, "missing upstream base history")
    commits = len(reachable)
    version = subprocess.check_output([str(scanner), "version"], cwd=work, env=env,
                                      stderr=subprocess.DEVNULL).decode().strip()
    require(version in (VERSION, "v" + VERSION), "unexpected scanner version")
    (work / "rules.toml").write_text("[extend]\nuseDefault = true\n")
    (work / "empty.ignore").touch()
    manifest = source_inventory(repo, revision, env, work / "source")
    history = scan(scanner, env, work, "git", repo)
    source = scan(scanner, env, work, "dir", work / "source")
    upstream_files = tree_identity(repo, env, BASE)
    candidate_files = {row["path"]: (row["mode"], row["git_blob"]) for row in manifest}
    history_counts = history_origins(history, upstream, reachable)
    source_counts = source_origins(source, upstream_files, candidate_files, work / "source")
    require(refs == git(repo, env, "for-each-ref", "--format=%(refname) %(objectname)"),
            "refs changed during audit")
    payload = {
        "schema": 3, "upstream_base": BASE,
        "scope": "hosted_checkout_reachable_history_and_candidate_tree",
        "revision": revision, "tree": tree, "scanner": "gitleaks",
        "scanner_version": VERSION,
        "scanner_binary_sha256": hashlib.sha256(scanner.read_bytes()).hexdigest(),
        "local_ref_count": len(refs.splitlines()),
        "local_ref_inventory_sha256": hashlib.sha256(refs).hexdigest(),
        "reachable_commit_count": commits, "git_fsck": "PASS",
        "tracked_blob_count": len(manifest),
        "tracked_bytes": sum(row["size"] for row in manifest),
        "symlink_blob_count": sum(row["mode"] == "120000" for row in manifest),
        "spdx_header_observed_count": sum(row["spdx_header_observed"] for row in manifest),
        "source_inventory_sha256": hashlib.sha256(json.dumps(
            manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "history_findings": len(history), "source_findings": len(source),
        "history_origin_counts": history_counts, "source_origin_counts": source_counts,
        "scan_status": "TRIAGE_REQUIRED" if history or source else "NO_MATCHES_OBSERVED",
        "release_qualification": "NOT_ESTABLISHED",
    }
    # Never emit locators in a public repository. The workflow sets this
    # from GitHub's repository privacy flag; missing/unknown means disabled.
    if os.environ.get("R2O_PRIVATE_REPOSITORY") == "true":
        payload["private_review_locators"] = private_locators(
            repo, env, revision, work / "source", source, history,
            upstream_files, candidate_files, upstream, reachable)
    with output.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(payload, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--scanner", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    # Never emit exception values, source paths, scanner output or findings.
    try:
        with tempfile.TemporaryDirectory(prefix="r2o-audit-") as temporary:
            run(args.repo.resolve(), args.revision, args.scanner.resolve(),
                args.output.resolve(), Path(temporary))
    except (Exception, KeyboardInterrupt):
        print("Hosted source audit BLOCKED: execution or evidence validation failed.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
