# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only historical asset and tracked binary triage, never release approval."""

import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2o_hosted_source_audit import (BASE, git, isolated_env, source_inventory, tree_identity)
from r2o_install_lock import archive_inventory, wheel_metadata
from r2o_source_catalog import categories

ASSETS = {
    "alu_attn-0.13.1-cp312-cp312-linux_x86_64.whl": (
        9902751, "b9718e855e63f11aeaf7d87fa8384c48ef6353eb369d311550203ea07a0e4e02"),
    "vllm-0.12.0+rocm101-cp312-cp312-linux_x86_64.whl": (
        75063407, "e678b4559ff071a89bc9a34741a4ff7e00d48c4bd5d998d122bd4aa5a0afb3bb"),
    "SHA256SUMS.txt": (
        226, "72eb8f38c3418a4159009c284ed452727cf0bcb19d7c3851e07431ac65d1fd39"),
}
MAX_MEMBER = 512 * 1024 * 1024
MAX_UNPACKED = 2 * 1024 * 1024 * 1024
STRINGS = re.compile(rb"[\x20-\x7e]{5,}")
BINARY_SUFFIX = re.compile(r"\.(?:so(?:\.\d+)*|a|bin|o|pt|pth|safetensors|onnx|zip|gz|png|jpe?g|pdf|webp|ttf|woff2?|ico|npz|npy|wasm|mp4|gif)$", re.I)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    require(path.is_file() and not path.is_symlink(), "regular file required")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_sum_manifest(directory):
    require(directory.is_dir() and not directory.is_symlink(), "invalid asset directory")
    require({p.name for p in directory.iterdir()} == set(ASSETS), "asset inventory differs")
    for name, (size, digest) in ASSETS.items():
        path = directory / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == size
                and file_sha(path) == digest, "asset size or digest differs")
    result = {}
    for line in (directory / "SHA256SUMS.txt").read_text().splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-f]{64})[ \t]+(?:\*)?([A-Za-z0-9_.+!-]+\.whl)", line)
        require(match and match[2] not in result, "invalid historical sum entry")
        result[match[2]] = match[1]
    require(result == {name: digest for name, (_, digest) in ASSETS.items()
                       if name.endswith(".whl")}, "historical manifest differs")
    return result


def magic(data):
    for signature, kind in ((b"\x7fELF", "ELF"), (b"\x89PNG\r\n\x1a\n", "PNG"),
                            (b"\xff\xd8\xff", "JPEG"), (b"GIF87a", "GIF"),
                            (b"GIF89a", "GIF"), (b"%PDF-", "PDF"), (b"PK\x03\x04", "ZIP"),
                            (b"\x1f\x8b", "GZIP"), (b"\x93NUMPY", "NUMPY")):
        if data.startswith(signature):
            return kind
    return "WEBP" if data.startswith(b"RIFF") and data[8:12] == b"WEBP" else "OTHER"


def indicators(data):
    result = collections.Counter()
    for match in STRINGS.finditer(data):
        result.update(categories(match.group()))
    return dict(sorted(result.items()))


def inspect_tracked(repo, revision, work):
    env = isolated_env(work)
    require(git(repo, env, "rev-parse", "HEAD").decode().strip() == revision,
            "checkout mismatch")
    source = work / "source"
    manifest = source_inventory(repo, revision, env, source)
    base = tree_identity(repo, env, BASE)
    rows = []
    for row in manifest:
        path = row["path"]
        item = source / path
        with item.open("rb") as stream:
            prefix = stream.read(8192)
        if not (b"\0" in prefix or BINARY_SUFFIX.search(path) or row["size"] > 2_000_000):
            continue
        origin = ("UNCHANGED_AT_PINNED_BASE" if base.get(path) ==
                  (row["mode"], row["git_blob"]) else "MODIFIED_OR_ADDED")
        rows.append({**row, "origin": origin, "format": magic(prefix),
                     "raw_string_indicator_counts": indicators(item.read_bytes()),
                     "format_specific_review": "NOT_ESTABLISHED"})
    return rows, {"selected_blob_count": len(rows),
                  "origin_counts": dict(collections.Counter(r["origin"] for r in rows)),
                  "format_counts": dict(collections.Counter(r["format"] for r in rows)),
                  "blobs_with_indicators": sum(bool(r["raw_string_indicator_counts"]) for r in rows),
                  "status": "BINARY_TRIAGE_ONLY"}


def inspect_wheel(path, work):
    result = {"file": path.name, "sha256": file_sha(path),
              "current_wheel_policy": "NOT_RUN", "license_verdict": "NOT_ESTABLISHED"}
    detail = {"file": path.name, "notice_members": [], "native": []}
    try:
        with zipfile.ZipFile(path) as archive:
            _, files = archive_inventory(archive)
            size = sum(m.file_size for m in files.values())
            require(len(files) <= 100_000 and size <= MAX_UNPACKED
                    and all(m.file_size <= MAX_MEMBER for m in files.values()),
                    "archive expansion limit")
            result.update(member_count=len(files), unpacked_bytes=size)
            try:
                name, version = wheel_metadata(path, native_alu=path.name.startswith("alu_attn-"))
                result.update(current_wheel_policy="PASS", name=name, version=version)
            except (OSError, ValueError, RuntimeError, zipfile.BadZipFile):
                result["current_wheel_policy"] = "REJECTED"
            detail["notice_members"] = sorted(n for n in files if ".dist-info/licenses/" in n
                or re.search(r"(?:^|/)(?:licen[cs]e|copying|notice)(?:[._-][^/]*)?$", n, re.I))
            counts = collections.Counter()
            for name, member in files.items():
                with archive.open(member) as stream:
                    data = stream.read(MAX_MEMBER + 1)
                require(len(data) == member.file_size, "member size differs")
                counts.update(indicators(data))
                if not data.startswith(b"\x7fELF"):
                    continue
                dest = work / "elf.bin"
                dest.write_bytes(data)
                try:
                    proc = subprocess.run(["/usr/bin/readelf", "-h", "-d", "-W", str(dest)],
                                          capture_output=True, timeout=30, check=False,
                                          env=isolated_env(work))
                    detail["native"].append({"member": name,
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "readelf_ok": proc.returncode == 0,
                        "needed_entry_count": len(re.findall(rb"\(NEEDED\)", proc.stdout)),
                        "rpath_entry_count": len(re.findall(rb"\((?:RPATH|RUNPATH)\)", proc.stdout))})
                finally:
                    dest.unlink(missing_ok=True)
            native = detail["native"]
            result.update(notice_member_count=len(detail["notice_members"]),
                          native_elf_count=len(native),
                          native_readelf_failure_count=sum(not r["readelf_ok"] for r in native),
                          native_needed_entry_count=sum(r["needed_entry_count"] for r in native),
                          native_rpath_entry_count=sum(r["rpath_entry_count"] for r in native),
                          raw_string_indicator_counts=dict(sorted(counts.items())),
                          status="HISTORICAL_ARCHIVE_TRIAGE_ONLY")
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, subprocess.SubprocessError):
        result["status"] = "ARCHIVE_INSPECTION_BLOCKED"
    return result, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "assets", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        require(re.fullmatch(r"[0-9a-f]{40}", args.revision)
                and os.environ.get("R2O_PRIVATE_REPOSITORY") == "true",
                "private review required")
        # Absence of the exact read-only download success marker is a
        # blocker, not an empty historical asset inventory or a pass.
        sums = None
        historical_status = "HISTORICAL_ASSET_DOWNLOAD_BLOCKED"
        if (args.assets / "DOWNLOAD_COMPLETE").is_file():
            try:
                sums = inspect_sum_manifest(args.assets / "files")
                historical_status = "HISTORICAL_ARCHIVE_TRIAGE_ONLY"
            except (OSError, ValueError):
                historical_status = "HISTORICAL_ASSET_IDENTITY_REJECTED"
        with tempfile.TemporaryDirectory(prefix="r2o-historical-review-") as temp:
            work = Path(temp)
            rows, tracked = inspect_tracked(args.repo, args.revision, work)
            results = [inspect_wheel(args.assets / "files" / name, work)
                       for name in sorted(sums or {})]
            tree = git(args.repo, isolated_env(work), "rev-parse",
                       args.revision + "^{tree}").decode().strip()
            args.output.mkdir(mode=0o700)
            summary = {"schema": 1, "revision": args.revision, "tree": tree,
                       "historical_tag": "v0.12.0", "historical_status": historical_status,
                       "archive_digests_match": sums is not None,
                       "manifest_matches": sums is not None, "tracked_binary_triage": tracked,
                       "wheels": [r[0] for r in results],
                       "release_qualification": "NOT_ESTABLISHED"}
            for name, data in (("summary.json", summary), ("private-binary-review.json",
                   {"schema": 1, "revision": args.revision, "tree": tree,
                    "tracked": rows, "historical": [r[1] for r in results]})):
                with (args.output / name).open("x") as stream:
                    json.dump(data, stream, indent=2, sort_keys=True)
                    stream.write("\n")
            print(json.dumps(summary, sort_keys=True))
    except (Exception, KeyboardInterrupt):
        parser.exit(1, "Historical artifact review blocked; no release verdict.\n")


if __name__ == "__main__":
    main()
