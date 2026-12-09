# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Identify and audit a newly built R2O candidate wheel before installation."""

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import os
import stat
import struct
import subprocess
import zipfile
from email.parser import BytesParser
from pathlib import Path

from packaging.tags import cpython_tags, parse_tag
from packaging.utils import parse_wheel_filename
from packaging.version import Version

UPSTREAM_VERSION = "0.34.1.dev0"
R2O_CANDIDATE = "0.12.1.rc1"
PROFILE = "rocm101"
LICENSES = ("LICENSE", "NOTICE", "vllm/third_party/triton_kernels/LICENSE",
            "vllm/third_party/flash_linear_attention/LICENSE")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(value, length):
    require(re.fullmatch(f"[0-9a-f]{{{length}}}", value), "invalid full digest")
    return value


def wheel_version(revision):
    return f"{UPSTREAM_VERSION}+r2o.{R2O_CANDIDATE}.{PROFILE}.g{sha(revision, 40)[:12]}"


def stream_hash(stream):
    return hashlib.file_digest(stream, "sha256")


def verify_inputs(source, revision, tree, lock_file, lock):
    """Check the selected checkout and independently approved lock bytes."""
    revision, tree, lock = sha(revision, 40), sha(tree, 40), sha(lock, 64)
    require(lock_file.is_file() and not lock_file.is_symlink(), "expected regular lock")
    with lock_file.open("rb") as stream:
        require(stream_hash(stream).hexdigest() == lock, "source lock digest mismatch")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_NO_REPLACE_OBJECTS="1", GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_NO_LAZY_FETCH="1",
               GIT_OPTIONAL_LOCKS="0")

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(source), "-c", "core.fsmonitor=false", *args],
            env=env, text=True).strip()

    require(git("rev-parse", "--show-toplevel") == str(source.resolve()),
            "source must be the checkout root")
    require(git("rev-parse", "--verify", "HEAD^{commit}") == revision,
            "source commit mismatch")
    require(git("rev-parse", "--verify", "HEAD^{tree}") == tree,
            "source tree mismatch")
    require(not git("status", "--porcelain", "--untracked-files=no"),
            "tracked build source is dirty")


def member_inventory(z):
    """Reject ambiguous, encrypted or nonregular ZIP paths before reading."""
    seen, files, directories = set(), {}, set()
    for member in z.infolist():
        path = member.filename.removesuffix("/")
        require(member.orig_filename == member.filename
                and path and not path.startswith("/") and "\\" not in path
                and all(p not in ("", ".", "..") for p in path.split("/"))
                and not any(ord(ch) < 32 or ord(ch) == 127 for ch in path),
                "unsafe wheel member")
        require(path not in seen, "duplicate or conflicting wheel member")
        seen.add(path)
        mode = stat.S_IFMT(member.external_attr >> 16)
        require(mode in (0, stat.S_IFDIR if member.is_dir() else stat.S_IFREG)
                and not member.flag_bits & 1, "non-regular or encrypted wheel member")
        if member.is_dir():
            directories.add(path)
        else:
            files[path] = member
    for path in seen:
        require(not any(str(p) in files for p in Path(path).parents),
                "wheel member has a file ancestor")
    return files, directories


def message(z, files, path, maximum):
    require(path in files and files[path].file_size <= maximum,
            "missing or oversized " + path.rsplit("/", 1)[-1])
    result = BytesParser().parsebytes(z.read(files[path]))
    require(not result.defects, "invalid wheel metadata headers")
    return result


def audit(wheel, source, revision, tree, lock):
    revision, tree, lock = sha(revision, 40), sha(tree, 40), sha(lock, 64)
    expected = wheel_version(revision)
    name, version, build, tags = parse_wheel_filename(wheel.name)
    require(name == "vllm" and version == Version(expected) and not build,
            "unexpected wheel identity")
    platforms = {t.platform for t in tags}
    require(all(re.fullmatch(r"(?:linux|manylinux(?:1|2010|2014|_\d+_\d+))_x86_64", p)
                for p in platforms), "expected Linux x86_64 native wheel")
    supported = set(cpython_tags((3, 12), abis=["cp312"], platforms=sorted(platforms)))
    require(bool(tags & supported), "wheel does not target CPython 3.12")
    require(wheel.is_file() and not wheel.is_symlink(), "expected regular wheel")
    with wheel.open("rb") as stream, zipfile.ZipFile(stream) as z:
        files, directories = member_inventory(z)
        dist = "-".join(wheel.name.split("-")[:2]) + ".dist-info"
        top = {p.split("/", 1)[0] for p in files.keys() | directories}
        require({p for p in top if p.endswith(".dist-info")} == {dist},
                "dist-info identity mismatch")
        meta = message(z, files, f"{dist}/METADATA", 4 * 1024 * 1024)
        require(meta.get_all("Name") == ["vllm"] and meta.get_all("Version") == [expected],
                "METADATA identity mismatch")
        versions = meta.get_all("Metadata-Version", [])
        require(len(versions) == 1 and re.fullmatch(r"2\.\d+", versions[0]),
                "invalid METADATA version")
        require(meta.get_all("License-Expression") == ["Apache-2.0"]
                and set(LICENSES) <= set(meta.get_all("License-File", [])),
                "METADATA license declarations missing or changed")
        wheel_meta = message(z, files, f"{dist}/WHEEL", 64 * 1024)
        require(wheel_meta.get_all("Wheel-Version") == ["1.0"]
                and wheel_meta.get_all("Root-Is-Purelib") == ["false"]
                and wheel_meta.get_all("Build") is None,
                "invalid native WHEEL metadata")
        declared = set()
        for tag in wheel_meta.get_all("Tag", []):
            parsed = parse_tag(tag)
            require(not declared.intersection(parsed), "duplicate WHEEL tag")
            declared.update(parsed)
        require(declared == tags, "WHEEL tags do not match filename")
        native = "vllm/_rocm_C.abi3.so"
        require(native in files and files[native].file_size >= 64,
                "ROCm extension missing from wheel")
        with z.open(native) as item:
            header = item.read(64)
        require(header[:7] == b"\x7fELF\x02\x01\x01"
                and struct.unpack_from("<HHI", header, 16) == (3, 62, 1),
                "ROCm extension is not a Linux x86_64 ELF shared object")
        for relative in LICENSES:
            member = f"{dist}/licenses/{relative}"
            require(member in files and files[member].file_size <= 1024 * 1024
                    and z.read(member) == (source / relative).read_bytes(),
                    f"missing or changed distribution notice: {relative}")
        record = f"{dist}/RECORD"
        require(record in files and files[record].file_size <= 16 * 1024 * 1024,
                "missing or oversized RECORD")
        rows = list(csv.reader(io.StringIO(z.read(record).decode("utf-8"), newline="")))
        require(all(len(row) == 3 for row in rows), "invalid RECORD row")
        entries = {row[0]: row[1:] for row in rows}
        require(len(entries) == len(rows) and set(entries) == set(files), "RECORD inventory mismatch")
        require(entries[record] == ["", ""], "RECORD must not hash itself")
        for path, (digest, size) in entries.items():
            if path == record:
                continue
            require(size == str(files[path].file_size), "RECORD size mismatch: " + path)
            with z.open(path) as item:
                actual = base64.urlsafe_b64encode(stream_hash(item).digest()).rstrip(b"=").decode()
            require(digest == "sha256=" + actual, "RECORD digest mismatch: " + path)
        stream.seek(0)
        wheel_hash = stream_hash(stream).hexdigest()
    return {"schema": 1, "revision": revision, "tree": tree, "lock_sha256": lock,
            "version": expected, "r2o_candidate": R2O_CANDIDATE,
            "wheel": wheel.name, "wheel_sha256": wheel_hash,
            "profile": PROFILE, "tags": sorted(str(t) for t in tags),
            "native_format": "ELF64-x86_64-shared", "status": "WHEEL_AUDIT_PASS"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    version = sub.add_parser("version")
    version.add_argument("revision")
    check = sub.add_parser("audit")
    check.add_argument("--wheel", type=Path, required=True)
    check.add_argument("--source", type=Path, required=True)
    check.add_argument("--revision", required=True)
    check.add_argument("--tree", required=True)
    check.add_argument("--lock", type=Path, required=True)
    check.add_argument("--lock-sha256", required=True)
    check.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "version":
            print(wheel_version(args.revision))
        else:
            verify_inputs(args.source, args.revision, args.tree, args.lock, args.lock_sha256)
            result = audit(args.wheel, args.source, args.revision, args.tree, args.lock_sha256)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2)
                stream.write("\n")
            print("WHEEL_AUDIT_PASS")
    except (ValueError, OSError, zipfile.BadZipFile, KeyError,
            subprocess.CalledProcessError) as exc:
        parser.exit(1, f"R2O candidate wheel rejected: {exc}\n")


if __name__ == "__main__":
    main()
