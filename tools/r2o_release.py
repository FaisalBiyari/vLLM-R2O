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
import stat
import zipfile
from email.parser import BytesParser
from pathlib import Path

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


def audit(wheel, source, revision, tree, lock):
    revision, tree, lock = sha(revision, 40), sha(tree, 40), sha(lock, 64)
    expected = wheel_version(revision)
    name, version, _, tags = parse_wheel_filename(wheel.name)
    require(name == "vllm" and version == Version(expected), "unexpected wheel identity")
    require(all(t.platform.endswith("x86_64") and "linux" in t.platform
                for t in tags), "expected Linux x86_64 native wheel")
    require(any(t.interpreter == "cp312" or
                (t.interpreter.startswith("cp3") and t.interpreter[3:].isdigit()
                 and int(t.interpreter[3:]) <= 12 and t.abi == "abi3")
                for t in tags), "wheel does not target CPython 3.12")
    require(wheel.is_file() and not wheel.is_symlink(), "expected regular wheel")
    with wheel.open("rb") as stream, zipfile.ZipFile(stream) as z:
        members = z.infolist()
        paths = [m.filename for m in members]
        require(len(paths) == len(set(paths)), "duplicate wheel member")
        files = {}
        for m in members:
            path = m.filename.removesuffix("/")
            require(path and not path.startswith("/") and "\\" not in path
                    and all(p not in ("", ".", "..") for p in path.split("/")),
                    "unsafe wheel member")
            mode = stat.S_IFMT(m.external_attr >> 16)
            require(mode in (0, stat.S_IFDIR if m.is_dir() else stat.S_IFREG),
                    "non-regular wheel member")
            if not m.is_dir():
                files[path] = m
        metadata = [p for p in files if re.fullmatch(r"[^/]+\.dist-info/METADATA", p)]
        require(len(metadata) == 1, "expected one METADATA")
        dist = metadata[0].rsplit("/", 1)[0]
        require(files[metadata[0]].file_size <= 4 * 1024 * 1024, "oversized metadata")
        meta = BytesParser().parsebytes(z.read(metadata[0]))
        require(meta.get_all("Name") == ["vllm"] and meta.get_all("Version") == [expected],
                "METADATA identity mismatch")
        require("vllm/_rocm_C.abi3.so" in files, "ROCm extension missing from wheel")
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
            "profile": PROFILE, "status": "WHEEL_AUDIT_PASS"}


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
    check.add_argument("--lock-sha256", required=True)
    check.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "version":
            print(wheel_version(args.revision))
        else:
            result = audit(args.wheel, args.source, args.revision, args.tree, args.lock_sha256)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2)
                stream.write("\n")
            print("WHEEL_AUDIT_PASS")
    except (ValueError, OSError, zipfile.BadZipFile, KeyError) as exc:
        parser.exit(1, f"R2O candidate wheel rejected: {exc}\n")


if __name__ == "__main__":
    main()
