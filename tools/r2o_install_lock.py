# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate and stage R2O wheel locks without importing third-party code."""

import argparse
import base64
import csv
import hashlib
import io
import itertools
import json
import re
import shutil
import stat
import struct
import subprocess
import sys
import zipfile
from email.parser import BytesParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

PROFILE = "linux-x86_64-cp312-gfx1030-rocm101"
PINS = {
    "rocm": "10.1.0",
    "torch": "2.13.0+rocm10.1.0",
    "torchvision": "0.28.0+rocm10.1.0",
    "torchaudio": "2.11.0+rocm10.1.0",
    "triton": "3.8.0+git669b31ac.rocm10.0.0",
    "wheel": "0.48.0",
    "pybind11": "3.0.4",
}
# Explicit closure members from the actual publisher metadata. Keep the
# primary pins separate for historical inventory/comparison tooling.
SDK_PINS = {
    "rocm-sdk-core": "10.1.0",
    "rocm-sdk-libraries": "10.1.0",
    "rocm-sdk-devel": "10.1.0",
    "rocm-sdk-device-gfx1030": "10.1.0",
    "amd-torch-device-gfx1030": PINS["torch"],
    "amd-torchvision-device-gfx1030": PINS["torchvision"],
}
ALL_PINS = {**PINS, **SDK_PINS}
REQUIRED = set(ALL_PINS) | {
    "pip", "packaging", "cmake", "ninja", "setuptools",
    "setuptools-scm", "setuptools-rust", "jinja2", "cython", "rocm-bootstrap",
}
TORCH_TRITON_REQUIRED = "3.8.0+git669b31ac.rocm10.1.0"
FORBIDDEN = {"vllm", "alu-attn", "orjson", "meteorjson-orjson"}
SHA = re.compile(r"[0-9a-f]{64}")
WHEEL = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+!-]*\.whl")
VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+!-]*")
NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def digest(value):
    require(isinstance(value, str) and SHA.fullmatch(value), "expected lowercase SHA-256")
    return value


def filename(value):
    require(isinstance(value, str) and WHEEL.fullmatch(value), "invalid wheel basename")
    return value


def https_wheel(value):
    require(isinstance(value, str) and all(32 < ord(c) < 127 for c in value)
            and "\\" not in value, "wheel URL contains whitespace or invalid characters")
    parts = urlsplit(value)
    require(parts.scheme == "https" and parts.hostname and not parts.username
            and not parts.password and not parts.fragment and not parts.query,
            "wheel URL must be HTTPS without credentials, query or fragment")
    return filename(unquote(parts.path.rsplit("/", 1)[-1]))


def regular(path):
    require(stat.S_ISREG(path.lstat().st_mode), f"not a regular file: {path}")


def expand_tags(value):
    parts = value.split("-")
    require(len(parts) == 3, "invalid wheel tag")
    groups = [part.split(".") for part in parts]
    require(all(len(group) == len(set(group))
                and all(re.fullmatch(r"[a-z0-9_]+", token) for token in group)
                for group in groups), "invalid wheel tag")
    require(len(groups[0]) * len(groups[1]) * len(groups[2]) <= 4096,
            "too many compressed wheel tags")
    return set(itertools.product(*groups))


def target_tag(tag):
    """Check CPython 3.12/Linux x86_64 profile, independent of host Python.

    Actual glibc compatibility and Requires-Python are additionally checked
    by the locked installer/pip on the target interpreter.
    """
    python, abi, platform = tag
    native_platform = re.fullmatch(
        r"(?:linux|manylinux(?:1|2010|2014|_\d+_\d+))_x86_64", platform)
    if platform != "any" and not native_platform:
        return False
    if abi == "none":
        return python == "cp312" or python in {"py3", *(f"py3{i}" for i in range(13))}
    if not native_platform:
        return False
    if abi == "cp312":
        return python == "cp312"
    return abi == "abi3" and python in {f"cp3{i}" for i in range(2, 13)}


def wheel_filename_identity(value):
    fields = filename(value).removesuffix(".whl").split("-")
    require(len(fields) in (5, 6), "invalid wheel filename fields")
    distribution, version = fields[:2]
    name = canonical(distribution)
    require(NAME.fullmatch(name) and VERSION.fullmatch(version),
            "invalid wheel filename identity")
    build = fields[2] if len(fields) == 6 else None
    require(build is None or re.fullmatch(r"[0-9][A-Za-z0-9_]*", build),
            "invalid wheel build tag")
    tags = expand_tags("-".join(fields[-3:]))
    require(any(target_tag(tag) for tag in tags),
            "wheel does not support CPython 3.12 Linux x86_64")
    return name, version, build, tags


def archive_inventory(archive):
    seen, files = set(), {}
    for member in archive.infolist():
        name = member.filename.removesuffix("/")
        require(member.orig_filename == member.filename
                and name and not name.startswith("/") and "\\" not in name
                and all(part not in ("", ".", "..") for part in name.split("/"))
                and not any(ord(ch) < 32 or ord(ch) == 127 for ch in name),
                "unsafe wheel archive member")
        require(name not in seen, "duplicate or conflicting wheel archive member")
        seen.add(name)
        mode = stat.S_IFMT(member.external_attr >> 16)
        require(mode in (0, stat.S_IFDIR if member.is_dir() else stat.S_IFREG)
                and not member.flag_bits & 1, "non-regular or encrypted wheel member")
        if not member.is_dir():
            files[name] = member
    for name in seen:
        require(not any(str(parent) in files for parent in Path(name).parents),
                "wheel member has a file ancestor")
    return seen, files


def header_message(archive, files, name, limit):
    require(name in files and files[name].file_size <= limit,
            "missing or oversized " + name.rsplit("/", 1)[-1])
    message = BytesParser().parsebytes(archive.read(files[name]))
    require(not message.defects, "malformed wheel metadata")
    return message


def verify_record(archive, files, dist):
    record = dist + "/RECORD"
    require(record in files and files[record].file_size <= 64 * 1024 * 1024,
            "missing or oversized RECORD")
    rows = list(csv.reader(io.StringIO(archive.read(record).decode("utf-8"), newline="")))
    require(all(len(row) == 3 for row in rows), "invalid RECORD row")
    entries = {row[0]: row[1:] for row in rows}
    # Optional wheel signature members are excluded by the wheel specification.
    expected = set(files) - {dist + "/RECORD.jws", dist + "/RECORD.p7s"}
    require(len(rows) == len(entries) and set(entries) == expected,
            "RECORD inventory mismatch")
    require(entries[record] == ["", ""], "RECORD must not hash itself")
    for name, (digest_value, size) in entries.items():
        if name == record:
            continue
        require(size == str(files[name].file_size), "RECORD size mismatch: " + name)
        algorithm, sep, encoded = digest_value.partition("=")
        require(sep and algorithm in {"sha256", "sha384", "sha512"},
                "unsupported RECORD digest algorithm")
        with archive.open(files[name]) as stream:
            actual = base64.urlsafe_b64encode(
                hashlib.file_digest(stream, algorithm).digest()).rstrip(b"=").decode()
        require(encoded == actual, "RECORD digest mismatch: " + name)


def wheel_metadata(path, native_alu=False):
    regular(path)
    name, version, build, tags = wheel_filename_identity(path.name)
    with zipfile.ZipFile(path) as archive:
        seen, files = archive_inventory(archive)
        top = {n.split("/", 1)[0] for n in seen}
        infos = {n for n in top if n.endswith(".dist-info")}
        require(len(infos) == 1, "wheel must have one top-level dist-info")
        dist = infos.pop()
        fields = dist.removesuffix(".dist-info").split("-")
        require(len(fields) == 2 and canonical(fields[0]) == name
                and fields[1].lower() == version.lower(), "dist-info identity mismatch")
        meta = header_message(archive, files, dist + "/METADATA", 4 * 1024 * 1024)
        require(len(meta.get_all("Name", [])) == 1
                and len(meta.get_all("Version", [])) == 1, "invalid wheel metadata")
        require(canonical(meta["Name"]) == name
                and meta["Version"].lower() == version.lower(),
                "wheel filename/metadata mismatch")
        versions = meta.get_all("Metadata-Version", [])
        require(len(versions) == 1 and re.fullmatch(r"[12]\.\d+", versions[0]),
                "invalid METADATA version")
        wheel = header_message(archive, files, dist + "/WHEEL", 64 * 1024)
        pure = wheel.get_all("Root-Is-Purelib")
        require(wheel.get_all("Wheel-Version") == ["1.0"]
                and pure in (["true"], ["false"])
                and wheel.get_all("Build") == ([build] if build else None),
                "invalid WHEEL metadata")
        declared = set()
        for value in wheel.get_all("Tag", []):
            parsed = expand_tags(value)
            require(not declared.intersection(parsed), "duplicate WHEEL tag")
            declared.update(parsed)
        require(declared == tags, "WHEEL tags do not match filename")
        if native_alu:
            require(name == "alu-attn", "expected an alu_attn wheel")
            require(pure == ["false"] and any(target_tag(t) and t[2] != "any" for t in tags),
                    "ALU companion must be a native Linux wheel")
            modules = [n for n in files if re.fullmatch(r"alu_attn/_C(?:\.[^/]+)?\.so", n)]
            require(len(modules) == 1 and files[modules[0]].file_size >= 64,
                    "ALU native extension missing or ambiguous")
            with archive.open(files[modules[0]]) as stream:
                header = stream.read(64)
            require(header[:7] == b"\x7fELF\x02\x01\x01"
                    and struct.unpack_from("<HHI", header, 16) == (3, 62, 1),
                    "ALU extension is not a Linux x86_64 ELF shared object")
        verify_record(archive, files, dist)
    return name, meta["Version"]

def validate_lock(data):
    require(isinstance(data, dict) and set(data) <= {
        "schema", "profile", "wheels", "torch_triton_exception",
    }, "unknown lock fields")
    require(type(data.get("schema")) is int and data["schema"] == 1, "unsupported lock schema")
    require(data.get("profile") == PROFILE, "wrong dependency profile")
    wheels = data.get("wheels")
    require(isinstance(wheels, list) and 0 < len(wheels) <= 1024, "invalid wheel list")
    names, files = {}, set()
    for row in wheels:
        require(isinstance(row, dict) and {"name", "version", "file", "sha256"} <= set(row)
                and set(row) <= {"name", "version", "file", "sha256", "url"},
                "invalid wheel entry")
        name, ver, file = row["name"], row["version"], filename(row["file"])
        require(isinstance(name, str) and NAME.fullmatch(name), "noncanonical package name")
        require(isinstance(ver, str) and VERSION.fullmatch(ver), "invalid package version")
        require(name not in names and file not in files and name not in FORBIDDEN,
                f"duplicate or forbidden wheel: {name}")
        require(not any(name.startswith(prefix) for prefix in (
                    "rocm-sdk-device-", "amd-torch-device-", "amd-torchvision-device-"))
                or name in SDK_PINS, "foreign or unqualified device package: " + name)
        wheel_name, wheel_version, _, _ = wheel_filename_identity(file)
        require(wheel_name == name and wheel_version.lower() == ver.lower(),
                "locked filename/identity mismatch")
        digest(row["sha256"])
        if "url" in row:
            require(isinstance(row["url"], str) and https_wheel(row["url"]) == file,
                    "URL must name the exact wheel")
        names[name] = ver
        files.add(file)
    require(REQUIRED <= names.keys(), "missing required packages: " + ", ".join(sorted(REQUIRED - names.keys())))
    for name, ver in ALL_PINS.items():
        require(names[name] == ver, f"profile requires {name}=={ver}")
    exc = data.get("torch_triton_exception")
    if exc is not None:
        require(isinstance(exc, dict) and set(exc) == {"requirement", "reason"},
                "invalid torch/Triton exception")
        # The only observed mismatch is the exact ROCm 10.1 compiler
        # required by Torch 2.13.0. Do not allow broad specifiers, markers,
        # extras, direct URLs or a different historical mismatch.
        require(isinstance(exc["requirement"], str) and re.fullmatch(
            r"(?i)triton[ \t]*==[ \t]*" + re.escape(TORCH_TRITON_REQUIRED),
            exc["requirement"]
        ), "exception must name the observed exact Triton requirement")
        require(isinstance(exc["reason"], str) and 12 <= len(exc["reason"]) <= 2000,
                "exception requires a qualification rationale")
    return data


def read_lock(path, expected):
    regular(path)
    require(path.stat().st_size <= 2 * 1024 * 1024, "lock too large")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest(expected), "lock SHA-256 mismatch")
    return validate_lock(json.loads(raw, object_pairs_hook=unique_object))


def fetch(url, dest):
    require(https_wheel(url) == dest.name, "download filename mismatch")
    # -q must be first: do not read ~/.curlrc. No credentials are forwarded.
    subprocess.run([
        "curl", "-q", "--globoff", "--proto", "=https", "--proto-redir", "=https",
        "--tlsv1.2", "--fail", "--silent", "--show-error", "--location",
        "--max-redirs", "5", "--connect-timeout", "30", "--retry", "2",
        "--output", str(dest), "--", url,
    ], check=True)


def stage_one(row, source, dest):
    # The destination is private, newly created by the installer. Copy first,
    # verify the bytes pip will actually consume, and never install originals.
    if source.exists() or source.is_symlink():
        regular(source)
        shutil.copyfile(source, dest)
    elif "url" in row:
        fetch(row["url"], dest)
    else:
        raise ValueError(f"locked wheel unavailable: {row['file']}")
    require(sha256(dest) == row["sha256"], f"wheel SHA-256 mismatch: {dest.name}")
    require(wheel_metadata(dest) == (row["name"], row["version"]),
            f"wheel metadata mismatch: {dest.name}")


def stage(lock, wheelhouse, destination):
    destination.mkdir(mode=0o700)
    lines = []
    for row in lock["wheels"]:
        file = row["file"]
        dest = destination / file
        stage_one(row, wheelhouse / file, dest)
        lines.append(f"{dest.resolve().as_uri()} --hash=sha256:{row['sha256']}")
    (destination / "requirements.lock").write_text("\n".join(lines) + "\n")
    # Retain the approved policy; no interpretation of wheel URLs by pip.
    (destination / "policy.json").write_text(json.dumps(lock, indent=2) + "\n")


def stage_alu(source, expected, destination):
    destination.mkdir(mode=0o700)
    if source.startswith("https://"):
        dest = destination / https_wheel(source)
        fetch(source, dest)
    else:
        require("://" not in source, "ALU download requires HTTPS")
        path = Path(source)
        regular(path)
        dest = destination / filename(path.name)
        shutil.copyfile(path, dest)
    require(sha256(dest) == digest(expected), "ALU wheel SHA-256 mismatch")
    wheel_metadata(dest, native_alu=True)
    print(dest.resolve())


def create_lock(wheelhouse, output, urls=None, exception=None):
    """Inventory independently trusted wheels; this does not establish trust."""
    urls = {} if urls is None else dict(urls)
    rows = []
    for path in sorted(wheelhouse.glob("*.whl")):
        regular(path)
        filename(path.name)
        name, ver = wheel_metadata(path)
        row = {"name": name, "version": ver, "file": path.name,
               "sha256": sha256(path)}
        if path.name in urls:
            row["url"] = urls.pop(path.name)
        rows.append(row)
    require(not urls, "URL map contains files absent from the reviewed wheelhouse")
    policy = {"schema": 1, "profile": PROFILE, "wheels": rows}
    if exception is not None:
        policy["torch_triton_exception"] = exception
    lock = validate_lock(policy)
    with output.open("x") as stream:
        stream.write(json.dumps(lock, indent=2) + "\n")
    print(f"{sha256(output)}  {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("create")
    make.add_argument("wheelhouse", type=Path)
    make.add_argument("output", type=Path)
    make.add_argument("--urls", type=Path, help="reviewed JSON mapping from wheel basename to exact HTTPS URL")
    make.add_argument("--torch-triton-exception", type=Path,
                      help="independently reviewed JSON requirement/rationale; no implicit waiver")
    prepare = sub.add_parser("stage")
    prepare.add_argument("lock", type=Path)
    prepare.add_argument("sha256")
    prepare.add_argument("wheelhouse", type=Path)
    prepare.add_argument("destination", type=Path)
    alu = sub.add_parser("alu")
    alu.add_argument("source")
    alu.add_argument("sha256")
    alu.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "create":
            urls = None
            if args.urls is not None:
                regular(args.urls)
                require(args.urls.stat().st_size <= 2 * 1024 * 1024, "URL map too large")
                urls = json.loads(args.urls.read_text(), object_pairs_hook=unique_object)
                require(isinstance(urls, dict), "URL map must be a JSON object")
            exception = None
            if args.torch_triton_exception is not None:
                regular(args.torch_triton_exception)
                require(args.torch_triton_exception.stat().st_size <= 16 * 1024,
                        "torch/Triton exception file too large")
                exception = json.loads(args.torch_triton_exception.read_text(),
                                       object_pairs_hook=unique_object)
                require(isinstance(exception, dict), "exception must be an object")
            create_lock(args.wheelhouse, args.output, urls, exception)
        elif args.command == "stage":
            stage(read_lock(args.lock, args.sha256), args.wheelhouse, args.destination)
        else:
            stage_alu(args.source, args.sha256, args.destination)
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile,
            subprocess.CalledProcessError) as exc:
        parser.exit(1, f"R2O lock: {exc}\n")


if __name__ == "__main__":
    main()
