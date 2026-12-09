# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate and stage R2O wheel locks without importing third-party code."""

import argparse
import hashlib
import json
import re
import shutil
import stat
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
REQUIRED = set(PINS) | {
    "pip", "packaging", "cmake", "ninja", "setuptools",
    "setuptools-scm", "setuptools-rust", "jinja2", "cython",
    "rocm-sdk-device-gfx1030",
}
FORBIDDEN = {"vllm", "alu-attn"}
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


def wheel_metadata(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "duplicate wheel archive members")
        for name in names:
            require(not name.startswith("/") and "\\" not in name
                    and ".." not in name.split("/"), "unsafe wheel archive member")
        metadata = [n for n in names if re.fullmatch(r"[^/]+\.dist-info/METADATA", n)]
        require(len(metadata) == 1, "wheel must have one top-level METADATA")
        info = archive.getinfo(metadata[0])
        require(info.file_size <= 4 * 1024 * 1024, "wheel metadata too large")
        message = BytesParser().parsebytes(archive.read(info))
    require(len(message.get_all("Name", [])) == 1
            and len(message.get_all("Version", [])) == 1, "invalid wheel metadata")
    name, version = canonical(message["Name"]), message["Version"]
    require(NAME.fullmatch(name) and VERSION.fullmatch(version), "invalid package identity")
    # pip also validates the wheel tags and filename on install.
    fields = path.name.split("-")
    require(len(fields) >= 5 and canonical(fields[0]) == name
            and fields[1].lower() == version.lower(), "wheel filename/metadata mismatch")
    return name, version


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
        digest(row["sha256"])
        if "url" in row:
            require(isinstance(row["url"], str) and https_wheel(row["url"]) == file,
                    "URL must name the exact wheel")
        names[name] = ver
        files.add(file)
    require(REQUIRED <= names.keys(), "missing required packages: " + ", ".join(sorted(REQUIRED - names.keys())))
    for name, ver in PINS.items():
        require(names[name] == ver, f"profile requires {name}=={ver}")
    exc = data.get("torch_triton_exception")
    if exc is not None:
        require(isinstance(exc, dict) and set(exc) == {"requirement", "reason"},
                "invalid torch/Triton exception")
        require(isinstance(exc["requirement"], str) and re.match(
            r"(?i)^triton\s*(?:[<>=!~;(]|$)", exc["requirement"]
        ) and "\n" not in exc["requirement"], "exception must name an exact Triton requirement")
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
    name, _ = wheel_metadata(dest)
    require(name == "alu-attn", "expected an alu_attn wheel")
    print(dest.resolve())


def create_lock(wheelhouse, output, urls=None):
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
    lock = validate_lock({"schema": 1, "profile": PROFILE, "wheels": rows})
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
            create_lock(args.wheelhouse, args.output, urls)
        elif args.command == "stage":
            stage(read_lock(args.lock, args.sha256), args.wheelhouse, args.destination)
        else:
            stage_alu(args.source, args.sha256, args.destination)
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile,
            subprocess.CalledProcessError) as exc:
        parser.exit(1, f"R2O lock: {exc}\n")


if __name__ == "__main__":
    main()
