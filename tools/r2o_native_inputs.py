# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inventory exact offline native source inputs without downloading or building.

A source-input plan is research evidence only. Cargo registry checksums are
expected archive digests, not observations of downloaded bytes. Git pins are
expected commits, not proof of acquired source or license review.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import tomllib
from pathlib import Path

REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"
GIT_PINS = {
    "llm-multimodal": ("1.14.0", "https://github.com/smg-project/llm-multimodal",
                       "rev=1b6197354e498b1dfb6e2647b2c68e4d11eaf5b5", "1b6197354e498b1dfb6e2647b2c68e4d11eaf5b5"),
    "oss-harmony": ("0.0.11", "https://github.com/oss-harmony/harmony",
                    "tag=v0.0.11", "76e849426cc092f84509e31a17027755f67d662a"),
    "zeromq": ("0.6.0", "https://github.com/zeromq/zmq.rs",
               "rev=67dcba97559ebe8e8206dab753710d8b9cb07591", "67dcba97559ebe8e8206dab753710d8b9cb07591"),
}
TRITON_PREFIX = "vllm/third_party/triton_kernels"
TRITON_REVISION = "669b31acc1dd1b3fd93286afd5db67f65d9f7557"
TRITON_LICENSE = "1d0238e86b1b43e123c9eb136eb0b2c0e1658d63"
NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}")
VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?")
PY_PATH = re.compile(r"(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.py")
SHA = re.compile(r"[0-9a-f]{64}")
GIT_SHA = re.compile(r"[0-9a-f]{40}")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def parse_lock(raw):
    require(0 < len(raw) <= 4 * 1024**2, "invalid Cargo lock size")
    lock = tomllib.loads(raw.decode("utf-8"))
    require(lock.get("version") == 4 and set(lock) == {"version", "package"}, "unsupported Cargo lock format")
    packages = lock["package"]
    require(isinstance(packages, list) and 0 < len(packages) <= 4096, "invalid Cargo package count")
    registry, git, workspace, seen = [], [], [], set()
    for row in packages:
        name, version, source = row["name"], row["version"], row.get("source")
        require(isinstance(name, str) and NAME.fullmatch(name) and isinstance(version, str)
                and len(version) <= 128 and VERSION.fullmatch(version), "invalid Cargo package identity")
        require(source is None or isinstance(source, str), "invalid Cargo source")
        identity = (name, version, source)
        require(identity not in seen, "duplicate Cargo package identity")
        seen.add(identity)
        entry = {"name": name, "version": version}
        if source == REGISTRY:
            checksum = row.get("checksum")
            require(isinstance(checksum, str) and SHA.fullmatch(checksum), "registry checksum required")
            registry.append({**entry, "sha256": checksum,
                             "url": f"https://static.crates.io/crates/{name}/{name}-{version}.crate"})
        elif source is None:
            require(name.startswith("vllm-") and "checksum" not in row, "unexpected workspace package")
            workspace.append(entry)
        else:
            require(name in GIT_PINS and "checksum" not in row, "unreviewed Cargo source")
            expected_version, url, selector, commit = GIT_PINS[name]
            require(version == expected_version and source == f"git+{url}?{selector}#{commit}",
                    "Cargo Git source differs from reviewed pin")
            git.append({**entry, "url": url, "commit": commit, "selector": selector})
    require(len(git) == len(GIT_PINS) and {r["name"] for r in git} == set(GIT_PINS),
            "reviewed Cargo Git input set differs")
    return {"registry": registry, "git": git, "workspace": workspace}


def toolchain(raw):
    require(0 < len(raw) <= 16384, "invalid toolchain file size")
    data = tomllib.loads(raw.decode("utf-8"))
    require(set(data) == {"toolchain"} and set(data["toolchain"]) == {"channel"},
            "unreviewed toolchain configuration")
    channel = data["toolchain"]["channel"]
    require(isinstance(channel, str) and re.fullmatch(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?", channel),
            "floating Rust toolchain channel")
    return {"channel": channel, "exact_patch_pinned": channel.count(".") == 2,
            "toolchain_archive_bytes_verified": False}


def vendor_inventory(raw, entries):
    require(0 < len(raw) <= 65536, "invalid Triton manifest size")
    manifest = json.loads(raw)
    require(manifest["schema"] == 1 and manifest["repository"] == "https://github.com/ROCm/triton"
            and manifest["source_directory"] == "python/triton_kernels/triton_kernels"
            and manifest["revision"] == TRITON_REVISION and manifest["license_blob"] == TRITON_LICENSE,
            "Triton vendor provenance differs")
    expected = {"LICENSE": ("100644", TRITON_LICENSE)}
    for row in manifest["files"]:
        path, mode, blob = row["path"], row["mode"], row["git_blob"]
        require(isinstance(path, str) and PY_PATH.fullmatch(path) and path not in expected
                and mode in ("100644", "100755") and isinstance(blob, str) and GIT_SHA.fullmatch(blob),
                "invalid Triton vendor identity")
        expected[path] = (mode, blob)
    require(len(manifest["files"]) == 47 and len(expected) == 48 and entries == expected,
            "Triton committed source differs from reviewed manifest")
    return {"revision": TRITON_REVISION, "source_directory": TRITON_PREFIX,
            "python_file_count": 47, "license_blob": TRITON_LICENSE,
            "committed_inventory_matches": True, "manifest_sha256": sha(raw)}


def git_read(source, *args):
    return subprocess.check_output(["git", "-C", str(source), *args], timeout=30,
                                   stderr=subprocess.DEVNULL)


def make_plan(source, revision):
    require(isinstance(revision, str) and GIT_SHA.fullmatch(revision), "invalid source revision")
    require(git_read(source, "rev-parse", "HEAD").decode().strip() == revision,
            "source HEAD differs from reviewed revision")
    tree = git_read(source, "rev-parse", revision + "^{tree}").decode().strip()
    require(GIT_SHA.fullmatch(tree), "invalid source tree")
    def read(path):
        return git_read(source, "show", revision + ":" + path)
    raw = read("rust/Cargo.lock")
    inputs = parse_lock(raw)
    triton = {}
    for item in git_read(source, "ls-tree", "-r", "-z", revision, "--", TRITON_PREFIX).split(b"\0"):
        if not item:
            continue
        fields, path = item.decode("utf-8").split("\t", 1)
        mode, kind, blob = fields.split(" ")
        require(kind == "blob" and path.startswith(TRITON_PREFIX + "/"), "invalid vendor tree entry")
        key = path.removeprefix(TRITON_PREFIX + "/")
        require(key not in triton, "duplicate vendor tree entry")
        triton[key] = (mode, blob)
    return {"schema": 1, "status": "NATIVE_SOURCE_INPUT_INVENTORY_NOT_APPROVED", "approval": "NOT_APPROVED",
            "revision": revision, "tree": tree, "architecture": "gfx1030", "cargo_lock_sha256": sha(raw),
            "cargo_source_inputs": inputs, "registry_count": len(inputs["registry"]),
            "git_count": len(inputs["git"]), "workspace_count": len(inputs["workspace"]),
            "rust_toolchain": toolchain(read("rust-toolchain.toml")),
            "triton_vendor": vendor_inventory(read("docs/R2O_TRITON_VENDOR.json"), triton),
            "registry_archives_downloaded": False, "git_sources_acquired": False,
            "cargo_vendor_verified": False, "license_and_advisory_review_complete": False,
            "full_vllm_native_build_performed": False, "native_abi_qualified": False, "gpu_qualified": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    result = make_plan(args.source, args.revision)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({k: result[k] for k in ("status", "revision", "tree", "registry_count", "git_count",
                                            "workspace_count", "rust_toolchain", "triton_vendor")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
