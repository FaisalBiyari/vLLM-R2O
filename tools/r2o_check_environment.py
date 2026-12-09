# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the installed lock and dependency closure, including requested extras."""

import argparse
import hashlib
import importlib.util
import json
import platform
import re
import sys
import zipfile
from email.parser import BytesParser
from importlib import metadata
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

BUILD_REQUIREMENTS = (
    "cmake>=3.26.1,<4", "packaging>=24.2", "setuptools>=78.1.1,<80",
    "setuptools-scm>=8", "setuptools-rust>=1.9", "jinja2", "ninja",
    "wheel==0.48.0", "pybind11==3.0.4", "cython",
    "rocm[libraries,devel,device-gfx1030]==10.1.0",
    "torch[device-gfx1030]==2.13.0+rocm10.1.0",
    "torchvision[device-gfx1030]==0.28.0+rocm10.1.0",
    "torchaudio==2.11.0+rocm10.1.0",
    "triton==3.8.0+git669b31ac.rocm10.0.0",
)


def source_requirements(path, root, seen=None):
    if seen is None:
        seen = set()
    path = path.resolve()
    if not path.is_relative_to(root.resolve()) or path in seen:
        raise ValueError(f"invalid requirements include: {path}")
    seen.add(path)
    for line in path.read_text().splitlines():
        line = re.split(r"\s+#", line.strip(), maxsplit=1)[0]
        if not line or line.startswith("#"):
            continue
        if line.startswith("-r "):
            yield from source_requirements(path.parent / line[3:].strip(), root, seen)
        elif line.startswith("-"):
            raise ValueError(f"unexpected requirements directive: {line}")
        else:
            yield line
    seen.remove(path)


def check(policy, distributions, roots, added=()):
    """Validate exact versions, then recursively validate metadata and extras.

    The only exception is a single exact, operator-reviewed torch -> triton
    requirement. It does not change installed metadata or waive any other error.
    """
    expected = {row["name"]: row["version"] for row in policy["wheels"]}
    installed = {}
    errors = []
    for dist in distributions:
        name = canonicalize_name(dist.metadata["Name"])
        if name in installed:
            errors.append(f"duplicate installed distribution: {name}")
        installed[name] = dist
        python_requires = dist.metadata.get_all("Requires-Python", [])
        if len(python_requires) > 1 or (python_requires and not SpecifierSet(
                python_requires[0]).contains(platform.python_version(), prereleases=True)):
            errors.append(f"{name}: incompatible or ambiguous Requires-Python")
    for name, version in expected.items():
        if name not in installed or installed[name].version != version:
            errors.append(f"locked package missing or changed: {name}=={version}")
    for name in added:
        if name not in installed:
            errors.append(f"missing newly installed distribution: {name}")
    for name in sorted(installed.keys() - expected.keys() - set(added)):
        errors.append(f"unapproved installed distribution: {name}")

    exception = policy.get("torch_triton_exception")
    used_exception = False
    checked = set()

    def visit(raw, owner, extra=""):
        nonlocal used_exception
        req = Requirement(raw)
        if req.marker and not req.marker.evaluate({"extra": extra}):
            return
        name = canonicalize_name(req.name)
        if req.url:
            errors.append(f"{owner}: direct URL dependency not allowed: {raw}")
            return
        dist = installed.get(name)
        if dist is None:
            errors.append(f"{owner}: missing {raw}")
            return
        if not req.specifier.contains(dist.version, prereleases=True):
            if (exception and owner == "torch" and name == "triton"
                    and raw == exception["requirement"]
                    and dist.version == expected.get("triton")):
                used_exception = True
            else:
                errors.append(f"{owner}: requires {raw}, found {dist.version}")
                return
        advertised = {
            canonicalize_name(e) for e in dist.metadata.get_all("Provides-Extra", [])
        }
        extras = {canonicalize_name(e) for e in req.extras}
        if not extras <= advertised:
            errors.append(f"{owner}: missing extras on {name}: {sorted(extras - advertised)}")
        for selected in {"", *extras}:
            walk(name, selected)

    def walk(name, extra):
        key = (name, extra)
        if key in checked:
            return
        checked.add(key)
        for raw in installed[name].requires or []:
            visit(raw, name, extra)

    for name in installed:
        walk(name, "")
    for raw in roots:
        visit(raw, "R2O profile")
    if exception and not used_exception:
        errors.append("unused torch/Triton exception: remove stale waiver")
    if errors:
        raise ValueError("\n".join(sorted(set(errors))))
    if used_exception:
        print("EXPLICIT torch/Triton compatibility exception:", exception["requirement"])
        print("Rationale:", exception["reason"])
    print(f"Dependency closure verified: {len(installed)} distributions")


def exact_sha(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("expected regular artifact")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lock_tool():
    # Isolated Python (-I) deliberately omits the script directory.
    spec = importlib.util.spec_from_file_location(
        "r2o_install_lock", Path(__file__).with_name("r2o_install_lock.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def wheelhouse_distributions(policy, wheelhouse):
    """Inspect only approved archive bytes; never import a candidate package."""
    validator = lock_tool()
    result = []
    for row in policy["wheels"]:
        path = wheelhouse / row["file"]
        if exact_sha(path) != row["sha256"]:
            raise ValueError("wheelhouse digest mismatch: " + row["file"])
        if validator.wheel_metadata(path) != (row["name"], row["version"]):
            raise ValueError("wheelhouse identity mismatch: " + row["file"])
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist()
                     if re.fullmatch(r"[^/]+\.dist-info/METADATA", n)]
            if len(names) != 1:
                raise ValueError("ambiguous wheelhouse metadata")
            msg = BytesParser().parsebytes(archive.read(names[0]))
        result.append(SimpleNamespace(metadata=msg, version=msg["Version"],
                                      requires=msg.get_all("Requires-Dist", [])))
    return result


def artifact_row(path, digest, expected_name, expected_version=None):
    if not re.fullmatch(r"[0-9a-f]{64}", digest) or exact_sha(path) != digest:
        raise ValueError("approved artifact digest mismatch")
    name, version, _, _ = parse_wheel_filename(path.name)
    if name != expected_name or (expected_version is not None
                                 and version != Version(expected_version)):
        raise ValueError("approved artifact identity mismatch")
    return {"name": name, "version": str(version), "file": path.name, "sha256": digest}


def check_origins(rows, distributions):
    """Corroborate pip's PEP 610 origin records against approved file hashes."""
    expected = {row["name"]: row for row in rows}
    if len(expected) != len(rows):
        raise ValueError("duplicate approved distribution origin")
    observed = set()
    for dist in distributions:
        name = canonicalize_name(dist.metadata["Name"])
        if name in observed or name not in expected:
            raise ValueError("unexpected or duplicate installed origin: " + name)
        observed.add(name)
        row = expected[name]
        raw = dist.read_text("direct_url.json")
        if not raw:
            raise ValueError("missing direct_url origin: " + name)
        origin = json.loads(raw)
        url = urlsplit(origin["url"])
        archive = origin.get("archive_info", {})
        hashes = archive.get("hashes", {})
        if (set(origin) != {"url", "archive_info"} or url.scheme != "file"
                or url.netloc or url.query or url.fragment
                or not url.path.startswith("/")
                or PurePosixPath(unquote(url.path)).name != row["file"]
                or hashes.get("sha256") != row["sha256"]
                or ("hash" in archive and archive["hash"] != "sha256=" + row["sha256"])
                or Version(dist.version) != Version(row["version"])):
            raise ValueError("installed wheel origin mismatch: " + name)
    if observed != set(expected):
        raise ValueError("missing approved installed origin")
    print(f"Installed artifact origins verified: {len(observed)} distributions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--wheelhouse", type=Path,
                        help="metadata-only dependency closure before installing")
    parser.add_argument("--lock-sha256", help="trusted raw manifest digest for wheelhouse mode")
    parser.add_argument("--with-vllm", action="store_true")
    parser.add_argument("--vllm-audit", type=Path)
    parser.add_argument("--with-alu", action="store_true")
    parser.add_argument("--alu-wheel", type=Path)
    parser.add_argument("--alu-sha256")
    args = parser.parse_args()
    try:
        roots = [*BUILD_REQUIREMENTS, *source_requirements(
            args.source / "requirements/rocm.txt", args.source / "requirements",
        )]
        if args.wheelhouse is not None:
            if (sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12)
                    or sys.platform != "linux" or platform.machine() != "x86_64"):
                raise ValueError("wheelhouse closure requires target CPython 3.12 Linux x86_64")
            if not args.lock_sha256 or any((args.with_vllm, args.vllm_audit,
                                           args.with_alu, args.alu_wheel, args.alu_sha256)):
                raise ValueError("wheelhouse mode requires a trusted lock digest and core dependencies only")
            policy = lock_tool().read_lock(args.policy, args.lock_sha256)
            check(policy, wheelhouse_distributions(policy, args.wheelhouse), roots)
            print("WHEELHOUSE_CLOSURE_PASS (metadata only; no code installed or executed)")
            return
        if args.lock_sha256:
            raise ValueError("lock-sha256 is for wheelhouse mode")
        policy = json.loads(args.policy.read_text())
        extra = []
        if args.with_vllm != bool(args.vllm_audit):
            raise ValueError("vLLM origin requires its wheel audit")
        if args.with_vllm:
            audit = json.loads(args.vllm_audit.read_text())
            if audit["status"] != "WHEEL_AUDIT_PASS":
                raise ValueError("candidate wheel audit did not pass")
            if Path(audit["wheel"]).name != audit["wheel"]:
                raise ValueError("invalid candidate wheel basename")
            extra.append(artifact_row(args.vllm_audit.parent / "wheels" / audit["wheel"],
                                      audit["wheel_sha256"], "vllm", audit["version"]))
        if args.with_alu != bool(args.alu_wheel and args.alu_sha256) or (
                not args.with_alu and (args.alu_wheel or args.alu_sha256)):
            raise ValueError("ALU origin requires the separately approved wheel and digest")
        if args.with_alu:
            extra.append(artifact_row(args.alu_wheel, args.alu_sha256, "alu-attn"))
        distributions = list(metadata.distributions())
        check(policy, distributions, roots, [row["name"] for row in extra])
        check_origins([*policy["wheels"], *extra], distributions)
    except (ValueError, OSError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"R2O dependency check failed:\n{exc}\n")


if __name__ == "__main__":
    main()
