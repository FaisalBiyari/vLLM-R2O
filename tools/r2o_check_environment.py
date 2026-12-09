# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the installed lock and dependency closure, including requested extras."""

import argparse
import json
import re
import sys
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--with-vllm", action="store_true")
    parser.add_argument("--with-alu", action="store_true")
    args = parser.parse_args()
    roots = [*BUILD_REQUIREMENTS, *source_requirements(
        args.source / "requirements/rocm.txt", args.source / "requirements",
    )]
    added = []
    if args.with_vllm:
        added.append("vllm")
    if args.with_alu:
        added.append("alu-attn")
    try:
        check(json.loads(args.policy.read_text()), metadata.distributions(), roots, added)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"R2O dependency check failed:\n{exc}\n")


if __name__ == "__main__":
    main()
