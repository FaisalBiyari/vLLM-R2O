# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Observe exact publisher artifacts; optional bounded inert archive inspection."""

import argparse
import csv
import io
import hashlib
import json
import os
import platform
import re
import sys
import tarfile
import tempfile
import time
import zipfile
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit
from urllib.request import (HTTPRedirectHandler, ProxyHandler, Request,
                            build_opener)

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import (canonicalize_name, parse_sdist_filename,
                             parse_wheel_filename)
from packaging.version import Version

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2o_install_lock import PINS, PROFILE, wheel_metadata  # noqa: E402

AMD_CORE = "https://stable.repo.amd.com/rocm/core/whl-next/"
AMD_FRAMEWORK = "https://stable.repo.amd.com/rocm/pytorch/whl-next/"
PYPI = "https://pypi.org/simple/"
SOURCES = {
    "rocm": AMD_CORE, "torch": AMD_FRAMEWORK, "torchvision": AMD_FRAMEWORK,
    "torchaudio": AMD_FRAMEWORK, "triton": AMD_FRAMEWORK,
    "wheel": PYPI, "pybind11": PYPI,
}
SDK_PACKAGES = ("rocm-sdk-core", "rocm-sdk-libraries", "rocm-sdk-devel",
                "rocm-sdk-device-gfx1030")
# Observed in the actual Torch/Vision metadata; alternatives are research
# candidates only, not PINS or approval. Never resolve unbounded latest.
SUPPLEMENTAL = (
    ("amd-torch-device-gfx1030", "2.13.0+rocm10.1.0", AMD_FRAMEWORK, "device-extra"),
    ("amd-torchvision-device-gfx1030", "0.28.0+rocm10.1.0", AMD_FRAMEWORK, "device-extra"),
    ("rocm-bootstrap", "0.1.0", AMD_CORE, "bootstrap-comparator"),
    ("rocm-bootstrap", "0.2.0", AMD_CORE, "bootstrap-comparator"),
    ("rocm-bootstrap", "0.3.0", AMD_CORE, "bootstrap-comparator"),
    ("triton", "3.8.0+git669b31ac.rocm10.0.0", AMD_FRAMEWORK, "historical-pin"),
    ("triton", "3.8.0+git669b31ac.rocm10.1.0", AMD_FRAMEWORK, "torch-requirement-comparator"),
    ("torchaudio", "2.11.0.2+rocm10.1.0", AMD_FRAMEWORK, "audio-comparator"),
)
MAX_INDEX = 8 * 1024 * 1024
MAX_ARTIFACT = 768 * 1024 * 1024
MAX_TOTAL = 3 * 1024 * 1024 * 1024
MAX_SELECTOR = 16 * 1024 * 1024
MAX_SELECTOR_UNPACKED = 64 * 1024 * 1024
MAX_METADATA = 4 * 1024 * 1024
HOSTS = {"stable.repo.amd.com", "pypi.org", "files.pythonhosted.org"}
SHA = re.compile(r"[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validated_url(url, hosts):
    parts = urlsplit(url)
    require(isinstance(url, str) and all(32 < ord(c) < 127 for c in url)
            and "\\" not in url and parts.scheme == "https"
            and parts.hostname in hosts and parts.netloc == parts.hostname
            and not parts.query and not parts.username and not parts.password,
            "unapproved publisher URL")
    return parts


class Redirects(HTTPRedirectHandler):
    def __init__(self, hosts):
        self.hosts = hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validated_url(newurl, self.hosts)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def read_index(url, hosts):
    validated_url(url, hosts)
    opener = build_opener(ProxyHandler({}), Redirects(hosts))
    request = Request(url, headers={"Accept": "text/html",
                                   "User-Agent": "R2O-publisher-inventory/1"})
    with opener.open(request, timeout=30) as response:
        final = response.geturl()
        validated_url(final, hosts)
        data = response.read(MAX_INDEX + 1)
    require(len(data) <= MAX_INDEX, "oversized publisher index")
    return final, data


class Anchors(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            values = dict(attrs)
            require(len(values) == len(attrs), "duplicate anchor attributes")
            if values.get("href"):
                self.links.append(values)


def discover(name, version, index, final_url, data, target_tags):
    hosts = {"stable.repo.amd.com"} if index == AMD_CORE or index == AMD_FRAMEWORK else {
        "pypi.org", "files.pythonhosted.org"}
    validated_url(final_url, hosts)
    parser = Anchors()
    parser.feed(data.decode("utf-8"))
    candidates = {}
    for anchor in parser.links:
        href = urljoin(final_url, anchor["href"])
        parts = urlsplit(href)
        file = unquote(parts.path.rsplit("/", 1)[-1])
        try:
            if file.endswith(".whl"):
                distribution, ver, _, tags = parse_wheel_filename(file)
                kind = "wheel"
                if not tags.intersection(target_tags):
                    continue
            elif file.endswith(".tar.gz") and name == "rocm":
                distribution, ver = parse_sdist_filename(file)
                kind = "selector-sdist"
            else:
                continue
        except ValueError:
            continue
        if distribution != name or ver != Version(version):
            continue
        validated_url(href, hosts)
        if "data-yanked" in anchor:
            continue
        requires = anchor.get("data-requires-python")
        if requires and not SpecifierSet(requires).contains(platform.python_version()):
            continue
        digest = parts.fragment.removeprefix("sha256=") if parts.fragment.startswith("sha256=") else None
        require(parts.fragment == "" or (digest and SHA.fullmatch(digest)),
                "unexpected artifact digest fragment")
        url = urlunsplit(parts._replace(fragment=""))
        row = {"file": file, "kind": kind, "url": url,
               "index_sha256": digest, "requires_python": requires}
        if file in candidates:
            require(candidates[file] == row, "conflicting duplicate artifact")
        candidates[file] = row
    return sorted(candidates.values(), key=lambda row: row["file"])


def inventory(revision, supplemental=False):
    require(re.fullmatch(r"[0-9a-f]{40}", revision), "invalid source revision")
    require(sys.version_info[:2] == (3, 12) and sys.implementation.name == "cpython"
            and sys.platform == "linux" and platform.machine() == "x86_64",
            "inventory requires target CPython 3.12 Linux x86_64")
    target = set(sys_tags())
    pins = {**PINS, **dict.fromkeys(SDK_PACKAGES, PINS["rocm"])}
    require(set(PINS) == set(SOURCES), "publisher policy does not cover pins")
    requested = SUPPLEMENTAL if supplemental else tuple(
        (name, version, SOURCES.get(name, AMD_CORE), "base-pin")
        for name, version in sorted(pins.items()))
    rows = []
    for name, version, index, role in requested:
        require(canonicalize_name(name) == name, "noncanonical pin")
        hosts = {"stable.repo.amd.com"} if index != PYPI else {"pypi.org", "files.pythonhosted.org"}
        url = index + name + "/"
        row = {"name": name, "version": version, "index": url, "role": role}
        try:
            final, data = read_index(url, hosts)
            candidates = discover(name, version, index, final, data, target)
            row.update(index_document_sha256=hashlib.sha256(data).hexdigest(),
                       candidates=candidates,
                       status=("WHEEL_LISTED" if any(c["kind"] == "wheel" for c in candidates)
                               else "SELECTOR_BUILD_REQUIRED" if candidates else "EXACT_PIN_NOT_LISTED"))
        except (OSError, ValueError, HTTPError):
            # Do not turn a network or metadata failure into package absence.
            row.update(candidates=[], status="INDEX_UNAVAILABLE_OR_REJECTED")
        rows.append(row)
    return {"schema": 1, "revision": revision, "profile": PROFILE,
            "inventory_kind": "supplemental-research" if supplemental else "base-pins",
            "scope": "publisher_index_observation_only",
            "artifact_bytes_verified": False, "dependency_closure_verified": False,
            "approval": "NOT_APPROVED", "packages": rows}


class ProbeLimit(ValueError):
    """The hosted probe deliberately does not acquire arbitrarily large wheels."""


def metadata_requirements(message):
    """Record parsed public requirements; never preserve direct URLs or raw text."""
    require(not message.defects, "invalid package metadata")
    rows = []
    for raw in message.get_all("Requires-Dist", []):
        require(len(raw) <= 4096, "oversized requirement")
        req = Requirement(raw)
        require(req.url is None, "direct URL requirement needs independent review")
        name = canonicalize_name(req.name)
        require(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name), "invalid dependency name")
        rows.append({"name": name, "specifier": str(req.specifier),
                     "extras": sorted(canonicalize_name(extra) for extra in req.extras),
                     "marker": str(req.marker) if req.marker else None})
    return sorted(rows, key=lambda row: json.dumps(row, sort_keys=True))


def download_artifact(candidate, destination, limit):
    """Stream into private storage without running code or following foreign hosts."""
    url = candidate["url"]
    parts = validated_url(url, HOSTS)
    hosts = {"stable.repo.amd.com"} if parts.hostname == "stable.repo.amd.com" else {
        "pypi.org", "files.pythonhosted.org"}
    require(unquote(parts.path.rsplit("/", 1)[-1]) == destination.name,
            "artifact URL/file identity mismatch")
    opener = build_opener(ProxyHandler({}), Redirects(hosts))
    request = Request(url, headers={"User-Agent": "R2O-publisher-inventory/1",
                                   "Accept-Encoding": "identity"})
    total = 0
    hasher = hashlib.sha256()
    deadline = time.monotonic() + 150
    with opener.open(request, timeout=30) as response:
        final = validated_url(response.geturl(), hosts)
        require(unquote(final.path.rsplit("/", 1)[-1]) == destination.name,
                "redirect artifact identity mismatch")
        advertised = response.headers.get("Content-Length")
        size = int(advertised) if advertised is not None else None
        if size is not None and not 0 < size <= limit:
            raise ProbeLimit("artifact exceeds byte budget")
        require(response.headers.get("Content-Encoding", "identity") == "identity",
                "unexpected artifact encoding")
        with destination.open("xb") as stream:
            while True:
                require(time.monotonic() <= deadline, "artifact deadline exceeded")
                data = response.read(min(1024 * 1024, limit - total + 1))
                if not data:
                    break
                total += len(data)
                if total > limit:
                    raise ProbeLimit("artifact exceeds byte budget")
                hasher.update(data)
                stream.write(data)
        require(total > 0 and (size is None or size == total), "truncated artifact")
    digest = hasher.hexdigest()
    expected = candidate["index_sha256"]
    require(expected is None or digest == expected, "publisher digest mismatch")
    return total, digest


def selector_review(path):
    """Inspect an inert tarball, not a Python build or archive extraction."""
    total = 0
    inventory = {}
    metadata = None
    build = {}
    with tarfile.open(path, mode="r:gz") as archive:
        for member in archive:
            name = member.name.rstrip("/")
            parts = name.split("/")
            require(len(inventory) < 4096 and name and "\\" not in name
                    and not any(ord(c) < 32 or ord(c) == 127 for c in name)
                    and all(part not in ("", ".", "..") for part in parts)
                    and parts[0] == "rocm-" + PINS["rocm"] and name not in inventory
                    and (member.isfile() or member.isdir()), "unsafe selector archive")
            require(0 <= member.size <= MAX_SELECTOR_UNPACKED - total,
                    "oversized unpacked selector")
            total += member.size
            if member.isdir():
                inventory[name] = None
                continue
            with archive.extractfile(member) as stream:
                data = stream.read(member.size + 1)
            require(len(data) == member.size, "truncated selector member")
            digest = hashlib.sha256(data).hexdigest()
            inventory[name] = digest
            if len(parts) == 2 and parts[1] in ("pyproject.toml", "setup.py", "setup.cfg"):
                build[parts[1]] = digest
            if len(parts) == 2 and parts[1] == "PKG-INFO":
                require(len(data) <= MAX_METADATA, "oversized selector metadata")
                metadata = BytesParser().parsebytes(data)
    require(metadata is not None and metadata.get_all("Name") == ["rocm"]
            and metadata.get_all("Version") == [PINS["rocm"]] and bool(build),
            "selector source identity/build files missing")
    return {"status": "SELECTOR_INSPECTED_NOT_BUILT",
            "member_count": len(inventory), "unpacked_bytes": total,
            "source_inventory_sha256": hashlib.sha256(json.dumps(
                inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "build_file_sha256": build, "requires_dist": metadata_requirements(metadata),
            "provides_extra": sorted(canonicalize_name(extra)
                                     for extra in metadata.get_all("Provides-Extra", [])),
            "requires_python": metadata.get("Requires-Python")}


def inspect_wheel(path, name, version):
    require(wheel_metadata(path) == (name, version), "wheel identity mismatch")
    with zipfile.ZipFile(path) as archive:
        members = [m for m in archive.infolist()
                   if re.fullmatch(r"[^/]+\.dist-info/METADATA", m.filename)]
        require(len(members) == 1 and members[0].file_size <= MAX_METADATA,
                "ambiguous wheel metadata")
        message = BytesParser().parsebytes(archive.read(members[0]))
        comparison = {}
        if name == "triton":
            # RECORD has already been verified against every member's bytes.
            # Compare content identities, not native compatibility or speed.
            record = members[0].filename.removesuffix("METADATA") + "RECORD"
            entries = list(csv.reader(io.StringIO(archive.read(record).decode("utf-8"))))
            for group, selected in (
                ("python", [row for row in entries if row[0].endswith((".py", ".pyi"))]),
                ("native", [row for row in entries
                            if re.search(r"\.so(?:\.[0-9]+)*$", row[0])]),
            ):
                require(bool(selected), "Triton comparison group is empty")
                comparison[group] = {"count": len(selected), "record_inventory_sha256":
                    hashlib.sha256(json.dumps(sorted(selected), separators=(",", ":"))
                                   .encode()).hexdigest()}
    return {"status": "WHEEL_RECORD_VERIFIED_NOT_APPROVED",
            "code_record_comparison": comparison,
            "requires_dist": metadata_requirements(message),
            "requires_python": message.get("Requires-Python"),
            "provides_extra": sorted(canonicalize_name(extra)
                                     for extra in message.get_all("Provides-Extra", []))}


def probe(result, work):
    """Bounded acquisition of unambiguous listed pins, with no package imports."""
    remaining = MAX_TOTAL
    order = ("rocm", "wheel", "pybind11", "torch", "torchaudio", "torchvision",
             "triton", *SDK_PACKAGES)
    rows = result["packages"]
    if result["inventory_kind"] == "supplemental-research":
        # Distinct versions of a distribution remain distinct research rows.
        # Compare small bootstrap and compiler artifacts before device wheels.
        rows = sorted(rows, key=lambda row: row["role"] == "device-extra")
    else:
        by_name = {row["name"]: row for row in rows}
        rows = [by_name[name] for name in order]
    for row in rows:
        name = row["name"]
        candidates = row["candidates"]
        if len(candidates) != 1:
            row["probe"] = {"status": "NO_UNAMBIGUOUS_ARTIFACT"}
            continue
        candidate = candidates[0]
        selector = candidate["kind"] == "selector-sdist"
        limit = min(remaining, MAX_SELECTOR if selector else MAX_ARTIFACT)
        if limit <= 0:
            row["probe"] = {"status": "BUDGET_EXHAUSTED"}
            continue
        file = work / candidate["file"]
        try:
            size, digest = download_artifact(candidate, file, limit)
            row["probe"] = {"size": size, "observed_sha256": digest,
                            "publisher_hash_matched": candidate["index_sha256"] is not None,
                            **(selector_review(file) if selector else
                               inspect_wheel(file, name, row["version"]))}
        except ProbeLimit:
            row["probe"] = {"status": "SIZE_LIMIT"}
        except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile, RuntimeError):
            row["probe"] = {"status": "ARTIFACT_UNAVAILABLE_OR_REJECTED"}
        finally:
            if file.is_file():
                remaining = max(0, remaining - file.stat().st_size)
                file.unlink()
    result["probe_scope"] = "bounded_download_and_read_only_archive_inspection"
    result["probe_approval"] = "NOT_APPROVED"
    result["probe_download_bytes"] = MAX_TOTAL - remaining
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--supplemental", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    result = inventory(args.revision, supplemental=args.supplemental)
    if args.probe:
        with tempfile.TemporaryDirectory(prefix="r2o-wheel-probe-") as temporary:
            probe(result, Path(temporary))
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    # Only fixed package identities and enumerated statuses appear in logs.
    print(json.dumps({"revision": result["revision"], "approval": result["approval"],
                      "inventory_kind": result["inventory_kind"],
                      "packages": [{"name": r["name"], "version": r["version"],
                                    "role": r["role"],
                                    "code_record_comparison": r.get("probe", {}).get("code_record_comparison", {}),
                                    "status": r["status"], "candidate_count": len(r["candidates"]),
                                    "probe_status": r.get("probe", {}).get("status"),
                                    "observed_sha256": r.get("probe", {}).get("observed_sha256"),
                                    "observed_size": r.get("probe", {}).get("size"),
                                    "framework_requirements": [
                                        req for req in r.get("probe", {}).get("requires_dist", [])
                                        if req["name"] in ("torch", "triton", "rocm", *SDK_PACKAGES)
                                    ],
                                    "publisher_hash_count": sum(c["index_sha256"] is not None
                                                                for c in r["candidates"])}
                                   for r in result["packages"]]}, sort_keys=True))


if __name__ == "__main__":
    main()
