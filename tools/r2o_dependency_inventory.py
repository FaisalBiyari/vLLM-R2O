# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Discover exact public dependency artifacts without downloading or executing them."""

import argparse
import hashlib
import json
import os
import platform
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit
from urllib.request import (HTTPRedirectHandler, ProxyHandler, Request,
                            build_opener)

from packaging.specifiers import SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import (canonicalize_name, parse_sdist_filename,
                             parse_wheel_filename)
from packaging.version import Version

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2o_install_lock import PINS, PROFILE  # noqa: E402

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
MAX_INDEX = 8 * 1024 * 1024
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


def inventory(revision):
    require(re.fullmatch(r"[0-9a-f]{40}", revision), "invalid source revision")
    require(sys.version_info[:2] == (3, 12) and sys.implementation.name == "cpython"
            and sys.platform == "linux" and platform.machine() == "x86_64",
            "inventory requires target CPython 3.12 Linux x86_64")
    target = set(sys_tags())
    pins = {**PINS, **dict.fromkeys(SDK_PACKAGES, PINS["rocm"])}
    require(set(PINS) == set(SOURCES), "publisher policy does not cover pins")
    rows = []
    for name, version in sorted(pins.items()):
        index = SOURCES.get(name, AMD_CORE)
        require(canonicalize_name(name) == name, "noncanonical pin")
        hosts = {"stable.repo.amd.com"} if index != PYPI else {"pypi.org", "files.pythonhosted.org"}
        url = index + name + "/"
        row = {"name": name, "version": version, "index": url}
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
            "scope": "publisher_index_observation_only",
            "artifact_bytes_verified": False, "dependency_closure_verified": False,
            "approval": "NOT_APPROVED", "packages": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    result = inventory(args.revision)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    # Only fixed package identities and enumerated statuses appear in logs.
    print(json.dumps({"revision": result["revision"], "approval": result["approval"],
                      "packages": [{"name": r["name"], "version": r["version"],
                                    "status": r["status"], "candidate_count": len(r["candidates"]),
                                    "publisher_hash_count": sum(c["index_sha256"] is not None
                                                                for c in r["candidates"])}
                                   for r in result["packages"]]}, sort_keys=True))


if __name__ == "__main__":
    main()
