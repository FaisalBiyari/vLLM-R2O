# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Produce a candidate-bound preliminary source SBOM and privacy triage.

Syft scans inert exact Git blobs, not a live checkout or installed runtime.
Raw catalog and path-level review evidence are private-only. The public-safe
summary has counts and digests, never matched strings or filenames.
"""

import argparse
import hashlib
import ipaddress
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2o_hosted_source_audit import (  # noqa: E402
    BASE, git, isolated_env, source_inventory, tree_identity,
)

SYFT_VERSION = "1.57.2"
SYFT_ARCHIVE_SHA256 = "ad92bd3ec1b94a3df01d4d0aec199afa9c42b72e86da436ff5f837914d32706b"
MAX_CATALOG = 128 * 1024 * 1024
VENDOR_PREFIX = "vllm/third_party/triton_kernels/"
VENDOR_MANIFEST = "docs/R2O_TRITON_VENDOR.json"
# This inventory was compared with the pinned external source during
# Correction 13. A candidate cannot silently replace the evidence.
VENDOR_MANIFEST_SHA256 = "1f12fa9c4244c3690e8775d05d5257cd0a1d3b1c0d990fcb4f428f412c65e81d"
VENDOR_REVISION = "669b31acc1dd1b3fd93286afd5db67f65d9f7557"
VENDOR_LICENSE_BLOB = "1d0238e86b1b43e123c9eb136eb0b2c0e1658d63"
# These are supplementary textual triage heuristics, not secret detection
# completeness. Do not whitelist any match based on upstream provenance.
IP = re.compile(rb"(?<![\d.])(?:10|192|172)(?:\.\d{1,3}){3}(?![\d.])")
PRIVATE_NETS = tuple(ipaddress.ip_network(value) for value in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
PATTERNS = {
    "user_home_path": re.compile(rb"/(?:home|Users)/[A-Za-z0-9_.-]+(?:/|(?=\s|$))"),
    "mounted_storage_path": re.compile(rb"/(?:mnt|sync)/[A-Za-z0-9_.-]+"),
    "private_key_header": re.compile(rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"),
    "local_dns_name": re.compile(rb"\b[A-Za-z0-9][A-Za-z0-9.-]*\.(?:internal|local)\b", re.I),
    "url_userinfo": re.compile(rb"\b(?:https?|ssh|ftp)://[^\s/@]+(?::[^\s/@]+)?@", re.I),
}
CATEGORIES = ("rfc1918_ipv4", *PATTERNS)
SYFT_CONFIG = """check-for-app-update: false
enrich: []
parallelism: 4
cpp:
  vcpkg-allow-git-clone: false
golang:
  search-local-mod-cache-licenses: false
  search-remote-licenses: false
  use-packages-lib: false
java:
  use-network: false
  use-maven-local-repository: false
  resolve-transitive-dependencies: false
javascript:
  search-remote-licenses: false
python:
  search-remote-licenses: false
  guess-unpinned-requirements: false
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    require(path.is_file() and not path.is_symlink(), "regular file required")
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def categories(line):
    found = set()
    for match in IP.finditer(line):
        try:
            addr = ipaddress.IPv4Address(match.group().decode("ascii"))
        except ValueError:
            continue
        if any(addr in network for network in PRIVATE_NETS):
            found.add("rfc1918_ipv4")
            break
    for name, pattern in PATTERNS.items():
        if pattern.search(line):
            found.add(name)
    return found


def source_review(manifest, upstream, source, private):
    changed = []
    current = set()
    counts = {key: 0 for key in ("unchanged", "modified", "added", "removed")}
    privacy = {origin: dict.fromkeys(CATEGORIES, 0)
               for origin in ("unchanged", "modified_or_added")}
    unscanned_binary = 0
    locators = []
    locator_truncated = False
    missing_spdx = 0
    for row in manifest:
        path = row["path"]
        current.add(path)
        key = (row["mode"], row["git_blob"])
        status = ("unchanged" if upstream.get(path) == key else
                  "modified" if path in upstream else "added")
        counts[status] += 1
        if status != "unchanged":
            missing_spdx += not row["spdx_header_observed"]
            if private:
                changed.append({**row, "status": status})
        with (source / path).open("rb") as handle:
            # NUL-bearing files are explicitly counted, not treated as
            # successfully text-scanned. A separate binary review is required.
            if b"\0" in handle.read(8192):
                unscanned_binary += 1
                continue
            handle.seek(0)
            origin = "unchanged" if status == "unchanged" else "modified_or_added"
            for lineno, line in enumerate(handle, 1):
                for category in sorted(categories(line)):
                    privacy[origin][category] += 1
                    if private and origin == "modified_or_added":
                        if len(locators) < 50_000:
                            locators.append({"path": path, "git_blob": row["git_blob"],
                                             "line": lineno, "category": category})
                        else:
                            locator_truncated = True
    removed = sorted(upstream.keys() - current)
    counts["removed"] = len(removed)
    if private:
        changed.extend({"path": path, "status": "removed",
                        "base_mode": upstream[path][0], "base_git_blob": upstream[path][1]}
                       for path in removed)
    summary = {"path_origins": counts, "modified_or_added_without_spdx_marker": missing_spdx,
               "text_privacy_matching_lines_by_origin": privacy,
               "binary_prefix_skipped_count": unscanned_binary,
               "private_locators_truncated": locator_truncated,
               "privacy_verdict": "HUMAN_TRIAGE_REQUIRED"}
    detail = {"changed_paths": changed, "privacy_locators": locators,
              "private_locators_truncated": locator_truncated} if private else None
    return summary, detail


def reviewed_vendor_inventory(manifest, source):
    """Reconcile exact committed blobs, not infer licenses from SPDX markers."""
    by_path = {row["path"]: row for row in manifest}
    require(len(by_path) == len(manifest), "duplicate source inventory path")
    inventory_row = by_path.get(VENDOR_MANIFEST)
    require(inventory_row is not None
            and inventory_row["mode"] == "100644"
            and inventory_row["sha256"] == VENDOR_MANIFEST_SHA256
            and file_sha(source / VENDOR_MANIFEST) == VENDOR_MANIFEST_SHA256,
            "reviewed vendor inventory identity changed")
    data = json.loads((source / VENDOR_MANIFEST).read_text())
    require(data.get("schema") == 1
            and data.get("revision") == VENDOR_REVISION
            and data.get("repository") == "https://github.com/ROCm/triton"
            and data.get("source_directory") == "python/triton_kernels/triton_kernels"
            and data.get("license_blob") == VENDOR_LICENSE_BLOB
            and isinstance(data.get("files"), list) and len(data["files"]) == 47,
            "unexpected reviewed vendor inventory")
    expected = {}
    for row in data["files"]:
        name = row["path"]
        require(isinstance(name, str) and not name.startswith("/")
                and all(part not in ("", ".", "..") for part in name.split("/"))
                and "\\" not in name
                and re.fullmatch(r"[0-9a-f]{40}", row["git_blob"])
                and row["mode"] in ("100644", "100755"),
                "invalid reviewed vendor entry")
        path = VENDOR_PREFIX + name
        require(path not in expected, "duplicate reviewed vendor path")
        expected[path] = (row["mode"], row["git_blob"])
    expected[VENDOR_PREFIX + "LICENSE"] = ("100644", VENDOR_LICENSE_BLOB)
    actual = {path: (row["mode"], row["git_blob"])
              for path, row in by_path.items() if path.startswith(VENDOR_PREFIX)}
    require(actual == expected, "candidate vendor blobs/modes differ from reviewed inventory")
    return set(expected)


def attribution_triage(manifest, upstream, reviewed_vendor):
    """Partition marker absences; no category establishes a license verdict."""
    counts = {"reviewed_exact_vendor_paths_without_marker": 0,
              "other_modified_upstream_paths_without_marker": 0,
              "other_added_paths_without_marker": 0}
    for row in manifest:
        path = row["path"]
        if row["spdx_header_observed"] or upstream.get(path) == (
                row["mode"], row["git_blob"]):
            continue
        if path in reviewed_vendor:
            counts["reviewed_exact_vendor_paths_without_marker"] += 1
        elif path in upstream:
            counts["other_modified_upstream_paths_without_marker"] += 1
        else:
            counts["other_added_paths_without_marker"] += 1
    return {"reviewed_exact_vendor_path_count": len(reviewed_vendor),
            "reviewed_vendor_manifest_sha256": VENDOR_MANIFEST_SHA256,
            "reviewed_vendor_revision": VENDOR_REVISION,
            "missing_marker_partition": counts,
            "license_verdict": "NOT_ESTABLISHED"}


def catalog_summary(path):
    require(path.is_file() and not path.is_symlink()
            and 0 < path.stat().st_size <= MAX_CATALOG, "missing or oversized catalog")
    data = json.loads(path.read_text())
    require(data.get("bomFormat") == "CycloneDX"
            and isinstance(data.get("specVersion"), str)
            and re.fullmatch(r"1\.\d+", data["specVersion"])
            and isinstance(data.get("components"), list), "invalid CycloneDX catalog")
    components = data["components"]
    require(bool(components) and all(isinstance(c, dict)
            and isinstance(c.get("name"), str) and c["name"] for c in components),
            "missing component identities")
    refs = [c.get("bom-ref") for c in components]
    require(all(isinstance(ref, str) and ref for ref in refs)
            and len(refs) == len(set(refs)), "duplicate or missing component reference")
    return {"format": "CycloneDX", "spec_version": data["specVersion"],
            "sha256": file_sha(path), "component_count": len(components),
            "component_version_observed_count": sum(
                isinstance(c.get("version"), str) and bool(c["version"])
                and c["version"].lower() not in ("unknown", "none", "noassertion")
                for c in components),
            "component_license_field_count": sum(bool(c.get("licenses")) for c in components),
            "dependency_record_count": len(data.get("dependencies", [])),
            "scope": "source_catalog_not_installed_dependency_closure",
            "license_verdict": "NOT_ESTABLISHED"}


def run(repo, revision, syft, output, work, private):
    require(re.fullmatch(r"[0-9a-f]{40}", revision), "invalid revision")
    env = isolated_env(work)
    require(git(repo, env, "rev-parse", "HEAD").decode().strip() == revision,
            "checkout revision mismatch")
    tree = git(repo, env, "rev-parse", revision + "^{tree}").decode().strip()
    require(re.fullmatch(r"[0-9a-f]{40}", tree), "invalid tree")
    upstream = tree_identity(repo, env, BASE)
    require(bool(upstream), "pinned upstream tree absent")
    source = work / "source"
    manifest = source_inventory(repo, revision, env, source)
    summary, detail = source_review(manifest, upstream, source, private)
    reviewed_vendor = reviewed_vendor_inventory(manifest, source)
    summary["attribution_triage"] = attribution_triage(manifest, upstream, reviewed_vendor)
    require(sum(summary["attribution_triage"]["missing_marker_partition"].values())
            == summary["modified_or_added_without_spdx_marker"],
            "attribution counts do not reconcile")
    # Explicit config; no inherited credentials, config or update/enrichment
    # requests. This is not an OS-level egress sandbox.
    config = work / "syft.yaml"
    config.write_text(SYFT_CONFIG)
    scanner_sha = file_sha(syft)
    version = subprocess.check_output([str(syft), "version"], cwd=work, env=env,
                                      stderr=subprocess.DEVNULL, timeout=30).decode()
    require(re.search(r"(?m)^Version:\s*" + re.escape(SYFT_VERSION) + r"\s*$", version),
            "unexpected Syft version")
    catalog = work / "source.cdx.json"
    with (work / "syft.log").open("xb") as logs:
        subprocess.run([str(syft), "--config", str(config), "scan", "dir:" + str(source),
                        "--source-name", "vLLM-R2O", "--source-version", revision,
                        "-o", "cyclonedx-json=" + str(catalog)],
                       cwd=work, env=env, stdout=logs, stderr=subprocess.STDOUT,
                       timeout=600, check=True)
    catalog_info = catalog_summary(catalog)
    payload = {"schema": 1, "revision": revision, "tree": tree, "upstream_base": BASE,
               "tracked_blobs": len(manifest), "syft_version": SYFT_VERSION,
               "syft_binary_sha256": scanner_sha, "syft_config_sha256": file_sha(config),
               "catalog": catalog_info, "source_review": summary,
               "raw_private_catalog_retained": private, "release_qualification": "NOT_ESTABLISHED"}
    output.mkdir(mode=0o700, exist_ok=False)
    write_json(output / "source-catalog-summary.json", payload)
    if private:
        private_dir = output / "private"
        private_dir.mkdir(mode=0o700)
        # Copy only the actual catalog and controlled path/line review records.
        (private_dir / "source.cdx.json").write_bytes(catalog.read_bytes())
        write_json(private_dir / "source-review.json",
                   {"schema": 1, "revision": revision, "tree": tree, **detail})
    print(json.dumps(payload, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--syft", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        with tempfile.TemporaryDirectory(prefix="r2o-source-catalog-") as temp:
            run(args.repo.resolve(), args.revision, args.syft.resolve(),
                args.output.resolve(), Path(temp),
                os.environ.get("R2O_PRIVATE_REPOSITORY") == "true")
    except (Exception, KeyboardInterrupt):
        # No source, file paths, scanner logs or exception strings are public.
        print("Source catalog BLOCKED: scanner or evidence validation failed.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
