# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify the exact frozen research graph, never install or approve its packages."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import unquote

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
from packaging.version import Version

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2o_dependency_inventory as inventory
import r2o_dependency_closure as closure
import r2o_dependency_screen as screen
import r2o_install_lock as lock

INPUT_SHA = "9a3692914aaba6693b023977dfa699a177fd2d22a97172a2cb4c8ddb71b2cb3e"
INPUT_REVISION = "e0489482caa9447de994fdefacf0f63e3a8ffec8"
INPUT_FILES = {"r2o-dependency-inventory.json", "r2o-dependency-supplemental.json",
               "r2o-dependency-closure.json", "r2o-dependency-screen.json"}
MAX_TOTAL = 2 * 1024**3
MAX_ARCHIVE = 768 * 1024**2
MAX_UNPACKED = 4 * 1024**3
MAX_MEMBERS = 200_000
FIELDS = ("requires_dist", "provides_extra", "requires_python")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    require(path.is_file() and not path.is_symlink(), "regular file required")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frozen_graphs(path, work):
    require(path.stat().st_size <= 16 * 1024**2 and sha(path) == INPUT_SHA,
            "frozen input digest mismatch")
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        require(len(members) == len(INPUT_FILES)
                and {m.filename for m in members} == INPUT_FILES
                and all(0 < m.file_size <= 16 * 1024**2 for m in members),
                "frozen input members mismatch")
        for member in members:
            (work / member.filename).write_bytes(archive.read(member))
    base, bsha = closure.read_report(work / "r2o-dependency-inventory.json",
                                    INPUT_REVISION, "base-pins")
    extra, esha = closure.read_report(work / "r2o-dependency-supplemental.json",
                                     INPUT_REVISION, "supplemental-research")
    data, csha = screen.read_closure(work / "r2o-dependency-closure.json",
                                    INPUT_REVISION, bsha, esha)
    graphs = {scope: screen.graph_rows(data, scope) for scope in screen.SCENARIOS}
    a, b = (graphs[s] for s in screen.SCENARIOS)
    require(len(a) == len(b) == 227 and a.keys() == b.keys()
            and [n for n in sorted(a) if a[n] != b[n]] == ["triton"],
            "frozen graphs are not exact compiler-only comparison")
    for scope, graph in graphs.items():
        compiler = closure.MATCHED if scope == "torch_matched" else closure.HISTORICAL
        for name, row in closure.fixed_artifacts(base, extra, compiler).items():
            actual = graph[name]
            require(all(actual[k] == row[k] for k in row if k != "metadata")
                    and all(actual[k] == row["metadata"][k] for k in FIELDS),
                    "previous archive evidence differs")
    return data, graphs, csha


def inspect(path, row):
    """Check exact archive bytes, raw sidecar equality and current wheel policy."""
    require(path.stat().st_size == row["size"] and sha(path) == row["artifact_sha256"],
            "archive identity mismatch")
    result = {"bytes_verified": True, "metadata_sidecar_verified": False,
              "wheel_policy_verified": False, "status": "WHEEL_POLICY_REJECTED"}
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        require(len(members) <= MAX_MEMBERS
                and sum(m.file_size for m in members) <= MAX_UNPACKED
                and all(0 <= m.file_size <= MAX_UNPACKED for m in members),
                "archive expansion limit")
        meta = [m for m in members if re.fullmatch(r"[^/]+\.dist-info/METADATA", m.filename)]
        require(len(meta) == 1 and meta[0].file_size <= inventory.MAX_METADATA,
                "invalid metadata member")
        raw = archive.read(meta[0])
        require(hashlib.sha256(raw).hexdigest() == row["metadata_sha256"],
                "embedded metadata differs from observed sidecar")
        result["metadata_sidecar_verified"] = True
    # The existing installation-policy validator checks archive paths,
    # WHEEL tags, identity and every RECORD digest. Never relax it here.
    try:
        details = inventory.inspect_wheel(path, row["name"], row["version"])
        require(all(details[k] == row[k] for k in FIELDS),
                "parsed metadata differs from closure")
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
        # Public archive member paths and exception strings are not logged.
        allowed = ("RECORD inventory mismatch", "invalid WHEEL metadata",
                   "WHEEL tags do not match filename", "dist-info identity mismatch",
                   "wheel filename/metadata mismatch", "invalid METADATA version",
                   "parsed metadata differs from closure", "unsafe wheel archive member",
                   "non-regular or encrypted wheel member", "unsupported RECORD digest algorithm")
        result["reason"] = str(exc) if str(exc) in allowed else type(exc).__name__
        return result
    result.update(wheel_policy_verified=True, status="VERIFIED")
    return result


def validate_sidecar_row(row, tags):
    name, ver, _, wheel_tags = parse_wheel_filename(row["file"])
    require(name == row["name"] and ver == Version(row["version"])
            and bool(tags.intersection(wheel_tags))
            and type(row["size"]) is int and 0 < row["size"] <= MAX_ARCHIVE
            and closure.require_sha(row["metadata_sha256"])
            and closure.require_sha(row["artifact_sha256"])
            and row["metadata_basis"] == "pypi_hash_checked_sidecar",
            "invalid sidecar wheel identity")
    parts = inventory.validated_url(row["url"], {"files.pythonhosted.org"})
    require(not parts.fragment and unquote(parts.path.rsplit("/", 1)[-1]) == row["file"],
            "invalid sidecar publisher identity")


def verify_one(row, work, download=inventory.download_artifact):
    result = {k: row[k] for k in ("name", "version", "file", "size", "artifact_sha256")}
    result.update(bytes_verified=False, metadata_sidecar_verified=False,
                  wheel_policy_verified=False, status="DOWNLOAD_OR_INSPECTION_BLOCKED")
    path = work / row["file"]
    try:
        size, digest = download({"url": row["url"], "index_sha256": row["artifact_sha256"]},
                                path, row["size"])
        require(size == row["size"] and digest == row["artifact_sha256"],
                "download identity mismatch")
        result["bytes_verified"] = True
        result.update(inspect(path, row))
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile):
        # Preserve verified-byte evidence if a later metadata check fails.
        pass
    finally:
        path.unlink(missing_ok=True)
    return result


def manifest(graph, scope, csha, observed):
    artifacts = []
    for name, row in sorted(graph.items()):
        entry = {k: row[k] for k in ("name", "version", "file", "url", "size",
                                     "artifact_sha256", "selected_extras")}
        entry["kind"] = "selector_source_not_wheel" if name == "rocm" else "wheel"
        if name in observed:
            entry["archive_evidence"] = observed[name]["status"]
        else:
            entry["archive_evidence"] = ("PRIOR_SELECTOR_INSPECTION" if name == "rocm"
                                         else "PRIOR_ARCHIVE_RECORD_VERIFIED")
        artifacts.append(entry)
    return {"schema": 1, "kind": "research_acquisition_manifest_not_install_lock",
            "approval": "NOT_APPROVED", "source_revision": INPUT_REVISION,
            "source_closure_sha256": csha, "source_artifact_sha256": INPUT_SHA,
            "scope": scope, "selector_wheel_built": False,
            "simulated_torch_edge": closure.OBSERVED_EDGE if scope != "torch_matched" else None,
            "artifacts": artifacts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    require(re.fullmatch(r"[0-9a-f]{40}", args.revision)
            and sys.version_info[:2] == (3, 12) and sys.platform == "linux",
            "invalid verification environment")
    with tempfile.TemporaryDirectory(prefix="r2o-frozen-archives-") as temp:
        work = Path(temp)
        data, graphs, csha = frozen_graphs(args.input, work)
        a = graphs["torch_matched"]
        rows = [row for row in a.values() if row["metadata_basis"] == "pypi_hash_checked_sidecar"]
        require(len(rows) == 213 and len({r["file"] for r in rows}) == len(rows)
                and sum(r["size"] for r in rows) <= MAX_TOTAL, "unexpected frozen probe budget")
        tags = set(sys_tags())
        for row in rows:
            validate_sidecar_row(row, tags)
        # Bounded concurrency, no extraction, installation or package import.
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda row: verify_one(row, work), rows))
        observed = {r["name"]: r for r in results}
        counts = {key: sum(r[key] for r in results) for key in
                  ("bytes_verified", "metadata_sidecar_verified", "wheel_policy_verified")}
        args.output.mkdir(mode=0o700)
        report = {"schema": 1, "revision": args.revision, "source_revision": INPUT_REVISION,
                  "source_closure_sha256": csha, "source_artifact_sha256": INPUT_SHA,
                  "approval": "NOT_APPROVED", "archive_count": len(results),
                  "archive_bytes_expected": sum(r["size"] for r in rows), **counts,
                  "status": "FROZEN_ARCHIVES_VERIFIED_REVIEW_REQUIRED"
                  if counts["wheel_policy_verified"] == len(rows) else "ARCHIVE_REVIEW_BLOCKED",
                  "selector_wheel_built": False, "results": results}
        files = {"archive-verification.json": report}
        for scope, graph in graphs.items():
            files[scope + "-acquisition.json"] = {
                **manifest(graph, scope, csha, observed),
                "target_marker_environment": data["target_marker_environment"]}
        for name, contents in files.items():
            with (args.output / name).open("x") as stream:
                json.dump(contents, stream, indent=2, sort_keys=True)
                stream.write("\n")
        print(json.dumps({**{k: v for k, v in report.items() if k != "results"},
                          "nonpassing": [{"name": r["name"], "status": r["status"],
                                          "reason": r.get("reason")} for r in results
                                         if r["status"] != "VERIFIED"]}, sort_keys=True))


if __name__ == "__main__":
    main()
