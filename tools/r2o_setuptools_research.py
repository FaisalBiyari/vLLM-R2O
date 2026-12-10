# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inert setuptools substitution and exact rejected-wheel diagnosis."""

import argparse
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

from packaging.requirements import Requirement
from packaging.tags import sys_tags
from packaging.version import Version

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2o_dependency_closure as closure
import r2o_dependency_inventory as inventory
import r2o_dependency_screen as screen
import r2o_install_lock as lock
import r2o_research_archives as archives

VERSIONS = ("83.0.0", "84.1.0")
# Three known constraints in the actual ROCm profile, not arbitrary waivers.
ROOT_CAPS = {"<80,>=78.1.1", "<80.0.0,>=78.1.1", "<81.0.0,>=78.1.1"}
LEGACY = re.compile(rb"\bpkg_resources\b")
SCAN_LIMIT = 96 * 1024**2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def legacy_refs(path):
    """Static lexical triage only; no AST execution or import of wheel code."""
    with zipfile.ZipFile(path) as archive:
        _, files = lock.archive_inventory(archive)
        selected = sorted((name, m) for name, m in files.items() if name.endswith(".py"))
        total = matches = 0
        skipped = 0
        for name, member in selected:
            if member.file_size > 4 * 1024**2 or total + member.file_size > SCAN_LIMIT:
                skipped += 1
                continue
            raw = archive.read(member)
            total += len(raw)
            matches += bool(LEGACY.search(raw))
        return {"python_files": len(selected), "python_files_with_token": matches,
                "skipped_files": skipped, "bytes_read": total,
                "has_top_level_pkg_resources": any(
                    name == "pkg_resources.py" or name.startswith("pkg_resources/")
                    for name in files)}


def get_archive(row, work):
    path = work / row["file"]
    size, digest = inventory.download_artifact(
        {"url": row["url"], "index_sha256": row["artifact_sha256"]}, path, row["size"])
    require(size == row["size"] and digest == row["artifact_sha256"],
            "unexpected archive identity")
    return path


def diagnose_wheel(row, work):
    path = get_archive(row, work)
    try:
        with zipfile.ZipFile(path) as archive:
            _, files = lock.archive_inventory(archive)
            dist = [n for n in files if re.fullmatch(r"[^/]+\.dist-info/WHEEL", n)]
            require(len(dist) == 1, "ambiguous WHEEL member")
            directory = dist[0].rsplit("/", 1)[0]
            msg = lock.header_message(archive, files, dist[0], 65536)
            _, _, build, tags = lock.wheel_filename_identity(path.name)
            # Report known structured public fields only. Never raw archive
            # paths, arbitrary headers or publisher-provided free text.
            fields = {}
            for field in ("Wheel-Version", "Root-Is-Purelib", "Build"):
                values = msg.get_all(field, [])
                fields[field] = [v if re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", v)
                                 else "NONCANONICAL" for v in values]
            declared = set()
            for value in msg.get_all("Tag", []):
                declared.update(lock.expand_tags(value))
            record_ok = False
            try:
                lock.verify_record(archive, files, directory)
                record_ok = True
            except (ValueError, OSError, zipfile.BadZipFile):
                pass
            return {"name": row["name"], "version": row["version"],
                    "artifact_sha256": row["artifact_sha256"], "wheel_fields": fields,
                    "expected_build": build, "tags_match": declared == tags,
                    "record_digests_verified": record_ok,
                    "archive_evidence": archives.inspect(path, row),
                    "status": "DIAGNOSIS_ONLY_NOT_APPROVED"}
    finally:
        path.unlink(missing_ok=True)


def distributions(graph):
    result = []
    for name, row in sorted(graph.items()):
        msg = Message()
        msg["Name"] = name
        if row["requires_python"]:
            msg["Requires-Python"] = row["requires_python"]
        for extra in row["provides_extra"]:
            msg["Provides-Extra"] = extra
        result.append(SimpleNamespace(metadata=msg, version=row["version"],
                      requires=[str(closure.as_requirement(r)) for r in row["requires_dist"]]))
    return result


def validate_substitution(graph, roots, version, simulate, env):
    """Check the fixed graph under actual roots and a narrow counterfactual."""
    active = [r for r in roots if not r.marker or r.marker.evaluate({**env, "extra": ""})]
    setuptools_roots = [r for r in active if closure.identifier(r)[0] == "setuptools"]
    require({str(r.specifier) for r in setuptools_roots} == ROOT_CAPS
            and len(setuptools_roots) == 3 and all(not r.extras and not r.url for r in setuptools_roots),
            "unexpected setuptools root policy")
    conflicts = [str(r) for r in setuptools_roots
                 if not r.specifier.contains(version, prereleases=True)]
    replacement = [Requirement("setuptools==" + version)
                   if closure.identifier(r)[0] == "setuptools" else r
                   for r in active]
    policy = {"wheels": [{"name": n, "version": r["version"]} for n, r in graph.items()]}
    if simulate:
        policy["torch_triton_exception"] = {"requirement": closure.OBSERVED_EDGE,
                                           "reason": "Frozen research compiler simulation only"}
    def passes(requirements):
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                closure.checker.check(policy, distributions(graph),
                                      [str(r) for r in requirements])
            except ValueError:
                return False
        return True
    incoming = []
    for name, row in sorted(graph.items()):
        for req in closure.active_requirements(row["requires_dist"], row["selected_extras"], env):
            if closure.identifier(req)[0] == "setuptools":
                incoming.append({"parent": name, "requirement": str(req),
                                 "accepts": req.specifier.contains(version, prereleases=True)})
    return {"strict_metadata_compatible": passes(active),
            "counterfactual_only_three_roots_replaced": passes(replacement),
            "rejected_root_constraints": sorted(conflicts),
            "active_transitive_edges": incoming,
            "production_requirements_changed": False}


def source_triage(source):
    config = tomllib.loads((source / "pyproject.toml").read_text())
    build = [str(Requirement(s)) for s in config["build-system"]["requires"]
             if closure.identifier(Requirement(s))[0] == "setuptools"]
    proc = subprocess.run(["git", "-C", str(source), "grep", "-I", "-l",
                           "-e", "pkg_resources", "--", "*.py"],
                          capture_output=True, timeout=45, check=False)
    require(proc.returncode in (0, 1) and len(proc.stdout) <= 2 * 1024**2,
            "source compatibility triage failed")
    paths = proc.stdout.decode().splitlines()
    return {"generic_build_setuptools_constraints": build,
            "source_python_files_with_pkg_resources_token": len(paths),
            "runtime_vllm_nonvendored_files_with_token": sum(
                p.startswith("vllm/") and not p.startswith("vllm/third_party/") for p in paths),
            "static_token_presence_only": True}


def candidate(catalog, graphs, version, source, env, work):
    choices = [r for r in catalog.candidates("setuptools") if r["version"] == version]
    require(len(choices) == 1, "patched candidate not uniquely listed")
    row = {**choices[0], **catalog.details(choices[0]), "selected_extras": []}
    require(row["metadata_basis"] == "pypi_hash_checked_sidecar",
            "patched candidate requires hashed sidecar")
    archives.validate_sidecar_row(row, set(sys_tags()))
    path = get_archive(row, work)
    try:
        evidence = archives.inspect(path, row)
        require(evidence["wheel_policy_verified"], "patched candidate failed wheel policy")
        legacy = legacy_refs(path)
    finally:
        path.unlink(missing_ok=True)
    scenarios = {}
    for scope, original in graphs.items():
        graph = {**original, "setuptools": row}
        compiler = closure.MATCHED if scope == "torch_matched" else closure.HISTORICAL
        roots = closure.root_requirements(source, compiler)
        scenarios[scope] = validate_substitution(graph, roots, version,
                                                 scope != "torch_matched", env)
    return {"version": version, "status": "RESEARCH_ONLY", "file": row["file"],
            "artifact_sha256": row["artifact_sha256"], "url": row["url"],
            "size": row["size"], "archive_evidence": evidence,
            "legacy_token_triage": legacy, "scenarios": scenarios}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    require(re.fullmatch(r"[0-9a-f]{40}", args.revision), "invalid revision")
    with tempfile.TemporaryDirectory(prefix="r2o-setuptools-research-") as temp:
        work = Path(temp)
        data, graphs, csha = archives.frozen_graphs(args.input, work)
        env = data["target_marker_environment"]
        catalog = closure.Catalog(work, env, list(sys_tags()))
        results = []
        for version in VERSIONS:
            try:
                results.append(candidate(catalog, graphs, version, args.source, env, work))
            except (ValueError, OSError, KeyError, RuntimeError, zipfile.BadZipFile):
                results.append({"version": version, "status": "CANDIDATE_RESEARCH_BLOCKED"})
        queries = {("setuptools", v): [{"basis": "exact_public_version",
                                      "scopes": ["setuptools_research"]}]
                   for v in ("79.0.1", *VERSIONS)}
        advisory = screen.screen(queries)
        # Inspect the actual rejected archive, not a reconstructed WHEEL file.
        try:
            diagnosis = diagnose_wheel(graphs["torch_matched"]["torch-c-dlpack-ext"], work)
        except (ValueError, OSError, RuntimeError, zipfile.BadZipFile):
            diagnosis = {"status": "DIAGNOSIS_BLOCKED"}
        # Torch and both compiler wheels are the most relevant fixed vendor
        # components. Verify their exact earlier hashes before lexical scan.
        vendor = []
        for row in (graphs["torch_matched"]["torch"], graphs["torch_matched"]["triton"],
                    graphs["historical_simulated_exception"]["triton"]):
            observation = {"name": row["name"], "version": row["version"],
                           "artifact_sha256": row["artifact_sha256"]}
            path = work / row["file"]
            try:
                require(row["size"] <= archives.MAX_ARCHIVE, "vendor scan budget exceeded")
                get_archive(row, work)
                observation.update(status="STATIC_TOKEN_TRIAGE", **legacy_refs(path))
            except (ValueError, OSError, RuntimeError, zipfile.BadZipFile):
                observation["status"] = "VENDOR_TRIAGE_BLOCKED"
            finally:
                path.unlink(missing_ok=True)
            vendor.append(observation)
        report = {"schema": 1, "revision": args.revision, "source_revision": archives.INPUT_REVISION,
                  "source_closure_sha256": csha, "approval": "NOT_APPROVED",
                  "source_triage": source_triage(args.source), "candidates": results,
                  "advisories": advisory, "rejected_wheel_diagnosis": diagnosis,
                  "vendor_python_token_triage": vendor,
                  "runtime_build_compatibility_established": False}
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
        print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
