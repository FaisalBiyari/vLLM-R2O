# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Full offline, unapproved Stage 1 candidate install and migrated metadata.

Never write the production source tree or a production installation lock.
All execution is confined to the existing restricted CPU OCI fixture.
"""
import concurrent.futures
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path
from urllib.parse import quote

from packaging.requirements import Requirement

import r2o_stage1_followup as followup

archives = followup.archives
closure = followup.closure
cpu = followup.cpu
native = followup.native
stage1 = followup.stage1
require = stage1.require
SELECTOR_SHA = "d4bd632c4d6f5fda3179dc684e660516de7ecc71eb6b15e986f20e05084ead38"
NATIVE_SHA = "3f03d0b3a0a481c99d403dce3f92648d6c57a3ec4aef8649578279531f229c4e"
MAX_ARCHIVES = 6 * 1024**3
MAX_EXPANDED = 24 * 1024**3
GIB = 1024**3

# Exact candidate-only overlays. In particular pyproject's upstream Torch
# 2.14.0 build root cannot describe the actual R2O ROCm 2.13 build.
SOURCE_EDITS = {
    "requirements/common.txt": (
        (b"setuptools>=78.1.1,<81.0.0; python_version > '3.11' # used by triton; >=78.1.1 for GHSA-5rjg-fvgr-3xxf (83.x needed for GHSA-h35f-9h28-mq5c deferred)",
         b"setuptools==84.1.0; python_version > '3.11' # R2O research candidate only"),
    ),
    "requirements/rocm.txt": (
        (b"setuptools>=78.1.1,<80.0.0\n", b"setuptools==84.1.0\n"),
        (b"# Required apache-tvm-ffi matching tilelang version\napache-tvm-ffi==0.1.11\n",
         b"# R2O research candidate only; TileLang runtime qualification pending\napache-tvm-ffi==0.1.16\n"),
    ),
    "pyproject.toml": (
        (b'"setuptools>=77.0.3,<81.0.0"', b'"setuptools==84.1.0"'),
        (b'"torch == 2.14.0"', b'"torch==2.13.0+rocm10.1.0"'),
    ),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def overlay_file(name, raw):
    require(name in SOURCE_EDITS, "unreviewed candidate source path")
    for old, new in SOURCE_EDITS[name]:
        require(raw.count(old) == 1, "candidate source anchor changed")
        raw = raw.replace(old, new, 1)
    return raw


def candidate_snapshot(source, revision, inputs):
    """Derive only reviewed exact edits from a verified git archive."""
    import io

    base = inputs / "original-source.tar"
    target = inputs / "source.tar"
    followup.exact_snapshot(source, revision, base)
    edits = {}
    base_sha = archives.sha(base)
    with tarfile.open(base, "r:") as src, tarfile.open(target, "w") as dst:
        for member in src:
            if member.name in SOURCE_EDITS:
                require(member.isfile() and 0 < member.size <= 1024**2,
                        "invalid candidate source member")
                raw = src.extractfile(member).read()
                new = overlay_file(member.name, raw)
                edits[member.name] = {"before_sha256": digest(raw), "after_sha256": digest(new)}
                member.size = len(new)
                dst.addfile(member, io.BytesIO(new))
            else:
                dst.addfile(member, src.extractfile(member) if member.isfile() else None)
    require(set(edits) == set(SOURCE_EDITS) and target.stat().st_size <= 384 * 1024**2,
            "incomplete candidate source overlay")
    base.unlink()
    return {"base_revision": revision, "base_snapshot_sha256": base_sha,
            "candidate_snapshot_sha256": archives.sha(target), "modified_files": edits,
            "tracked_source_changed": False, "scope": "private_rocm_research_only"}


def require_edges(rows, graph, env):
    for req in closure.active_requirements(rows, [], env):
        name, extras = closure.identifier(req)
        require(name in graph and req.specifier.contains(graph[name]["version"], prereleases=True)
                and set(extras) <= set(graph[name]["selected_extras"])
                and set(extras) <= set(graph[name]["provides_extra"]),
                "candidate metadata dependency or extra mismatch")


def check_build_system(snapshot, graph, env):
    with tarfile.open(snapshot, "r:") as src:
        cfg = tomllib.loads(src.extractfile("pyproject.toml").read().decode())["build-system"]
    require(cfg["build-backend"] == "setuptools.build_meta", "unexpected candidate build backend")
    reqs = [Requirement(raw) for raw in cfg["requires"]]
    require({str(r) for r in reqs if closure.identifier(r)[0] in ("torch", "setuptools")}
            == {"torch==" + native.TORCH, "setuptools==" + cpu.PATCHED},
            "candidate build pin identity differs")
    require(all(not r.url and not r.marker for r in reqs), "unexpected candidate build root")
    for req in reqs:
        name, extras = closure.identifier(req)
        require(name in graph and req.specifier.contains(graph[name]["version"], prereleases=True)
                and set(extras) <= set(graph[name]["selected_extras"]),
                "candidate build-system requirement mismatch")
    return [str(r) for r in reqs]


def expected_metadata(baseline):
    """Exactly three runtime specifiers change; all other metadata stays."""
    rows = []
    changes = set()
    expected = {("setuptools", "<80.0.0,>=78.1.1"),
                ("setuptools", "<81.0.0,>=78.1.1"),
                (stage1.FFI, "==0.1.11")}
    for row in baseline["requires_dist"]:
        key = (row["name"], row["specifier"])
        if key in expected:
            require(key not in changes, "ambiguous candidate metadata baseline")
            changes.add(key)
            row = {**row, "specifier": "==" + (cpu.PATCHED if key[0] == "setuptools" else native.FFI)}
        rows.append(row)
    require(changes == expected, "incomplete runtime pin migration baseline")
    return {"requires_dist": sorted(rows, key=lambda r: json.dumps(r, sort_keys=True)),
            "provides_extra": baseline["provides_extra"],
            "requires_python": baseline["requires_python"]}


def candidate_rows(graph):
    require(len(graph) == 227 and not set(graph) & closure.lock.FORBIDDEN,
            "candidate graph is incomplete or forbidden")
    for name, version, sha in (
        ("rocm", "10.1.0", SELECTOR_SHA),
        ("triton", closure.MATCHED, None),
        ("setuptools", cpu.PATCHED, cpu.PATCHED_SHA),
        (stage1.FFI, native.FFI, native.FFI_SHA),
        ("meteorjson", followup.METEOR_VERSION, followup.METEOR_SHA),
        (stage1.EXT, native.VERSION, NATIVE_SHA),
    ):
        row = graph[name]
        require(row["version"] == version and (sha is None or row["artifact_sha256"] == sha),
                "candidate differs from reviewed exact identity")
    files = set()
    rows = []
    for name, row in sorted(graph.items()):
        package, version, _, _ = closure.lock.wheel_filename_identity(row["file"])
        require(name == package == row["name"] and version == row["version"]
                and closure.require_sha(row["artifact_sha256"])
                and row["file"] not in files and type(row["size"]) is int
                and 0 < row["size"] <= archives.MAX_ARCHIVE
                and set(row["selected_extras"]) <= set(row["provides_extra"]),
                "invalid complete candidate wheel identity")
        require(("url" not in row) == (name in ("rocm", stage1.EXT)),
                "invalid source-derived wheel publisher identity")
        files.add(row["file"])
        rows.append(row)
    require(sum(r["size"] for r in rows) <= MAX_ARCHIVES, "candidate archive acquisition budget")
    return rows


def research_manifest(rows):
    return {"schema": 1, "kind": "candidate_acquisition_manifest_not_install_lock",
            "approval": "NOT_APPROVED", "compiler_arm": "torch_matched",
            "torch_triton_exception_permitted": False,
            "artifacts": [{k: r[k] for k in ("name", "version", "file", "size",
                                            "artifact_sha256", "selected_extras")} for r in rows]}


def requirements_text(rows):
    lines = []
    for row in rows:
        extras = "[" + ",".join(row["selected_extras"]) + "]" if row["selected_extras"] else ""
        lines.append(row["name"] + extras + " @ file:///inputs/wheels/" + quote(row["file"], safe="")
                     + " --hash=sha256:" + row["artifact_sha256"])
    return "\n".join(lines) + "\n"


def acquire_one(row, wheels, selector, derivative):
    path = wheels / row["file"]
    try:
        if row["name"] in ("rocm", stage1.EXT):
            original = selector if row["name"] == "rocm" else derivative
            require(original.name == path.name and archives.sha(original) == row["artifact_sha256"],
                    "candidate source-built wheel identity differs")
            shutil.copyfile(original, path)
        else:
            followup.setuptools_research.get_archive(row, wheels)
        cpu.verify_wheel(row, path)
        with zipfile.ZipFile(path) as z:
            members = z.infolist()
            expanded = sum(m.file_size for m in members)
            require(len(members) <= archives.MAX_MEMBERS and expanded <= archives.MAX_UNPACKED,
                    "candidate wheel expansion budget")
        sdk = followup.sdk_expansion_bytes(path) if row["name"] == "rocm-sdk-devel" else 0
        return {"name": row["name"], "status": "VERIFIED",
                "expanded_bytes": expanded, "sdk_expansion_bytes": sdk}
    except followup.ERRORS as exc:
        path.unlink(missing_ok=True)
        return {"name": row["name"], "status": "BLOCKED", "error_kind": type(exc).__name__}


# No candidate code runs on the host. All package execution, including
# .pth/site initialization, occurs in the isolated CPU container.
INSTALL = r'''
import hashlib
import importlib.metadata as md
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

assert os.getuid() != 0 and os.readlink("/proc/self/ns/net") != sys.argv[1]
assert not any(Path(p).exists() for p in ("/dev/kfd", "/dev/dri", "/var/run/docker.sock"))
assert not any("TOKEN" in k or k.startswith("GITHUB_") for k in os.environ)
os.environ.update(TVM_FFI_DISABLE_TORCH_C_DLPACK="1", ROCM_SDK_TARGET_FAMILY="gfx1030",
                  OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
receipt = Path("/work/full-install-receipt.json")
venv = "/work/venv/bin/python"
result = {"phase": "CREATE_VENV", "installed_count": 0, "origin_count": 0, "pip_check": False}

def mark(phase):
    result["phase"] = phase
    receipt.write_text(json.dumps(result))

def run(args, phase, timeout):
    mark(phase)
    p = subprocess.run(args, capture_output=True, timeout=timeout)
    if p.returncode:
        result["exit"] = p.returncode
        raw = (p.stdout[-262144:] + p.stderr[-262144:]).decode("utf-8", errors="replace").lower()
        result["diagnostic"] = [name for name, token in (
            ("DISK_SPACE", "no space left on device"), ("HASH", "do not match the hashes"),
            ("RESOLUTION", "resolutionimpossible"), ("MISSING_WHEEL", "no matching distribution"),
            ("INVALID_WHEEL", "invalid wheel"), ("PYTHON_VERSION", "requires a different python"),
            ("DEPENDENCY_CONFLICT", "has requirement")) if token in raw]
        mark(phase)
        raise SystemExit(1)

if sys.prefix != "/work/venv":
    run([sys.executable, "-I", "-m", "venv", "--without-pip", "/work/venv"], "CREATE_VENV", 60)
    run([sys.executable, "-I", "-m", "pip", "--python", venv, "--isolated",
         "install", "--no-index", "--only-binary=:all:", "--require-hashes",
         "--no-compile", "--no-cache-dir", "--find-links=/inputs/wheels",
         "-r", "/inputs/requirements.txt"], "INSTALL_EXACT_WHEELHOUSE", 600)
    os.execv(venv, [venv, "-I", "/inputs/full_install.py", *sys.argv[1:]])

manifest = json.loads(Path("/inputs/candidate-manifest.json").read_text())
expected = {r["name"]: r for r in manifest["artifacts"]}
assert len(expected) == 227
mark("VERIFY_INSTALLED_IDENTITIES")
observed = {}
for dist in md.distributions():
    name = re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
    assert name not in observed and name in expected
    row = expected[name]
    assert dist.version == row["version"]
    observed[name] = dist
    result["installed_count"] = len(observed)
assert set(observed) == set(expected)
mark("VERIFY_INSTALLED_ORIGINS")
for name, dist in sorted(observed.items()):
    row = expected[name]
    raw = dist.read_text("direct_url.json")
    assert raw is not None
    origin = json.loads(raw)
    url = urlsplit(origin["url"])
    archive = origin["archive_info"]
    assert set(origin) == {"url", "archive_info"} and url.scheme == "file"
    assert not url.netloc and not url.query and not url.fragment
    assert unquote(url.path) == "/inputs/wheels/" + row["file"]
    assert archive["hashes"]["sha256"] == row["artifact_sha256"]
    assert "hash" not in archive or archive["hash"] == "sha256=" + row["artifact_sha256"]
    result["origin_count"] += 1
    mark("VERIFY_INSTALLED_ORIGINS")
run([sys.executable, "-I", "-m", "pip", "--isolated", "check"], "PIP_CHECK", 120)
result["pip_check"] = True
run([sys.executable, "-I", "/inputs/metadata_probe.py", "84.1.0", sys.argv[1]],
    "ACTUAL_MIGRATED_METADATA", 240)
mark("METADATA_WRITTEN")
'''


def read_receipt(writable):
    path = writable / "full-install-receipt.json"
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 4096:
        return {}
    try:
        data = json.loads(path.read_text(), object_pairs_hook=closure.lock.unique_object)
        phase = data["phase"]
        require(phase in ("CREATE_VENV", "INSTALL_EXACT_WHEELHOUSE", "VERIFY_INSTALLED_IDENTITIES",
                          "VERIFY_INSTALLED_ORIGINS", "PIP_CHECK", "ACTUAL_MIGRATED_METADATA",
                          "METADATA_WRITTEN"), "unexpected candidate install phase")
        out = {"phase": phase}
        for key in ("installed_count", "origin_count"):
            require(type(data[key]) is int and 0 <= data[key] <= 227, "invalid install count")
            out[key] = data[key]
        require(type(data["pip_check"]) is bool, "invalid pip check verdict")
        out["pip_check"] = data["pip_check"]
        if type(data.get("exit")) is int:
            out["guest_exit"] = data["exit"]
        allowed = {"DISK_SPACE", "HASH", "RESOLUTION", "MISSING_WHEEL", "INVALID_WHEEL",
                   "PYTHON_VERSION", "DEPENDENCY_CONFLICT"}
        if isinstance(data.get("diagnostic"), list) and all(x in allowed for x in data["diagnostic"]):
            out["diagnostic"] = data["diagnostic"]
        return out
    except (OSError, ValueError, TypeError, KeyError):
        return {}


def run_candidate(graph, source, revision, env, work, selector, derivative, baseline):
    report = {"status": "CANDIDATE_INSTALL_REVIEW_REQUIRED", "approval": "NOT_APPROVED",
              "production_lock_created": False, "production_pins_changed": False,
              "native_abi_qualified": False, "gpu_qualified": False,
              "full_vllm_native_build_performed": False, "optional_extras_qualified": False,
              "historical_compiler_install_attempted": False}
    try:
        rows = candidate_rows(graph)
        manifest = research_manifest(rows)
        require(stage1.graph_check(graph, followup.patched_roots(
            closure.root_requirements(source, closure.MATCHED), env) +
            [Requirement(stage1.EXT + "==" + native.VERSION)], "torch_matched"),
            "strict candidate graph failed")
        expected = expected_metadata(baseline)
        require_edges(expected["requires_dist"], graph, env)
        report["wheel_manifest"] = manifest
        report["artifact_count"] = len(rows)
        with tempfile.TemporaryDirectory(prefix="candidate-install-", dir=work) as temp:
            root = Path(temp)
            inputs, writable = root / "inputs", root / "work"
            inputs.mkdir(mode=0o700)
            writable.mkdir(mode=0o700)
            wheels = inputs / "wheels"
            wheels.mkdir()
            for name in ("home", "tmp", "out"):
                (writable / name).mkdir()
            report["source_overlay"] = candidate_snapshot(source, revision, inputs)
            report["build_system_requirements"] = check_build_system(inputs / "source.tar", graph, env)
            report["source_overlay"]["planned_installer_policy"] = {
                "setuptools": cpu.PATCHED, "apache-tvm-ffi": native.FFI,
                "triton": closure.MATCHED, stage1.EXT: native.VERSION,
                "meteorjson": followup.METEOR_VERSION,
                "historical_torch_triton_exception": "NOT_PERMITTED",
                "production_policy_applied": False}
            (inputs / "candidate-manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
            report["manifest_sha256"] = archives.sha(inputs / "candidate-manifest.json")
            (inputs / "requirements.txt").write_text(requirements_text(rows))
            report["requirements_sha256"] = archives.sha(inputs / "requirements.txt")
            archive_bytes = sum(r["size"] for r in rows)
            report["archive_bytes"] = archive_bytes
            initial = shutil.disk_usage(root).free
            report["initial_free_bytes"] = initial
            if initial < archive_bytes + GIB:
                report["status"] = "CANDIDATE_ACQUISITION_DISK_BLOCKED"
                return report
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(lambda r: acquire_one(r, wheels, selector, derivative), rows))
            failed = [r for r in results if r["status"] != "VERIFIED"]
            report["verified_wheel_count"] = len(rows) - len(failed)
            report["failed_wheels"] = failed
            if failed:
                report["status"] = "CANDIDATE_WHEELHOUSE_REVIEW_REQUIRED"
                return report
            require({p.name for p in wheels.iterdir()} == {r["file"] for r in rows},
                    "unexpected candidate wheelhouse member")
            expanded = sum(r["expanded_bytes"] for r in results)
            largest = max(r["expanded_bytes"] for r in results)
            sdk = sum(r["sdk_expansion_bytes"] for r in results)
            require(expanded <= MAX_EXPANDED and sdk <= 8 * GIB, "candidate expansion limit")
            # Reserve space for the full installed closure, peak single-wheel
            # or SDK extraction, unpacked source and a GiB safety margin.
            required = expanded + max(largest, sdk) + (inputs / "source.tar").stat().st_size + GIB
            free = shutil.disk_usage(root).free
            report.update(expanded_bytes=expanded, largest_wheel_expanded_bytes=largest,
                          sdk_nested_expansion_bytes=sdk, required_free_bytes=required,
                          observed_free_bytes=free, additional_free_bytes_required=max(0, required-free))
            if free < required:
                report["status"] = "CANDIDATE_INSTALL_DISK_BLOCKED"
                return report
            probe = followup.METADATA_PROBE
            anchor = 'site.addsitedir("/work/site")'
            require(probe.count(anchor) == 1, "candidate metadata probe anchor changed")
            (inputs / "metadata_probe.py").write_text(probe.replace(
                anchor, 'assert sys.prefix == "/work/venv"'))
            (inputs / "full_install.py").write_text(INSTALL)
            run, evidence = cpu.isolated_runner(inputs, writable, profile="native")
            report.update({k: v for k, v in evidence.items() if k != "status"})
            if run is None:
                return report
            free = shutil.disk_usage(root).free
            report["prelaunch_free_bytes"] = free
            if free < required:
                report.update(status="CANDIDATE_INSTALL_DISK_BLOCKED",
                              additional_free_bytes_required=required-free)
                return report
            rc = run(["-I", "-S", "/inputs/full_install.py", os.readlink("/proc/self/ns/net")], 1200)
            receipt = read_receipt(writable)
            report.update(exit=rc, install_receipt=receipt)
            if rc or not (receipt.get("phase") == "METADATA_WRITTEN"
                          and receipt.get("installed_count") == receipt.get("origin_count") == 227
                          and receipt.get("pip_check") is True):
                report["status"] = "CANDIDATE_OFFLINE_INSTALL_OR_METADATA_REVIEW_REQUIRED"
                report["metadata_phase"] = followup.safe_phase(writable)
                report["metadata_diagnostic"] = followup.read_import_diagnostic(writable)
                return report
            metadata = followup.read_metadata_output(writable)
            require(all(metadata[k] == expected[k] for k in archives.FIELDS),
                    "actual candidate metadata changed beyond reviewed pins")
            require_edges(metadata["requires_dist"], graph, env)
            report.update(status="CANDIDATE_FULL_OFFLINE_INSTALL_AND_METADATA_PASS_NOT_APPROVED",
                          actual_metadata=metadata, actual_metadata_matches_reviewed_overlay=True)
    except followup.ERRORS + (TypeError, KeyError) as exc:
        report["error_kind"] = type(exc).__name__
    return report
