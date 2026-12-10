# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage 1 research closure reconstruction and real vLLM metadata build probe."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import r2o_dependency_closure as closure
import r2o_dependency_inventory as inventory
import r2o_dependency_screen as screen
import r2o_research_archives as archives
import r2o_setuptools_research as setuptools_research
import r2o_stage1_cpu as cpu
import r2o_stage1_native as native
import r2o_stage1_research as stage1

require = stage1.require
ERRORS = stage1.ERRORS + (AttributeError,)
FFI_SHA = native.FFI_SHA
MAX_INPUT_BYTES = 4 * 1024**3
MAX_EXPANDED = 10 * 1024**3
METADATA_VERSION = "0.0.0+r2o.metadata.research"


def patched_roots(roots, env, ffi=True):
    """Only the three existing active setuptools restrictions may be simulated."""
    active = [r for r in roots if not r.marker or
              r.marker.evaluate({**env, "extra": ""})]
    selected = [r for r in active if closure.identifier(r)[0] == "setuptools"]
    require(len(selected) == 3 and {str(r.specifier) for r in selected} ==
            setuptools_research.ROOT_CAPS and all(not r.url and not r.extras
                                                  for r in selected),
            "unexpected setuptools root policy")
    active = [Requirement("setuptools==" + cpu.PATCHED)
              if closure.identifier(r)[0] == "setuptools" else r for r in active]
    if ffi:
        active = cpu.substitute_root(active, native.stage1.FFI, "0.1.11", native.FFI)
    return active


def verify_alternative(catalog, name, version, digest, work):
    row = cpu.exact_candidate(catalog, name, version)
    require(row["artifact_sha256"] == digest and row["size"] <= archives.MAX_ARCHIVE,
            "research replacement identity changed")
    path = setuptools_research.get_archive(row, work)
    try:
        cpu.verify_wheel(row, path)
        if name == stage1.FFI:
            require(cpu.ffi_source(row, path)["status"] ==
                    "EXACT_SOURCE_MATCH_NOT_RUNTIME_PROOF", "FFI provenance mismatch")
    finally:
        path.unlink(missing_ok=True)
    return row


def selector_row(original, wheel):
    require(wheel.name == "rocm-10.1.0-py3-none-any.whl" and
            wheel.stat().st_size <= 8 * 1024**2, "invalid selector candidate")
    details = inventory.inspect_wheel(wheel, "rocm", "10.1.0")
    result = {k: v for k, v in original.items()
              if k not in ("url", "metadata_sha256", "artifact_hash_basis")}
    result.update({k: details[k] for k in archives.FIELDS})
    result.update(file=wheel.name, size=wheel.stat().st_size,
                  artifact_sha256=archives.sha(wheel),
                  metadata_basis="paired_source_build_research",
                  source_sha256=cpu.SELECTOR_SOURCE_SHA)
    return result


def research_graphs(graphs, source, env, replacements, selector=None, dlpack=None):
    """Retain unresolved items explicitly, never manufacture wheel identity."""
    selected = {}
    reports = {}
    for scope, original in graphs.items():
        graph = {**original, **replacements}
        unresolved = {}
        if selector is None:
            unresolved["rocm"] = "SOURCE_SELECTOR_WHEEL_NOT_AVAILABLE"
        else:
            graph["rocm"] = selector
        if dlpack is None:
            unresolved[stage1.EXT] = "REJECTED_PUBLISHER_WHEEL_NEEDS_SOURCE_BUILD"
        else:
            graph[stage1.EXT] = dlpack
        compiler = closure.MATCHED if scope == "torch_matched" else closure.HISTORICAL
        roots = patched_roots(closure.root_requirements(source, compiler), env)
        if dlpack is not None:
            roots.append(Requirement(stage1.EXT + "==" + native.VERSION))
        # If unresolved, check the known source/original metadata solely as
        # a counterfactual. The rejected artifact never enters the wheel list.
        metadata_pass = stage1.graph_check(graph, roots, scope)
        strict_pass = stage1.graph_check(graph, roots, "torch_matched")
        artifacts = [{**row, "research_status": "CANDIDATE_NOT_APPROVED"}
                     for name, row in sorted(graph.items()) if name not in unresolved]
        reports[scope] = {
            "status": "INCOMPLETE_REMEDIATION_RESEARCH_GRAPH" if unresolved or not metadata_pass
            else "ARTIFACT_IDENTITY_GRAPH_RESEARCH_ONLY",
            "approval": "NOT_APPROVED", "distribution_count": len(graph),
            "wheel_identity_count": len(artifacts), "artifacts": artifacts,
            "unresolved": [{"name": name, "reason": reason,
                            "metadata_comparator_version": graph[name]["version"]}
                           for name, reason in sorted(unresolved.items())],
            "metadata_comparator_pass": metadata_pass,
            "metadata_without_torch_triton_exception_pass": strict_pass,
            "metadata_comparator_includes_unresolved_rows": bool(unresolved),
            "simulated_torch_triton_exception": scope != "torch_matched",
            "research_root_requirements": [str(r) for r in roots],
            "production_requirements_changed": False}
        selected[scope] = graph
    return selected, reports


def build_input_rows(graph, roots, env):
    """Build-only exact closure, including selected extras, no waived edges."""
    rows = {}
    visited = set()
    pending = list(roots)
    while pending:
        req = pending.pop()
        if req.marker and not req.marker.evaluate({**env, "extra": ""}):
            continue
        name, extras = closure.identifier(req)
        require(req.url is None and name in graph, "missing build dependency")
        row = graph[name]
        require(req.specifier.contains(row["version"], prereleases=True) and
                set(extras) <= set(row["provides_extra"]), "incompatible build dependency")
        require(name not in (stage1.EXT, "vllm", "alu-attn"), "unexpected build-only package")
        existing = rows.get(name)
        all_extras = set(existing["selected_extras"] if existing else []) | set(extras)
        rows[name] = {**row, "selected_extras": sorted(all_extras)}
        for extra in {"", *extras}:
            if (name, extra) not in visited:
                visited.add((name, extra))
                pending.extend(closure.active_requirements(
                    row["requires_dist"], [extra] if extra else [], env))
    require(0 < len(rows) <= 100 and sum(r["size"] for r in rows.values()) <= MAX_INPUT_BYTES,
            "build-only input budget exceeded")
    return rows


def metadata_build_roots(version):
    roots = [Requirement(raw) for raw in closure.checker.BUILD_REQUIREMENTS]
    roots = [Requirement("setuptools==" + version)
             if closure.identifier(r)[0] == "setuptools" else
             Requirement("triton==" + closure.MATCHED)
             if closure.identifier(r)[0] == "triton" else r for r in roots]
    roots += [Requirement("rocm-bootstrap==" + closure.RESEARCH_BOOTSTRAP)]
    roots += [Requirement(n + "==" + v) for n, v in closure.lock.SDK_PINS.items()]
    return roots


def actual_metadata_roots(version):
    """Exact backend/import roots, not a full native SDK build environment."""
    return [Requirement(raw) for raw in (
        "setuptools==" + version, "setuptools-scm>=8", "setuptools-rust>=1.9",
        "packaging>=24.2", "wheel==0.48.0",
        "torch==" + native.TORCH, "triton==" + closure.MATCHED,
        "rocm[libraries]==10.1.0",
        "rocm-bootstrap==" + closure.RESEARCH_BOOTSTRAP)]


def allowed_source_member(name, directory, paths):
    return (any(name == p or name.startswith(p + "/") for p in paths)
            or (directory and any(p.startswith(name + "/") for p in paths)))


def exact_snapshot(source, revision, output):
    """Export only source needed by actual setup.py, never .git or credentials."""
    paths = ["setup.py", "pyproject.toml", "MANIFEST.in", "README.md", "LICENSE",
             "NOTICE", "CMakeLists.txt", "cmake", "requirements", "vllm", "rust",
             "tools/build_rust.py"]
    require(re.fullmatch(r"[0-9a-f]{40}", revision) is not None, "invalid source revision")
    subprocess.run(["git", "-C", str(source), "archive", "--format=tar",
                    "--output=" + str(output), revision, "--", *paths],
                   check=True, timeout=90, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    require(output.stat().st_size <= 384 * 1024**2, "source snapshot too large")
    seen = set()
    with tarfile.open(output, "r:") as z:
        for member in z:
            name = member.name.rstrip("/")
            require(name not in seen and all(p not in ("", ".", "..") for p in name.split("/"))
                    and "\\" not in name and all(32 <= ord(c) < 127 for c in name)
                    and (member.isfile() or member.isdir())
                    and allowed_source_member(name, member.isdir(), paths),
                    "invalid tracked source snapshot")
            seen.add(name)
    require({"setup.py", "pyproject.toml", "tools/build_rust.py", "vllm/envs.py"} <= seen,
            "incomplete actual build source")


# This invokes the real tracked setup.py through its actual setuptools PEP 517
# backend. It does not compile C++/HIP/Rust or install the generated metadata.
METADATA_PROBE = r'''
import importlib.metadata as md
import re
import site
import json
import os
import sys
import tarfile
from pathlib import Path

assert os.getuid() != 0
assert os.readlink("/proc/self/ns/net") != sys.argv[2]
assert not Path("/dev/kfd").exists() and not Path("/dev/dri").exists()
os.environ["ROCM_SDK_TARGET_FAMILY"] = "gfx1030"
# Process the exact independently verified wheels' ordinary site hooks only
# inside the restricted guest. -I -S otherwise bypasses .pth initialization.
site.addsitedir("/work/site")
assert md.version("setuptools") == sys.argv[1]
assert md.version("torch") == "2.13.0+rocm10.1.0"
assert md.version("triton") == "3.8.0+git669b31ac.rocm10.1.0"
assert md.version("rocm") == "10.1.0"
def phase(value):
    Path("/work/phase.json").write_text(json.dumps({"phase": value}))
phase("IMPORT_TORCH")
try:
    import torch
    assert torch.__version__ == "2.13.0+rocm10.1.0"
    assert torch.version.hip is not None and torch.version.cuda is None
except Exception as exc:
    diagnostic = {"kind": type(exc).__name__}
    module = getattr(exc, "name", None)
    if isinstance(module, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,127}", module):
        diagnostic["module"] = module
    text = str(exc)
    sonames = re.findall(r"\b(lib[A-Za-z0-9_.+-]{1,120}\.so(?:\.[0-9]+)*)(?=[:\s,\x27\x22]|$)", text)
    diagnostic["libraries"] = sorted(set(sonames))[:16]
    diagnostic["missing_shared_object"] = "cannot open shared object file" in text
    diagnostic["undefined_symbol"] = "undefined symbol" in text
    Path("/work/diagnostic.json").write_text(json.dumps(diagnostic))
    raise
phase("IMPORT_BUILD_BACKEND")
from setuptools import build_meta
root = Path("/work/source")
root.mkdir()
with tarfile.open("/inputs/source.tar", "r:") as archive:
    archive.extractall(root, filter="data")
os.chdir(root)
os.environ.update(VLLM_TARGET_DEVICE="rocm", PYTORCH_ROCM_ARCH="gfx1030",
                  ROCM_SDK_TARGET_FAMILY="gfx1030",
                  VLLM_VERSION_OVERRIDE="0.0.0+r2o.metadata.research",
                  VLLM_USE_PRECOMPILED="0", VLLM_USE_PRECOMPILED_RUST="0",
                  VLLM_REQUIRE_RUST_FRONTEND="0")
phase("ACTUAL_SETUP_METADATA")
result = build_meta.prepare_metadata_for_build_wheel("/work/out")
assert (Path("/work/out") / result / "METADATA").is_file()
phase("METADATA_WRITTEN")
'''


def safe_phase(writable):
    path = writable / "phase.json"
    if path.is_file() and not path.is_symlink() and path.stat().st_size <= 1024:
        try:
            phase = json.loads(path.read_text())["phase"]
            if phase in ("IMPORT_TORCH", "IMPORT_BUILD_BACKEND",
                         "ACTUAL_SETUP_METADATA", "METADATA_WRITTEN"):
                return phase
        except (ValueError, KeyError, TypeError, OSError):
            pass
    return "UNOBSERVED"


def read_import_diagnostic(writable):
    path = writable / "diagnostic.json"
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 4096:
        return {}
    try:
        data = json.loads(path.read_text(), object_pairs_hook=closure.lock.unique_object)
        result = {}
        if data.get("kind") in ("ImportError", "ModuleNotFoundError", "OSError",
                                "FileNotFoundError", "RuntimeError", "AssertionError",
                                "AttributeError", "ValueError"):
            result["kind"] = data["kind"]
        if isinstance(data.get("module"), str) and re.fullmatch(
                r"[A-Za-z_][A-Za-z0-9_.]{0,127}", data["module"]):
            result["module"] = data["module"]
        libraries = data.get("libraries")
        if isinstance(libraries, list) and len(libraries) <= 16 and all(
                isinstance(x, str) and re.fullmatch(r"lib[A-Za-z0-9_.+-]{1,120}\.so(?:\.[0-9]+)*", x)
                for x in libraries):
            result["libraries"] = libraries
        for flag in ("missing_shared_object", "undefined_symbol"):
            if type(data.get(flag)) is bool:
                result[flag] = data[flag]
        return result
    except (ValueError, TypeError, OSError):
        return {}


def read_metadata_output(writable):
    out = writable / "out"
    require(out.is_dir() and not out.is_symlink(), "invalid metadata output directory")
    dirs = list(out.iterdir())
    require(len(dirs) == 1 and dirs[0].is_dir() and not dirs[0].is_symlink()
            and dirs[0].name.endswith(".dist-info"), "ambiguous metadata output")
    path = dirs[0] / "METADATA"
    require(path.is_file() and not path.is_symlink() and
            0 < path.stat().st_size <= inventory.MAX_METADATA, "invalid build metadata")
    raw = path.read_bytes()
    message = BytesParser().parsebytes(raw)
    require(not message.defects and message.get_all("Name") == ["vllm"] and
            message.get_all("Version") == [METADATA_VERSION], "unexpected actual metadata identity")
    return {"name": "vllm", "version": METADATA_VERSION,
            "requires_dist": inventory.metadata_requirements(message),
            "provides_extra": sorted(canonicalize_name(v)
                                     for v in message.get_all("Provides-Extra", [])),
            "requires_python": message.get("Requires-Python"),
            "raw_metadata_sha256": hashlib.sha256(raw).hexdigest()}


def vllm_metadata_probe(graph, patched, selector, source, revision, env, work):
    if selector is None:
        return {"status": "BLOCKED_SELECTOR_WHEEL_REQUIRED", "actual_setup_executed": False}
    inputs = work / "vllm-build-inputs"
    inputs.mkdir(mode=0o700)
    shutil.copyfile(selector, inputs / selector.name)
    exact_snapshot(source, revision, inputs / "source.tar")
    (inputs / "metadata_probe.py").write_text(METADATA_PROBE)
    selected = {}
    expanded = 0
    cases = []
    for version, choice in ((graph["setuptools"]["version"], graph["setuptools"]),
                            (cpu.PATCHED, patched)):
        rows = build_input_rows({**graph, "setuptools": choice},
                                actual_metadata_roots(version), env)
        cases.append((version, rows))
        for row in rows.values():
            key = row["file"]
            require(key not in selected or selected[key]["artifact_sha256"] ==
                    row["artifact_sha256"], "conflicting build artifact")
            selected[key] = row
    require(sum(r["size"] for r in selected.values()) <= MAX_INPUT_BYTES,
            "paired metadata input budget")
    for name, row in sorted(selected.items()):
        path = inputs / name
        if not path.exists():
            setuptools_research.get_archive(row, inputs)
        require(path.stat().st_size == row["size"] and archives.sha(path) ==
                row["artifact_sha256"], "metadata build input identity changed")
        with zipfile.ZipFile(path) as z:
            members = z.infolist()
            size = sum(m.file_size for m in members)
            require(len(members) <= archives.MAX_MEMBERS and size <= archives.MAX_UNPACKED,
                    "metadata build input expansion limit")
            expanded += size
        cpu.verify_wheel(row, path)
    if expanded > MAX_EXPANDED or shutil.disk_usage(work).free < 2 * expanded + 1024**3:
        return {"status": "HOST_DISK_BUDGET_BLOCKED", "verified_build_wheels": len(selected),
                "expanded_bytes": expanded, "actual_setup_executed": False}
    results = []
    for version, rows in cases:
        writable = work / ("vllm-metadata-" + version)
        writable.mkdir(mode=0o700)
        for name in ("home", "out", "tmp"):
            (writable / name).mkdir()
        requirements = inputs / ("requirements-" + version + ".txt")
        lines = []
        for name, row in sorted(rows.items()):
            extras = "[" + ",".join(row["selected_extras"]) + "]" if row["selected_extras"] else ""
            lines.append(name + extras + "==" + row["version"] +
                         " --hash=sha256:" + row["artifact_sha256"])
        requirements.write_text("\n".join(lines) + "\n")
        run, evidence = cpu.isolated_runner(inputs, writable, profile="metadata")
        record = {"setuptools_version": version, "build_input_count": len(rows), **evidence}
        if run is None:
            results.append(record)
            continue
        try:
            rc = run(["-I", "-m", "pip", "--isolated", "install", "--no-index",
                      "--only-binary=:all:", "--require-hashes", "--ignore-installed",
                      "--no-compile", "--no-cache-dir", "--find-links=/inputs",
                      "--target=/work/site", "-r", "/inputs/" + requirements.name], 300)
            if rc:
                record.update(status="OFFLINE_BUILD_INPUT_INSTALL_FAILED", exit=rc)
            else:
                rc = run(["-I", "-S", "/inputs/metadata_probe.py", version,
                          os.readlink("/proc/self/ns/net")], 240)
                if rc:
                    record.update(status="ACTUAL_METADATA_PROBE_FAILED", exit=rc,
                                  phase=safe_phase(writable),
                                  import_diagnostic=read_import_diagnostic(writable))
                else:
                    record.update(status="ACTUAL_VLLM_METADATA_PASS_NOT_NATIVE_BUILD",
                                  metadata=read_metadata_output(writable))
        except ERRORS as exc:
            record.update(status="ACTUAL_METADATA_PROBE_BLOCKED", error_kind=type(exc).__name__,
                          phase=safe_phase(writable), reason=safe_build_error(exc))
        finally:
            shutil.rmtree(writable)
        results.append(record)
    passed = len(results) == 2 and all(
        r.get("status") == "ACTUAL_VLLM_METADATA_PASS_NOT_NATIVE_BUILD" for r in results)
    equal = passed and all(results[0]["metadata"][k] == results[1]["metadata"][k]
                           for k in archives.FIELDS)
    return {"status": "PAIRED_ACTUAL_METADATA_PASS_NOT_NATIVE_BUILD" if equal
            else "ACTUAL_METADATA_REVIEW_REQUIRED", "results": results,
            "actual_metadata_equal": equal, "native_build_performed": False,
            "source_snapshot_sha256": archives.sha(inputs / "source.tar"),
            "site_initialization": "verified_target_site_addsitedir",
            "explicit_target_before_import": "gfx1030"}


def native_build_manifest(graph, env, selector_available):
    roots = metadata_build_roots(cpu.PATCHED) + [
        Requirement("apache-tvm-ffi==" + native.FFI), Requirement("pip")]
    rows = build_input_rows(graph, roots, env)
    unresolved = [] if selector_available else ["rocm"]
    return {"schema": 1, "approval": "NOT_APPROVED",
            "status": "NATIVE_BUILD_INPUT_IDENTITIES_RESEARCH_ONLY" if not unresolved
            else "NATIVE_BUILD_INPUTS_BLOCKED_SELECTOR_REQUIRED",
            "unresolved": unresolved, "compiler_arm": "torch_matched",
            "artifacts": [row for name, row in sorted(rows.items()) if name not in unresolved],
            "metadata_closure_validated": True, "native_abi_qualified": False}


def safe_build_error(exc):
    # Report only a fixed vocabulary; arbitrary exceptions may contain paths
    # or upstream text.
    allowed = {
        "invalid tracked source snapshot", "incomplete actual build source",
        "source snapshot too large", "invalid source revision",
        "missing build dependency", "incompatible build dependency",
        "unexpected build-only package", "build-only input budget exceeded",
        "conflicting build artifact", "paired metadata input budget",
        "metadata build input identity changed",
        "metadata build input expansion limit", "wheel identity mismatch",
        "strict wheel or sidecar validation failed", "wheel metadata differs from graph",
        "ambiguous metadata output", "invalid metadata output directory",
        "invalid build metadata", "unexpected actual metadata identity",
    }
    return str(exc) if str(exc) in allowed else "OTHER_BUILD_REVIEW_ERROR"


def run_followup(graphs, source, revision, catalog, env, work, selector_path=None):
    # A separate catalog budget for this stage is supplied by the caller.
    result = {"approval": "NOT_APPROVED", "production_pins_changed": False,
              "native_abi_qualified": False}
    try:
        result["native_source_recipe"] = native.hosted_prepare(catalog, work)
    except ERRORS as exc:
        result["native_source_recipe"] = {"status": "SOURCE_RECIPE_BLOCKED",
                                          "error_kind": type(exc).__name__}
    patched = verify_alternative(catalog, "setuptools", cpu.PATCHED, cpu.PATCHED_SHA, work)
    ffi = verify_alternative(catalog, stage1.FFI, native.FFI, FFI_SHA, work)
    built = selector_row(graphs["torch_matched"]["rocm"], selector_path) if selector_path else None
    selected, reports = research_graphs(graphs, source, env,
                                        {"setuptools": patched, stage1.FFI: ffi}, built)
    result["closures"] = reports
    try:
        result["native_build_inputs"] = native_build_manifest(
            selected["torch_matched"], env, built is not None)
    except ERRORS as exc:
        result["native_build_inputs"] = {
            "status": "NATIVE_BUILD_INPUT_REVIEW_BLOCKED",
            "approval": "NOT_APPROVED", "error_kind": type(exc).__name__,
            "reason": safe_build_error(exc)}
    result["graph_comparison"] = screen.compare_graphs(
        selected["torch_matched"], selected["historical_simulated_exception"])
    result["graph_comparison"]["both_metadata_comparators_present"] = True
    result["graph_comparison"]["both_graphs_resolved"] = not any(
        r["unresolved"] for r in reports.values())
    result["graph_comparison"]["both_artifact_graphs_complete"] = result["graph_comparison"]["both_graphs_resolved"]
    # Only public upstream identities are sent. The rejected original DLPack
    # version is a comparator, not a selected or approved binary artifact.
    queries = screen.query_inventory({"packages": []}, {"packages": []}, selected)
    result["advisories"] = screen.screen(queries)
    result["advisory_summary"] = {
        "queries": len(result["advisories"]),
        "completed": sum(r["status"] == "QUERIED" for r in result["advisories"]),
        "matches": [{"name": r["name"], "version": r["query_version"],
                     "ids": r["advisory_ids"]} for r in result["advisories"] if r["advisory_ids"]],
        "coverage": "PyPI identities and public version comparators only"}
    try:
        base = {**graphs["torch_matched"], **({"rocm": built} if built else {})}
        result["actual_vllm_metadata"] = vllm_metadata_probe(
            base, patched, selector_path, source, revision, env, work)
    except ERRORS as exc:
        result["actual_vllm_metadata"] = {"status": "ACTUAL_METADATA_RESEARCH_BLOCKED",
                                          "error_kind": type(exc).__name__,
                                          "reason": safe_build_error(exc)}
    return result
