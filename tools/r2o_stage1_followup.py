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
METEOR_VERSION = "3.13.0"
METEOR_SHA = "2cebda4463266ab9fa4cb7d6131412c4d3f3e99575a324b26e14648a8c7f196d"
METEOR_COMMIT = "bdfa9aea7d3fc5b83f776465f6f19f447631c641"
METEOR_BLOBS = {"meteorjson/__init__.py": "e083f7e3e0483429630706554d67f30015eccd11",
                "meteorjson/__init__.pyi": "9804cee53a5248f62bba23d7c3d07a151c701ff4"}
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


def research_graphs(graphs, source, env, replacements, selector=None, dlpack=None,
                    meteor=None):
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
        if meteor is not None:
            roots = patched_roots(closure.root_requirements(source, compiler), env)
            require_json_migration(roots, graph, meteor, env)
            graph.pop("orjson")
            graph["meteorjson"] = meteor
        else:
            roots = patched_roots(closure.frozen_root_requirements(source, compiler), env)
            if "orjson" in graph:
                unresolved["orjson"] = "DISCLOSED_UNPATCHED_PACKAGE_EXCLUDED"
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
            "production_requirements_changed": False,
            "current_json_root_compared": meteor is not None,
            "json_migration_research_only": meteor is not None,
            "known_security_blockers": ["orjson_unpatched_disclosure_2026_12_10"]
            if "orjson" in graph else []}
        selected[scope] = graph
    return selected, reports


def require_json_migration(roots, graph, meteor, env):
    selected = [r for r in roots if closure.identifier(r)[0] == "meteorjson"]
    require(len(selected) == 1 and str(selected[0].specifier) == "<4,>=3.13.0"
            and not selected[0].url and not selected[0].extras and not selected[0].marker
            and not any(closure.identifier(r)[0] == "orjson" for r in roots),
            "unexpected current JSON requirement")
    require("orjson" in graph and "meteorjson" not in graph and
            "meteorjson-orjson" not in graph and not stage1.incoming(graph, "orjson", env),
            "unresolved transitive JSON migration")
    require(meteor["name"] == "meteorjson" and meteor["version"] == METEOR_VERSION
            and meteor["artifact_sha256"] == METEOR_SHA and not meteor["selected_extras"]
            and not list(closure.active_requirements(meteor["requires_dist"], [], env)),
            "unexpected MeteorJSON candidate")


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
import traceback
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
def capture_failure(exc):
    diagnostic = {"kind": type(exc).__name__}
    module = getattr(exc, "name", None)
    if isinstance(module, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,127}", module):
        diagnostic["module"] = module
    text = str(exc)
    sonames = re.findall(r"\b(lib[A-Za-z0-9_.+-]{1,120}\.so(?:\.[0-9]+)*)(?=[:\s,\x27\x22]|$)", text)
    diagnostic["libraries"] = sorted(set(sonames))[:16]
    diagnostic["missing_shared_object"] = "cannot open shared object file" in text
    diagnostic["undefined_symbol"] = "undefined symbol" in text
    diagnostic["source_frames"] = [
        {"file": frame.filename.removeprefix("/work/source/"), "line": frame.lineno}
        for frame in traceback.extract_tb(exc.__traceback__)
        if frame.filename in ("/work/source/setup.py", "/work/source/tools/build_rust.py",
                              "/work/source/vllm/envs.py")][-12:]
    diagnostic["categories"] = [name for name, pattern in (
        ("SCM_VERSION", r"setuptools.scm|unable to detect version|version control"),
        ("DISTUTILS", r"distutils|_distutils_hack"),
        ("MISSING_SDK", r"rocm_sdk_devel|ROCM_HOME|ROCm SDK"),
        ("METADATA_CONFIG", r"pyproject.toml|invalid config|license.files"),
        ("MISSING_FILE", r"No such file or directory"),
        ("PACKAGE_DISCOVERY", r"multiple top.level packages|package discovery"),
        ("INVALID_COMMAND", r"invalid command|error in .* setup command"),
        ("PKG_RESOURCES", r"pkg_resources")) if re.search(pattern, text, re.I)]
    Path("/work/diagnostic.json").write_text(json.dumps(diagnostic))

phase("IMPORT_TORCH")
try:
    import torch
    assert torch.__version__ == "2.13.0+rocm10.1.0"
    assert torch.version.hip is not None and torch.version.cuda is None
except BaseException as exc:
    capture_failure(exc)
    raise
phase("IMPORT_BUILD_BACKEND")
try:
    from setuptools import build_meta
    import setuptools_scm
    import setuptools_rust
except BaseException as exc:
    capture_failure(exc)
    raise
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
phase("IMPORT_CPP_EXTENSION")
try:
    from torch.utils import cpp_extension
except BaseException as exc:
    capture_failure(exc)
    raise
phase("ACTUAL_SETUP_METADATA")
try:
    result = build_meta.prepare_metadata_for_build_wheel("/work/out")
    assert result == "vllm-0.0.0+r2o.metadata.research.dist-info"
    metadata = Path("/work/out") / result / "METADATA"
    assert metadata.is_file() and not metadata.is_symlink()
    Path("/work/backend-result.json").write_text(json.dumps({"dist_info": result}))
except BaseException as exc:
    capture_failure(exc)
    raise
phase("METADATA_WRITTEN")
'''


def safe_phase(writable):
    path = writable / "phase.json"
    if path.is_file() and not path.is_symlink() and path.stat().st_size <= 1024:
        try:
            phase = json.loads(path.read_text())["phase"]
            if phase in ("IMPORT_TORCH", "IMPORT_BUILD_BACKEND", "IMPORT_CPP_EXTENSION",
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
                                "AttributeError", "ValueError", "TypeError", "LookupError",
                                "SystemExit", "DistutilsError", "InvalidConfigError",
                                "PackageDiscoveryError", "SyntaxError"):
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
        frames = data.get("source_frames")
        if isinstance(frames, list) and len(frames) <= 12 and all(
                isinstance(frame, dict) and set(frame) == {"file", "line"}
                and frame["file"] in ("setup.py", "tools/build_rust.py", "vllm/envs.py")
                and type(frame["line"]) is int and 0 < frame["line"] < 10000
                for frame in frames):
            result["source_frames"] = frames
        categories = data.get("categories")
        if isinstance(categories, list) and len(categories) <= 8 and all(
                name in ("SCM_VERSION", "DISTUTILS", "MISSING_SDK", "METADATA_CONFIG",
                         "MISSING_FILE", "PACKAGE_DISCOVERY", "INVALID_COMMAND", "PKG_RESOURCES")
                for name in categories):
            result["categories"] = categories
        return result
    except (ValueError, TypeError, OSError, AttributeError):
        return {}


def read_metadata_message(path):
    require(path.is_file() and not path.is_symlink() and
            0 < path.stat().st_size <= inventory.MAX_METADATA, "invalid build metadata")
    raw = path.read_bytes()
    message = BytesParser().parsebytes(raw)
    require(not message.defects and message.get_all("Name") == ["vllm"] and
            message.get_all("Version") == [METADATA_VERSION], "unexpected actual metadata identity")
    return raw, message


def read_metadata_output(writable):
    """Use the backend's exact PEP 517 return value, not a directory count.

    Both reviewed setuptools backends use dist_info --keep-egg-info and
    intentionally retain an egg-info sibling. Permit only that reviewed
    layout, independently validate its identity, and reject aliases,
    symlinks, unexpected entries or multiple dist-info directories.
    """
    out = writable / "out"
    require(out.is_dir() and not out.is_symlink(), "invalid metadata output directory")
    expected = "vllm-" + METADATA_VERSION + ".dist-info"
    receipt = writable / "backend-result.json"
    require(receipt.is_file() and not receipt.is_symlink() and
            0 < receipt.stat().st_size <= 1024, "invalid metadata backend receipt")
    data = json.loads(receipt.read_text(), object_pairs_hook=closure.lock.unique_object)
    require(data == {"dist_info": expected}, "invalid metadata backend receipt")
    siblings = {"vllm.egg-info", "vllm-" + METADATA_VERSION + ".egg-info"}
    entries = list(out.iterdir())
    require(1 <= len(entries) <= 2 and all(
        p.is_dir() and not p.is_symlink() and
        (p.name == expected or p.name in siblings) for p in entries)
        and any(p.name == expected for p in entries), "ambiguous metadata output")
    for p in entries:
        if p.name in siblings:
            read_metadata_message(p / "PKG-INFO")
    raw, message = read_metadata_message(out / expected / "METADATA")
    require(len(message.get_all("Requires-Python", [])) <= 1,
            "invalid build metadata")
    return {"name": "vllm", "version": METADATA_VERSION,
            "requires_dist": inventory.metadata_requirements(message),
            "provides_extra": sorted(canonicalize_name(v)
                                     for v in message.get_all("Provides-Extra", [])),
            "requires_python": message.get("Requires-Python"),
            "raw_metadata_sha256": hashlib.sha256(raw).hexdigest(),
            "backend_return_verified": True,
            "retained_egg_info_observed": len(entries) == 2}


def disk_requirement(expanded, largest, sdk_expansion=0):
    """Sequential arms share immutable inputs and never coexist on disk.

    Wheel archives are already on disk at the check. Allow the entire
    installed closure, worst single-wheel/SDK scratch, and a GiB reserve.
    The private tmp and final site directories are on the same filesystem.
    """
    require(0 <= largest <= expanded <= MAX_EXPANDED and
            0 <= sdk_expansion <= 8 * 1024**3, "invalid storage budget")
    return expanded + max(largest, sdk_expansion) + 1024**3


def sdk_expansion_bytes(wheel):
    """Measure the exact nested development archive without extracting it."""
    with zipfile.ZipFile(wheel) as z:
        _, files = closure.lock.archive_inventory(z)
        nested = [m for name, m in files.items()
                  if re.fullmatch(r"rocm_sdk_devel/_devel\.tar(?:\.xz|\.gz)?", name)]
        require(len(nested) <= 1, "ambiguous ROCm SDK development archive")
        if not nested:
            return 0
        total, count = 0, 0
        with z.open(nested[0]) as stream, tarfile.open(fileobj=stream, mode="r|*") as archive:
            for member in archive:
                count += 1
                require(count <= archives.MAX_MEMBERS and
                        (member.isfile() or member.isdir() or member.issym() or member.islnk()) and
                        0 <= member.size <= 8 * 1024**3 - total,
                        "ROCm SDK development expansion limit")
                if member.isfile():
                    total += member.size
        return total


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
    sizes = {}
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
            sizes[name] = size
        cpu.verify_wheel(row, path)
    per_arm = [[sizes[r["file"]] for r in rows.values()] for _, rows in cases]
    installed_peak = max(sum(values) for values in per_arm)
    largest = max(max(values) for values in per_arm)
    free = shutil.disk_usage(work).free
    required = disk_requirement(installed_peak, largest) if installed_peak <= MAX_EXPANDED else None
    if required is None or free < required:
        return {"status": "HOST_DISK_BUDGET_BLOCKED", "verified_build_wheels": len(selected),
                "expanded_bytes": expanded, "per_arm_installed_bytes": installed_peak,
                "largest_wheel_expanded_bytes": largest, "required_free_bytes": required,
                "observed_free_bytes": free, "actual_setup_executed": False}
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
    snapshot_sha = archives.sha(inputs / "source.tar")
    shutil.rmtree(inputs)
    return {"status": "PAIRED_ACTUAL_METADATA_PASS_NOT_NATIVE_BUILD" if equal
            else "ACTUAL_METADATA_REVIEW_REQUIRED", "results": results,
            "actual_metadata_equal": equal, "native_build_performed": False,
            "source_snapshot_sha256": snapshot_sha,
            "site_initialization": "verified_target_site_addsitedir",
            "explicit_target_before_import": "gfx1030"}


def native_addon_roots():
    # Host-side DLPack compilation does not build vLLM, torchvision or
    # torchaudio, or execute device kernels. Preserve exact ROCm SDK target
    # headers/libraries and the real Torch-matched compiler dependency.
    return [Requirement(raw) for raw in (
        "setuptools==" + cpu.PATCHED, "wheel==0.48.0", "packaging>=24.2",
        "torch==" + native.TORCH, "triton==" + closure.MATCHED,
        "rocm[libraries,devel,device-gfx1030]==10.1.0",
        "rocm-bootstrap==" + closure.RESEARCH_BOOTSTRAP,
        "apache-tvm-ffi==" + native.FFI, "pip")]


def native_build_manifest(graph, env, selector_available, full=False):
    roots = (metadata_build_roots(cpu.PATCHED) + [
        Requirement("apache-tvm-ffi==" + native.FFI), Requirement("pip")]
        if full else native_addon_roots())
    rows = build_input_rows(graph, roots, env)
    unresolved = [] if selector_available else ["rocm"]
    return {"schema": 1, "approval": "NOT_APPROVED",
            "status": "NATIVE_BUILD_INPUT_IDENTITIES_RESEARCH_ONLY" if not unresolved
            else "NATIVE_BUILD_INPUTS_BLOCKED_SELECTOR_REQUIRED",
            "unresolved": unresolved, "compiler_arm": "torch_matched",
            "scope": "full_vllm_build" if full else "host_dlpack_addon_only",
            "roots": [str(r) for r in roots],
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
        "invalid metadata backend receipt",
        "invalid build metadata", "unexpected actual metadata identity",
        "native recipe plan changed", "native build input budget",
        "native build archive identity changed", "native build archive expansion limit",
        "native build expansion budget", "native output directory invalid",
        "native output inventory invalid", "native source identity absent",
        "native output build manifest mismatch", "native compiler or input manifest identity mismatch",
        "native ELF dependency declaration differs", "unexpected native HIP version",
        "native identity schema mismatch", "invalid native build digest",
    }
    return str(exc) if str(exc) in allowed else "OTHER_BUILD_REVIEW_ERROR"


# The genuine ROCm native source build uses a private venv with normal site
# processing. The input directory is read-only and contains no repository,
# credentials, host libraries or other wheelhouse content.
NATIVE_LAUNCH = r'''
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def phase(value):
    Path("/work/native-phase.json").write_text(json.dumps({"phase": value}))


def diagnostic(text, code):
    libs = sorted(set(re.findall(r"\b(lib[A-Za-z0-9_.+-]{1,120}\.so(?:\.[0-9]+)*)(?=[:\s,\x27\x22]|$)", text)))[:16]
    headers = sorted(set(re.findall(r"fatal error: ([A-Za-z0-9_./+-]{1,160}): No such file", text)))[:16]
    headers = [h for h in headers if not h.startswith("/") and ".." not in h.split("/")]
    return {"exit": code, "libraries": libs, "missing_headers": headers,
            "missing_shared_object": "cannot open shared object file" in text,
            "undefined_symbol": "undefined symbol" in text or "undefined reference" in text,
            "compiler_error": "error:" in text,
            "oom_indicator": "Killed" in text or "out of memory" in text.lower()}


def run(args, phase_name, timeout):
    phase(phase_name)
    p = subprocess.run(args, capture_output=True, timeout=timeout)
    if p.returncode:
        # Do not export raw package/compilation logs or repository paths.
        text = (p.stdout[-262144:] + p.stderr[-262144:]).decode("utf-8", errors="replace")
        Path("/work/native-diagnostic.json").write_text(json.dumps(diagnostic(text, p.returncode)))
        raise SystemExit(1)


def main():
    assert os.getuid() != 0 and os.readlink("/proc/self/ns/net") != sys.argv[1]
    assert not any(Path(p).exists() for p in ("/dev/kfd", "/dev/dri", "/var/run/docker.sock"))
    os.environ.update(ROCM_SDK_TARGET_FAMILY="gfx1030", TVM_FFI_DISABLE_TORCH_C_DLPACK="1")
    venv = Path("/work/venv/bin/python")
    run([sys.executable, "-I", "-m", "venv", "--without-pip", "/work/venv"],
        "CREATE_VENV", 60)
    run([sys.executable, "-I", "-m", "pip", "--python", str(venv), "--isolated",
         "install", "--no-index", "--only-binary=:all:", "--require-hashes",
         "--no-compile", "--no-cache-dir", "--find-links=/inputs/wheels",
         "-r", "/inputs/native-requirements.txt"], "INSTALL_EXACT_INPUTS", 360)
    recipe = Path("/work/recipe")
    shutil.copytree("/inputs/recipe", recipe)
    manifest = Path("/inputs/native-manifest.json")
    plan = recipe / "r2o-source-plan.json"
    compiler = Path("/usr/bin/c++").resolve(strict=True)
    assert compiler.is_file() and os.access(compiler, os.X_OK)
    tool_version = subprocess.check_output([str(compiler), "-dumpfullversion"],
                                          text=True, timeout=10).strip()
    assert re.fullmatch(r"[0-9]+(?:\.[0-9]+){0,3}", tool_version)
    phase("RESOLVE_SDK")
    # Use the exact vendor API, not a guessed path or fake ROCm installation.
    run([str(venv), "-I", "-c",
         "import json, pathlib; import torch; "
         "assert torch.__version__=='2.13.0+rocm10.1.0' and torch.version.hip is not None; "
         "from rocm_sdk._devel import get_devel_root; "
         "root=pathlib.Path(get_devel_root()).resolve(strict=True); "
         "assert root.is_relative_to(pathlib.Path('/work/venv')); "
         "pathlib.Path('/work/sdk-root.json').write_text(json.dumps({'root':str(root),"
         "'hip_version':torch.version.hip,'cxx11abi':bool(torch.compiled_with_cxx11_abi())}))"],
        "IMPORT_TORCH_AND_RESOLVE_SDK", 180)
    sdk = json.loads(Path("/work/sdk-root.json").read_text())
    rocm = Path(sdk["root"])
    assert rocm.is_dir() and rocm.resolve().is_relative_to(Path("/work/venv"))
    identity = {"compiler_sha256": sha(compiler), "compiler_version": tool_version,
                "manifest_sha256": sha(manifest), "source_plan_sha256": sha(plan),
                "hip_version": sdk["hip_version"], "cxx11abi": sdk["cxx11abi"]}
    Path("/work/toolchain.json").write_text(json.dumps(identity))
    run([str(venv), "-I", str(recipe / "build_rocm.py"),
         "--compiler", str(compiler), "--compiler-sha256", identity["compiler_sha256"],
         "--rocm-home", str(rocm), "--build-input-manifest", str(manifest),
         "--build-input-manifest-sha256", identity["manifest_sha256"],
         "--source-plan-sha256", identity["source_plan_sha256"],
         "--wheelhouse", "/inputs/wheels", "--output", "/work/native-out"],
        "COMPILE_NATIVE_WHEEL", 600)
    phase("NATIVE_WHEEL_WRITTEN")


if __name__ == "__main__":
    main()
'''


def native_diagnostic(writable):
    result = {}
    for filename, key, limit in (("native-phase.json", "phase", 1024),
                                ("native-diagnostic.json", "diagnostic", 4096),
                                ("toolchain.json", "toolchain", 4096)):
        p = writable / filename
        if not p.is_file() or p.is_symlink() or p.stat().st_size > limit:
            continue
        try:
            d = json.loads(p.read_text(), object_pairs_hook=closure.lock.unique_object)
            if key == "phase":
                if d.get("phase") in ("CREATE_VENV", "INSTALL_EXACT_INPUTS", "RESOLVE_SDK",
                                     "IMPORT_TORCH_AND_RESOLVE_SDK", "COMPILE_NATIVE_WHEEL",
                                     "NATIVE_WHEEL_WRITTEN"):
                    result[key] = d["phase"]
            elif key == "toolchain":
                if all(isinstance(d.get(x), str) and re.fullmatch(r"[0-9a-f]{64}", d[x]) for x in
                       ("compiler_sha256", "manifest_sha256", "source_plan_sha256")) and isinstance(
                           d.get("compiler_version"), str) and re.fullmatch(
                        r"[0-9]+(?:\.[0-9]+){0,3}", d["compiler_version"]) and isinstance(
                            d.get("hip_version"), str) and re.fullmatch(
                        r"[0-9]+(?:\.[0-9]+){1,3}(?:[A-Za-z0-9.+_-]{0,80})?", d["hip_version"]
                        ) and type(d.get("cxx11abi")) is bool:
                    result[key] = {x: d[x] for x in ("compiler_sha256", "manifest_sha256",
                                                   "source_plan_sha256", "compiler_version",
                                                   "hip_version", "cxx11abi")}
            else:
                safe = {}
                if type(d.get("exit")) is int and -255 <= d["exit"] <= 255:
                    safe["exit"] = d["exit"]
                for flag in ("missing_shared_object", "undefined_symbol", "compiler_error",
                             "oom_indicator"):
                    if type(d.get(flag)) is bool:
                        safe[flag] = d[flag]
                for field, pattern in (("libraries", r"lib[A-Za-z0-9_.+-]{1,120}\.so(?:\.[0-9]+)*"),
                                       ("missing_headers", r"[A-Za-z0-9_][A-Za-z0-9_./+-]{0,159}")):
                    values = d.get(field)
                    if isinstance(values, list) and len(values) <= 16 and all(
                            isinstance(v, str) and re.fullmatch(pattern, v)
                            and ".." not in v.split("/") for v in values):
                        safe[field] = values
                result[key] = safe
        except (ValueError, KeyError, TypeError, OSError, AttributeError):
            continue
    return result


def native_compile_trial(manifest, recipe_report, selector, work):
    if selector is None or manifest.get("status") != "NATIVE_BUILD_INPUT_IDENTITIES_RESEARCH_ONLY":
        return {"status": "NATIVE_INPUT_MANIFEST_REQUIRED", "approval": "NOT_APPROVED"}, None
    if recipe_report.get("status") != "PREPARED_SOURCE_NOT_BUILT":
        return {"status": "NATIVE_SOURCE_RECIPE_REQUIRED", "approval": "NOT_APPROVED"}, None
    inputs = work / "native-compile-inputs"
    writable = work / "native-compile-work"
    inputs.mkdir(mode=0o700)
    writable.mkdir(mode=0o700)
    try:
        return _native_compile_trial(manifest, recipe_report, selector, work, inputs, writable)
    finally:
        shutil.rmtree(writable)
        shutil.rmtree(inputs)


# Bounded inert ELF audit of the exact, already validated native build
# wheelhouse. This inventories host dependencies, not a vulnerability verdict.
MAX_ELF_FILES = 384
MAX_ELF_BYTES = 3 * 1024**3
MAX_ELF_FILE = 768 * 1024**2


def parse_dynamic_section(raw):
    require(len(raw) <= 1024**2, "ELF dynamic output budget")
    needed, sonames, search = set(), set(), []
    for line in raw.decode("ascii", errors="replace").splitlines():
        if "(NEEDED)" in line or "(SONAME)" in line:
            match = re.search(r"\[([^\]]+)\]", line)
            require(match is not None and stage1.SONAME.fullmatch(match[1]),
                    "invalid ELF dynamic library name")
            (needed if "(NEEDED)" in line else sonames).add(match[1])
        elif "(RPATH)" in line or "(RUNPATH)" in line:
            match = re.search(r"\[([^\]]*)\]", line)
            require(match is not None and len(match[1]) <= 8192,
                    "invalid ELF search path")
            # Paths themselves are not returned, only safety observations.
            search.extend(match[1].split(":"))
    require(len(sonames) <= 1, "ambiguous ELF SONAME")
    return {"needed": sorted(needed), "sonames": sorted(sonames),
            "search_path_entries": len(search),
            "absolute_or_empty_search_path": any(not x or x.startswith("/") for x in search),
            "cwd_relative_search_path": any(x and not x.startswith(("/", "$ORIGIN", "${ORIGIN}"))
                                            for x in search)}


def inventory_native_inputs(rows, wheels, work):
    import struct
    import time

    report = {"status": "NATIVE_ELF_INVENTORY_RESEARCH_ONLY", "packages": [],
              "host_elf_count": 0, "host_elf_inspected": 0,
              "gpu_elf_count": 0, "other_elf_count": 0,
              "nested_archive_count": 0, "inspected_bytes": 0}
    providers, needs = set(), set()
    deadline = time.monotonic() + 120
    temp = work / "native-elf-audit-object"
    for row in rows:
        package = {"name": row["name"], "version": row["version"],
                   "wheel_sha256": row["artifact_sha256"], "host_objects": [],
                   "host_elf_count": 0, "gpu_elf_count": 0,
                   "other_elf_count": 0, "nested_archives": 0, "uninspected": 0}
        with zipfile.ZipFile(wheels / row["file"]) as z:
            _, members = closure.lock.archive_inventory(z)
            require(len(members) <= archives.MAX_MEMBERS, "ELF member budget")
            for name, member in sorted(members.items()):
                if name.endswith((".tar", ".tar.gz", ".tar.xz", ".tar.zst", ".tgz", ".zip")):
                    package["nested_archives"] += 1
                with z.open(member) as stream:
                    header = stream.read(64)
                    if header[:4] != b"\x7fELF":
                        continue
                    if len(header) < 64 or header[4:7] != b"\x02\x01\x01":
                        package["other_elf_count"] += 1
                        continue
                    kind, machine = struct.unpack_from("<HH", header, 16)
                    if machine == 224:
                        package["gpu_elf_count"] += 1
                        continue
                    if machine != 62 or kind not in (2, 3):
                        package["other_elf_count"] += 1
                        continue
                    package["host_elf_count"] += 1
                    report["host_elf_count"] += 1
                    if (report["host_elf_inspected"] >= MAX_ELF_FILES
                            or member.file_size > MAX_ELF_FILE
                            or report["inspected_bytes"] + member.file_size > MAX_ELF_BYTES
                            or time.monotonic() >= deadline):
                        package["uninspected"] += 1
                        continue
                    try:
                        with temp.open("xb") as dest:
                            dest.write(header)
                            shutil.copyfileobj(stream, dest, length=1024**2)
                        require(temp.stat().st_size == member.file_size, "ELF copy size mismatch")
                        proc = subprocess.run(
                            ["/usr/bin/readelf", "-d", "--wide", str(temp)],
                            stdin=subprocess.DEVNULL, capture_output=True, timeout=10,
                            check=False, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"})
                        require(proc.returncode == 0, "ELF dynamic inspection failed")
                        record = parse_dynamic_section(proc.stdout)
                        # All names are relative members of exact public wheels.
                        record["member"] = name
                        record["sha256"] = archives.sha(temp)
                        providers.update(record["sonames"])
                        base = Path(name).name
                        if stage1.SONAME.fullmatch(base):
                            providers.add(base)
                        needs.update(record["needed"])
                        package["host_objects"].append(record)
                        report["host_elf_inspected"] += 1
                        report["inspected_bytes"] += member.file_size
                    except ERRORS:
                        package["uninspected"] += 1
                    finally:
                        temp.unlink(missing_ok=True)
        report["gpu_elf_count"] += package["gpu_elf_count"]
        report["other_elf_count"] += package["other_elf_count"]
        report["nested_archive_count"] += package["nested_archives"]
        if any(package[k] for k in ("host_elf_count", "gpu_elf_count",
                                     "other_elf_count", "nested_archives")):
            report["packages"].append(package)
    report["external_needed_not_observed_in_wheels"] = sorted(needs - providers)
    report["direct_cuda_needed"] = sorted(n for n in needs if stage1.CUDA.match(n))
    report["host_elf_inventory_complete"] = (
        report["host_elf_count"] == report["host_elf_inspected"])
    report["nested_archive_contents_inspected"] = False
    report["native_vulnerability_coverage_complete"] = False
    return report


def _native_compile_trial(manifest, recipe_report, selector, work, inputs, writable):
    for name in ("tmp", "home"):
        (writable / name).mkdir()
    wheels = inputs / "wheels"
    wheels.mkdir()
    shutil.copytree(work / "dlpack-source-recipe", inputs / "recipe")
    plan = inputs / "recipe" / "r2o-source-plan.json"
    require(archives.sha(plan) == recipe_report["source_plan_sha256"], "native recipe plan changed")
    rows = manifest["artifacts"]
    require(0 < len(rows) <= 100 and sum(r["size"] for r in rows) <= MAX_INPUT_BYTES,
            "native build input budget")
    initial_free = shutil.disk_usage(work).free
    archive_bytes = sum(r["size"] for r in rows)
    expanded = 0
    largest = 0
    sdk_expansion = 0
    lines = []
    for row in rows:
        path = wheels / row["file"]
        if row["name"] == "rocm":
            shutil.copyfile(selector, path)
        else:
            setuptools_research.get_archive(row, wheels)
        require(path.stat().st_size == row["size"] and archives.sha(path) ==
                row["artifact_sha256"], "native build archive identity changed")
        with zipfile.ZipFile(path) as z:
            members = z.infolist()
            size = sum(m.file_size for m in members)
            require(len(members) <= archives.MAX_MEMBERS and size <= archives.MAX_UNPACKED,
                    "native build archive expansion limit")
            expanded += size
            largest = max(largest, size)
        cpu.verify_wheel(row, path)
        if row["name"] == "rocm-sdk-devel":
            sdk_expansion = sdk_expansion_bytes(path)
        extras = "[" + ",".join(row["selected_extras"]) + "]" if row["selected_extras"] else ""
        lines.append(row["name"] + extras + "==" + row["version"] +
                     " --hash=sha256:" + row["artifact_sha256"])
    require(expanded <= MAX_EXPANDED, "native build expansion budget")
    try:
        elf_inventory = inventory_native_inputs(rows, wheels, work)
    except ERRORS as exc:
        elf_inventory = {"status": "NATIVE_ELF_INVENTORY_BLOCKED",
                         "error_kind": type(exc).__name__}
    required = disk_requirement(expanded, largest, sdk_expansion)
    free = shutil.disk_usage(work).free
    storage = {"expanded_bytes": expanded, "largest_wheel_expanded_bytes": largest,
               "sdk_nested_expansion_bytes": sdk_expansion,
               "input_archive_bytes": archive_bytes,
               "initial_free_bytes": initial_free,
               "minimum_initial_free_bytes": required + archive_bytes,
               "required_free_bytes": required, "observed_free_bytes": free,
               "additional_free_bytes_required": max(0, required - free)}
    if free < required:
        return {"status": "NATIVE_BUILD_DISK_BUDGET_BLOCKED", "verified_input_count": len(rows),
                **storage, "approval": "NOT_APPROVED", "elf_inventory": elf_inventory}, None
    (inputs / "native-manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
    (inputs / "native-requirements.txt").write_text("\n".join(lines) + "\n")
    (inputs / "launch.py").write_text(NATIVE_LAUNCH)
    common = {"approval": "NOT_APPROVED", "verified_input_count": len(rows),
              "manifest_sha256": archives.sha(inputs / "native-manifest.json"),
              "native_abi_qualified": False, **storage, "elf_inventory": elf_inventory}
    first, row = native_build_attempt(inputs, writable, work, plan, recipe_report, common)
    if row is None:
        return {**common, **first, "builds": [first], "reproducible": False}, None
    # Only proceed after a strict first output. Fresh venv and build directory,
    # identical guest paths, read-only inputs and immutable image. The first
    # writable tree can be deleted before the second to preserve disk budget.
    shutil.rmtree(writable)
    writable.mkdir(mode=0o700)
    for name in ("tmp", "home"):
        (writable / name).mkdir()
    second, repeat = native_build_attempt(inputs, writable, work, plan, recipe_report, common)
    same = native_reproducible(first, second) and row == repeat
    runtime = native_cpu_probe(inputs, writable, second["candidate"], common) if same else {
        "status": "BLOCKED_PAIRED_NATIVE_BUILD_REQUIRED", "approval": "NOT_APPROVED"}
    retained = False
    if same and runtime.get("status") == "NATIVE_CPU_RUNTIME_PASS_NOT_GPU_QUALIFICATION":
        try:
            candidate = second["candidate"]
            target_dir = work / "retained-native-candidate"
            target_dir.mkdir(mode=0o700)
            target = target_dir / candidate["file"]
            shutil.copyfile(writable / "native-out" / candidate["file"], target)
            require(archives.sha(target) == candidate["artifact_sha256"], "retained derivative changed")
            retained = True
        except ERRORS:
            retained = False
    return {**common, "status": "PAIRED_NATIVE_WHEEL_REPRODUCED_NOT_APPROVED" if same
            else "NATIVE_REPRODUCIBILITY_REVIEW_REQUIRED",
            "builds": [first, second], "reproducible": same,
            "candidate": first["candidate"] if same else None,
            "cpu_runtime": runtime, "private_candidate_retained": retained}, row if same else None


# The paired compilation result is independently verified on the host
# before executing any new derivative. This CPU probe deliberately uses
# the second isolated build's exact venv, not a deployment environment.
NATIVE_CPU_CHECKS = [
    "exact_installed_identities", "rocm_torch_abi_identity",
    "candidate_loader_import", "candidate_elf_export",
    "ffi_c_exchange_contiguous", "ffi_c_exchange_strided",
    "ffi_c_exchange_bf16", "ffi_c_exchange_lifetime",
]
NATIVE_CPU_PROBE = r'''
import ctypes
import gc
import hashlib
import importlib.metadata as md
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sandbox_checks():
    assert os.getuid() != 0 and os.readlink("/proc/self/ns/net") != sys.argv[1]
    assert not any(Path(p).exists() for p in ("/dev/kfd", "/dev/dri", "/var/run/docker.sock"))
    assert not any("TOKEN" in k or k.startswith("GITHUB_") for k in os.environ)


def main():
    sandbox_checks()
    venv = "/work/venv/bin/python"
    if sys.prefix != "/work/venv":
        # Candidate and every original input have already passed independent
        # archive checks. Resolve all requirements offline, not --no-deps.
        proc = subprocess.run([sys.executable, "-I", "-m", "pip", "--python", venv,
            "--isolated", "install", "--no-index", "--only-binary=:all:",
            "--require-hashes", "--no-cache-dir", "--no-compile",
            "--find-links=/inputs/wheels", "--find-links=/inputs/runtime-candidate",
            "-r", "/inputs/runtime-requirements.txt"], capture_output=True, timeout=180)
        if proc.returncode:
            raise SystemExit(11)
        os.execv(venv, [venv, "-I", "/inputs/runtime-probe.py", *sys.argv[1:]])
    assert sys.prefix == "/work/venv"
    os.environ.update(TVM_FFI_DISABLE_TORCH_C_DLPACK="1",
                      TVM_FFI_CACHE_DIR="/work/home/ffi-cpu-probe-cache",
                      ROCM_SDK_TARGET_FAMILY="gfx1030", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1")
    receipt = Path("/work/native-cpu-checks.json")
    checks = []
    def passed(name):
        checks.append(name)
        receipt.write_text(json.dumps({"checks": checks}))
    manifest = json.loads(Path("/inputs/native-manifest.json").read_text())
    candidate = json.loads(Path("/inputs/runtime-candidate.json").read_text())
    expected = {r["name"]: r["version"] for r in manifest["artifacts"]}
    expected[candidate["name"]] = candidate["version"]
    observed = {}
    for dist in md.distributions():
        name = re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
        assert name not in observed
        observed[name] = dist.version
    assert observed == expected
    passed("exact_installed_identities")
    import torch
    assert torch.__version__ == "2.13.0+rocm10.1.0"
    assert torch.version.cuda is None and torch.version.hip == candidate["hip_version"]
    assert bool(torch.compiled_with_cxx11_abi()) is candidate["cxx11abi"]
    assert not torch.cuda.is_initialized()
    passed("rocm_torch_abi_identity")
    # A failed prebuilt extension must never be silently replaced by a
    # cached or freshly JIT-compiled library in this research process.
    def deny_jit(event, args):
        if event in ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn",
                     "os.fork", "os.forkpty", "socket.connect"):
            raise RuntimeError("native CPU probe prohibits subprocess/network fallback")
    sys.addaudithook(deny_jit)
    import torch_c_dlpack_ext
    import tvm_ffi
    from tvm_ffi import _optional_torch_c_dlpack as loader
    assert md.version("apache-tvm-ffi") == "0.1.16"
    library = Path(torch_c_dlpack_ext.__file__).parent / "libtorch_c_dlpack_addon_torch213-rocm.so"
    assert library.is_file() and not library.is_symlink()
    assert library.resolve().is_relative_to(Path("/work/venv"))
    assert sha(library) == candidate["library_sha256"]
    passed("candidate_loader_import")
    lib = ctypes.CDLL(str(library), mode=os.RTLD_NOW | os.RTLD_LOCAL)
    func = lib.TorchDLPackExchangeAPIPtr
    func.restype, func.argtypes = ctypes.c_uint64, []
    pointer = func()
    assert pointer != 0
    capsule = loader._create_dlpack_exchange_api_capsule(pointer)
    passed("candidate_elf_export")
    # Explicitly exercise the reviewed derivative even when newer Torch
    # already supplies its own C exchange API. The isolated interpreter
    # restores the original class attributes; production loader is unchanged.
    cls = torch.Tensor
    absent = object()
    names = ("__dlpack_c_exchange_api__", "__dlpack__")
    originals = {name: cls.__dict__.get(name, absent) for name in names}
    def no_legacy_fallback(*args, **kwargs):
        raise AssertionError("unexpected legacy DLPack fallback")
    try:
        setattr(cls, names[0], capsule)
        setattr(cls, names[1], no_legacy_fallback)
        def roundtrip(src):
            expected = src.clone()
            foreign = tvm_ffi.from_dlpack(src)
            back = torch.utils.dlpack.from_dlpack(foreign)
            assert back.device.type == "cpu" and back.dtype == src.dtype
            assert back.shape == src.shape and back.stride() == src.stride()
            assert torch.equal(back, expected)
            assert back.data_ptr() == src.data_ptr()
            back.add_(1)
            assert torch.equal(src, expected + 1)
            return foreign, back, expected + 1

        roundtrip(torch.arange(24, dtype=torch.float32).reshape(4, 6))
        passed("ffi_c_exchange_contiguous")
        roundtrip(torch.arange(24, dtype=torch.int64).reshape(4, 6).t())
        passed("ffi_c_exchange_strided")
        roundtrip(torch.arange(16, dtype=torch.bfloat16).reshape(4, 4))
        passed("ffi_c_exchange_bf16")
        src = torch.arange(20, dtype=torch.float32)
        foreign, back, expected = roundtrip(src)
        del src, foreign
        gc.collect()
        assert torch.equal(back, expected)
        back.add_(1)
        assert torch.equal(back, expected + 1)
        del back
        gc.collect()
        assert not torch.cuda.is_initialized()
        passed("ffi_c_exchange_lifetime")
    finally:
        for name, value in originals.items():
            if value is absent:
                delattr(cls, name)
            else:
                setattr(cls, name, value)
    assert not Path(os.environ["TVM_FFI_CACHE_DIR"]).exists()


if __name__ == "__main__":
    main()
'''


def read_native_cpu_checks(writable):
    path = writable / "native-cpu-checks.json"
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 4096:
        return []
    try:
        data = json.loads(path.read_text(), object_pairs_hook=closure.lock.unique_object)
        checks = data["checks"]
        if isinstance(checks, list) and checks == NATIVE_CPU_CHECKS[:len(checks)]:
            return checks
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return []


def native_cpu_probe(inputs, writable, candidate, common):
    """Execute only the exact independently verified paired derivative."""
    report = {"status": "NATIVE_CPU_RUNTIME_REVIEW_REQUIRED", "approval": "NOT_APPROVED",
              "candidate_sha256": candidate["artifact_sha256"],
              "native_abi_qualified": False, "gpu_qualified": False,
              "independent_runtime_environment": False,
              "runtime_environment": "second_exact_native_build_venv",
              "jit_fallback_permitted": False, "checks_passed": []}
    try:
        name = candidate["file"]
        require(candidate["source_plan_matched"] and candidate["build_identity_matched"]
                and candidate["status"] == "NATIVE_WHEEL_RESEARCH_ONLY"
                and name == "torch_c_dlpack_ext-" + native.VERSION + "-cp312-cp312-linux_x86_64.whl",
                "invalid runtime candidate")
        output = writable / "native-out" / name
        require(output.stat().st_size == candidate["size"]
                and archives.sha(output) == candidate["artifact_sha256"], "runtime candidate changed")
        manifest = inputs / "native-manifest.json"
        require(archives.sha(manifest) == common["manifest_sha256"], "runtime manifest changed")
        retained = inputs / "runtime-candidate"
        retained.mkdir(mode=0o700)
        target = retained / name
        shutil.copyfile(output, target)
        require(archives.sha(target) == candidate["artifact_sha256"], "runtime copy changed")
        (inputs / "runtime-candidate.json").write_text(json.dumps(candidate, sort_keys=True))
        requirements = (inputs / "native-requirements.txt").read_text()
        (inputs / "runtime-requirements.txt").write_text(requirements +
            candidate["name"] + "==" + candidate["version"] + " --hash=sha256:" +
            candidate["artifact_sha256"] + "\n")
        (inputs / "runtime-probe.py").write_text(NATIVE_CPU_PROBE)
        run, evidence = cpu.isolated_runner(inputs, writable, profile="native")
        report.update({k: v for k, v in evidence.items() if k != "status"})
        if run is None:
            return report
        rc = run(["-I", "-S", "/inputs/runtime-probe.py", os.readlink("/proc/self/ns/net")], 300)
        report.update(exit=rc, checks_passed=read_native_cpu_checks(writable))
        if rc == 0 and report["checks_passed"] == NATIVE_CPU_CHECKS:
            report["status"] = "NATIVE_CPU_RUNTIME_PASS_NOT_GPU_QUALIFICATION"
    except ERRORS as exc:
        report["error_kind"] = type(exc).__name__
    return report


def native_reproducible(first, second):
    if not all(x.get("status") == "NATIVE_RESEARCH_WHEEL_BUILT_NOT_APPROVED"
               for x in (first, second)):
        return False
    a, b = first["candidate"], second["candidate"]
    return (a["artifact_sha256"] == b["artifact_sha256"] and
            a["metadata"] == b["metadata"] and a["library_sha256"] == b["library_sha256"] and
            a["build_identity_matched"] and b["build_identity_matched"] and
            first["toolchain"] == second["toolchain"])


def native_build_attempt(inputs, writable, work, plan, recipe_report, common):
    run, evidence = cpu.isolated_runner(inputs, writable, profile="native")
    report = {**evidence, "approval": "NOT_APPROVED"}
    if run is None:
        return report, None
    # Provisioning the isolated OCI image can consume disk space too. Recheck
    # the private filesystem after provisioning, for each independent build.
    free = shutil.disk_usage(writable).free
    report["prelaunch_free_bytes"] = free
    if free < common["required_free_bytes"]:
        return {**report, "status": "NATIVE_BUILD_DISK_BUDGET_BLOCKED",
                "required_free_bytes": common["required_free_bytes"],
                "observed_free_bytes": free,
                "additional_free_bytes_required": common["required_free_bytes"] - free}, None
    try:
        rc = run(["-I", "-S", "/inputs/launch.py", os.readlink("/proc/self/ns/net")], 1200)
        report.update(native_diagnostic(writable))
        if rc:
            return {**report, "status": "NATIVE_COMPILE_TRIAL_FAILED", "exit": rc}, None
        out = writable / "native-out"
        require(out.is_dir() and not out.is_symlink(), "native output directory invalid")
        entries = list(out.iterdir())
        require(len(entries) == 1 and entries[0].is_file() and not entries[0].is_symlink(),
                "native output inventory invalid")
        identity = report.get("toolchain", {})
        require(identity.get("manifest_sha256") == common["manifest_sha256"] and
                identity.get("source_plan_sha256") == recipe_report["source_plan_sha256"]
                and "hip_version" in identity and type(identity.get("cxx11abi")) is bool,
                "native output build manifest mismatch")
        result = native.verify_candidate(entries[0], work, json.loads(plan.read_text()),
                                         recipe_report["source_plan_sha256"], identity)
        require(result["source_plan_matched"] and result["build_identity_matched"],
                "native source identity absent")
        row = {**result["metadata"], "name": stage1.EXT, "version": result["version"],
               "file": result["file"], "size": result["size"],
               "artifact_sha256": result["artifact_sha256"], "selected_extras": [],
               "metadata_basis": "paired_source_derived_native_research"}
        return {**report, "status": "NATIVE_RESEARCH_WHEEL_BUILT_NOT_APPROVED",
                "candidate": result}, row
    except ERRORS as exc:
        return {**report, **native_diagnostic(writable), "status": "NATIVE_BUILD_REVIEW_BLOCKED",
                "error_kind": type(exc).__name__, "reason": safe_build_error(exc)}, None


# Collect source package versions from the exact pinned Debian image before
# installing any third-party wheel. Only public Debian identities leave the
# host; this does not cover bundled ROCm libraries or the deployment OS.
OS_INVENTORY = r'''
import os
import subprocess
from pathlib import Path

assert os.getuid() != 0
release = {}
for line in Path("/etc/os-release").read_text().splitlines():
    key, sep, value = line.partition("=")
    if sep and key in ("ID", "VERSION_ID"):
        release[key] = value.strip('"')
assert release == {"ID": "debian", "VERSION_ID": "13"}
format_string = "\t".join("$" + "{" + field + "}" for field in (
    "binary:Package", "Version", "source:Package", "source:Version",
    "db:Status-Status")) + "\n"
raw = subprocess.check_output(
    ["/usr/bin/dpkg-query", "-W", "-f=" + format_string], timeout=30)
assert 0 < len(raw) <= 1024 * 1024
Path("/work/os-inventory.tsv").write_bytes(raw)
'''


def debian_queries(raw, scope):
    require(0 < len(raw) <= 1024**2, "invalid OS inventory size")
    rows = raw.decode("ascii").splitlines()
    require(0 < len(rows) <= 4096, "invalid OS package count")
    queries = {}
    binaries = set()
    for line in rows:
        fields = line.split("\t")
        require(len(fields) == 5, "invalid OS package row")
        binary, version, source, source_version, status = fields
        if status != "installed":
            require(status in ("config-files", "not-installed"), "unexpected dpkg state")
            continue
        require(re.fullmatch(r"[a-z0-9][a-z0-9+.-]{0,127}(?::[a-z0-9-]{1,32})?", binary)
                and re.fullmatch(r"[a-z0-9][a-z0-9+.-]{0,127}", source)
                and all(re.fullmatch(r"[0-9][A-Za-z0-9.+:~\-]{0,127}", v)
                        for v in (version, source_version)) and binary not in binaries,
                "invalid or duplicate Debian package identity")
        binaries.add(binary)
        queries.setdefault((source, source_version), []).append({
            "binary_package": binary, "binary_version": version,
            "basis": "exact_dpkg_source_version", "scope": scope})
    require(0 < len(queries) <= screen.MAX_QUERIES, "OS advisory query limit")
    return queries, len(binaries)


def research_os_screen(work):
    inputs, writable = work / "os-screen-inputs", work / "os-screen-work"
    inputs.mkdir(mode=0o700)
    writable.mkdir(mode=0o700)
    try:
        for name in ("tmp", "home"):
            (writable / name).mkdir()
        (inputs / "inventory.py").write_text(OS_INVENTORY)
        run, evidence = cpu.isolated_runner(inputs, writable, profile="native")
        if run is None:
            return {**evidence, "approval": "NOT_APPROVED"}
        rc = run(["-I", "-S", "/inputs/inventory.py"], 45)
        if rc:
            return {**evidence, "status": "OS_INVENTORY_BLOCKED", "exit": rc,
                    "approval": "NOT_APPROVED"}
        path = writable / "os-inventory.tsv"
        require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 1024**2,
                "invalid OS inventory output")
        queries, binaries = debian_queries(path.read_bytes(), "pinned_native_research_image")
        rows = screen.screen(queries, ecosystem="Debian:13")
        completed = sum(r["status"] == "QUERIED" for r in rows)
        matches = [r for r in rows if r["advisory_ids"]]
        return {**evidence, "approval": "NOT_APPROVED",
                "status": "OS_ADVISORY_QUERIES_COMPLETE_NOT_QUALIFICATION"
                if completed == len(rows) else "OS_ADVISORY_QUERIES_INCOMPLETE",
                "ecosystem": "Debian:13", "binary_packages": binaries,
                "source_version_queries": len(rows), "completed": completed,
                "source_versions_with_matches": len(matches),
                "distinct_advisory_ids": len({x for r in matches for x in r["advisory_ids"]}),
                "inventory_sha256": archives.sha(path), "results": rows,
                "coverage": "pinned research image dpkg source versions only; not host OS or bundled ROCm native libraries"}
    finally:
        shutil.rmtree(writable)
        shutil.rmtree(inputs)


def orjson_source_inventory(source, revision):
    """Inert audit of exact tracked source, including direct import forms."""
    import ast

    require(re.fullmatch(r"[0-9a-f]{40}", revision), "invalid source revision")
    proc = subprocess.run(
        ["git", "-C", str(source), "grep", "-I", "-l", "-w", "-e", "orjson",
         "-e", "ORJSONResponse", revision, "--", "vllm", "tests", "requirements", "pyproject.toml", "setup.py"],
        capture_output=True, timeout=60, check=False)
    require(proc.returncode in (0, 1) and len(proc.stdout) <= 1024**2,
            "orjson source inventory blocked")
    paths = []
    imports = []
    for line in proc.stdout.decode("utf-8").splitlines():
        prefix, sep, path = line.partition(":")
        require(sep and prefix == revision and not path.startswith("/") and
                all(part not in ("", ".", "..") for part in path.split("/")),
                "invalid orjson source path")
        paths.append(path)
        if not path.endswith(".py"):
            continue
        raw = subprocess.check_output(["git", "-C", str(source), "show",
                                       revision + ":" + path], timeout=10)
        require(len(raw) <= 4 * 1024**2, "orjson source file over budget")
        parsed = ast.parse(raw, filename="tracked-source")
        lines = set()
        for node in ast.walk(parsed):
            if isinstance(node, ast.Import) and any(
                    alias.name == "orjson" or alias.name.startswith("orjson.")
                    for alias in node.names):
                lines.add(node.lineno)
            elif isinstance(node, ast.ImportFrom) and node.module and (
                    node.module == "orjson" or node.module.startswith("orjson.")
                    or any(alias.name == "ORJSONResponse" for alias in node.names)):
                lines.add(node.lineno)
            elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                first = node.args[0].value
                if isinstance(first, str) and first.split(".")[0] == "orjson":
                    fn = node.func
                    if ((isinstance(fn, ast.Name) and fn.id == "__import__")
                            or (isinstance(fn, ast.Attribute) and fn.attr == "import_module")):
                        lines.add(node.lineno)
        if lines:
            imports.append({"path": path, "import_lines": sorted(lines)})
    require(len(paths) <= 1024, "orjson source inventory over budget")
    return {"tracked_token_paths": sorted(paths), "direct_imports": imports,
            "token_path_count": len(paths), "direct_import_file_count": len(imports),
            "runtime_import_file_count": sum(x["path"].startswith("vllm/") for x in imports),
            "dynamic_import_coverage_complete": False}


METEOR_NATIVE_SOURCE_BLOBS = {
    "Cargo.lock": "df832c7271037f20497c2f6c6cba69403d1f57fa",
    "Cargo.toml": "38baf21ca19a2e9659d8a18b4ec7a88cb70126e1",
    "build.rs": "000c967a7e15d2579050ea10a3adcf4f43a0d54a",
    "include/yyjson/yyjson.c": "efbcb6d347c48b4eea5510d4a121298a22be9125",
    "include/yyjson/yyjson.h": "c61483dc23f8f3ab216482b43a82ced294b6215c",
}
METEOR_LICENSE_BLOBS = {
    "LICENSE-APACHE": "16fe87b06e802f094b3fbb0894b137bca2b16ef1",
    "LICENSE-MIT": "31aa79387f27e730e33d871925e152e35e428031",
    "LICENSE-MPL-2.0": "ee6256cdb62a765749a71aae3abea32884301cd1",
}


def meteor_crate_queries(raw):
    import tomllib

    data = tomllib.loads(raw.decode("utf-8"))
    require(data["version"] == 4 and 1 <= len(data["package"]) <= 128,
            "unexpected MeteorJSON Cargo lock")
    queries, root = {}, 0
    for row in data["package"]:
        name, version = row["name"], row["version"]
        if "source" not in row:
            require(name == "meteorjson" and version == METEOR_VERSION, "unexpected local crate")
            root += 1
            continue
        require(row["source"] == "registry+https://github.com/rust-lang/crates.io-index"
                and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", name)
                and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version)
                and closure.require_sha(row.get("checksum")) and (name, version) not in queries,
                "unreviewed Cargo registry identity")
        queries[(name, version)] = [{"basis": "pinned_upstream_cargo_lock",
                                     "registry_sha256": row["checksum"]}]
    require(root == 1 and queries, "missing MeteorJSON crate inventory")
    return queries


# orjson's 2026-08-14 vendor update explicitly identifies upstream 1ea2fb0.
# The raw files below are separately pinned; the version macro alone is not
# evidence of the actual source revision or the downstream patch set.
YYJSON_UPSTREAM_COMMIT = "1ea2fb0710ceb2198c1044ab885483f228f76761"
YYJSON_VENDOR_COMMIT = "6a2d7a7d66dc3c5698625a7b334c40db459e46ae"
YYJSON_ORJSON_COMMIT = "bd00937c5c46ab20eb5d7fe1cfc034b906c4578f"
YYJSON_UPSTREAM_BLOBS = {
    "src/yyjson.c": "6973996bdc7b4bb71b72a34aa5e4abf34d41cbde",
    "src/yyjson.h": "58960375b8c4e3e40bf7af2dbebc25d210846857",
    "LICENSE": "a09bff355348932f9a1bd8c2e7417afb1ec0c943",
}


def yyjson_commit_screen(request=screen.post):
    """Only the explicitly pinned public upstream commit is queried."""
    ids, seen, token = set(), set(), None
    status = "INCOMPLETE"
    for _ in range(screen.MAX_PAGES):
        query = {"commit": YYJSON_UPSTREAM_COMMIT}
        if token is not None:
            query["page_token"] = token
        try:
            response = request([query])
            results = response["results"]
            require(isinstance(results, list) and len(results) == 1,
                    "invalid commit advisory response")
            row = results[0]
            require(isinstance(row, dict) and set(row) <= {"vulns", "next_page_token"},
                    "invalid commit advisory result")
            vulns = row.get("vulns", [])
            require(isinstance(vulns, list), "invalid commit advisory records")
            for vuln in vulns:
                ident = vuln["id"]
                require(isinstance(ident, str) and screen.ADVISORY.fullmatch(ident),
                        "invalid commit advisory identity")
                ids.add(ident)
            token = row.get("next_page_token")
            if token is None:
                status = "QUERIED"
                break
            require(isinstance(token, str) and 0 < len(token) <= 8192 and token not in seen,
                    "invalid commit advisory pagination")
            seen.add(token)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            break
    return {"status": status, "public_upstream_commit": YYJSON_UPSTREAM_COMMIT,
            "advisory_ids": sorted(ids),
            "coverage": "upstream Git commit only; not the patched vendor binary"}


def yyjson_patch_summary(upstream, vendored):
    """Deterministic line-diff evidence; never export raw source or hunks."""
    import difflib
    require(len(upstream) <= 1024**2 and len(vendored) <= 1024**2,
            "yyjson source exceeds review budget")
    a = upstream.decode("utf-8").splitlines(keepends=True)
    b = vendored.decode("utf-8").splitlines(keepends=True)
    diff = list(difflib.unified_diff(a, b, fromfile="upstream", tofile="vendored", n=3))
    return {"upstream_sha256": hashlib.sha256(upstream).hexdigest(),
            "vendored_sha256": hashlib.sha256(vendored).hexdigest(),
            "identical": upstream == vendored,
            "added_lines": sum(line.startswith("+") for line in diff[2:]),
            "removed_lines": sum(line.startswith("-") for line in diff[2:]),
            "diff_sha256": hashlib.sha256("".join(diff).encode("utf-8")).hexdigest()}


def yyjson_source_review(files, catalog):
    def fetch(repo, commit, path, expected):
        raw = catalog.request("https://raw.githubusercontent.com/" + repo + "/" +
                              commit + "/" + path, {"raw.githubusercontent.com"},
                              1024**2, "yyjson", "application/octet-stream")
        require(raw is not None and stage1.git_blob(raw) == expected,
                "yyjson exact source identity changed")
        return raw

    license_raw = fetch("ibireme/yyjson", YYJSON_UPSTREAM_COMMIT, "LICENSE",
                        YYJSON_UPSTREAM_BLOBS["LICENSE"])
    evidence = {}
    for name in ("yyjson.c", "yyjson.h"):
        path = "include/yyjson/" + name
        source_path = "src/" + name
        expected = METEOR_NATIVE_SOURCE_BLOBS[path]
        vendored = files[path]
        require(stage1.git_blob(vendored) == expected, "unexpected yyjson vendor blob")
        upstream = fetch("ibireme/yyjson", YYJSON_UPSTREAM_COMMIT, source_path,
                         YYJSON_UPSTREAM_BLOBS[source_path])
        origin = fetch("ijl/orjson", YYJSON_VENDOR_COMMIT, path, expected)
        tag_source = fetch("ijl/orjson", YYJSON_ORJSON_COMMIT, path, expected)
        require(origin == vendored == tag_source, "yyjson vendor source lineage differs")
        # The upstream MIT copyright/permission text remains embedded
        # in each reviewed source file. This is not a wheel license verdict.
        require(b"Copyright (c) 2020 YaoYuan" in vendored[:4096]
                and b"Permission is hereby granted" in vendored[:4096],
                "yyjson embedded notice missing")
        evidence[name] = {**yyjson_patch_summary(upstream, vendored),
                          "upstream_blob": YYJSON_UPSTREAM_BLOBS[source_path],
                          "vendored_blob": expected}
    require(all(not row["identical"] for row in evidence.values()),
            "unexpected unmodified yyjson source")
    return {"status": "EXACT_UPSTREAM_AND_DOWNSTREAM_LINEAGE_REVIEW_ONLY",
            "upstream_commit": YYJSON_UPSTREAM_COMMIT,
            "vendor_update_commit": YYJSON_VENDOR_COMMIT,
            "orjson_3_13_0_commit": YYJSON_ORJSON_COMMIT,
            "upstream_license_sha256": hashlib.sha256(license_raw).hexdigest(),
            "embedded_notice_present": True,
            "files": evidence, "upstream_advisories": yyjson_commit_screen(),
            "vendor_patch_semantics_qualified": False,
            "native_binary_equivalence_verified": False}


def meteor_native_source_review(catalog):
    files = {}
    for name, expected in METEOR_NATIVE_SOURCE_BLOBS.items():
        url = "https://raw.githubusercontent.com/trailofbits/meteorjson/" + METEOR_COMMIT + "/" + name
        raw = catalog.request(url, {"raw.githubusercontent.com"}, 1024**2,
                              "meteorjson", "application/octet-stream")
        require(raw is not None and stage1.git_blob(raw) == expected,
                "MeteorJSON native source differs from reviewed upstream")
        files[name] = raw
    queries = meteor_crate_queries(files["Cargo.lock"])
    results = screen.screen(queries, ecosystem="crates.io")
    require(b'#define YYJSON_VERSION_STRING "0.12.0"' in files["include/yyjson/yyjson.h"],
            "unexpected embedded yyjson version")
    try:
        yyjson = yyjson_source_review(files, catalog)
    except ERRORS as exc:
        yyjson = {"status": "YYJSON_LINEAGE_REVIEW_BLOCKED",
                  "error_kind": type(exc).__name__}
    return {"status": "PINNED_NATIVE_SOURCE_INVENTORY_RESEARCH_ONLY",
            "source_commit": METEOR_COMMIT, "source_git_blobs": METEOR_NATIVE_SOURCE_BLOBS,
            "crate_queries": len(results),
            "completed": sum(r["status"] == "QUERIED" for r in results),
            "crate_advisories": results,
            "matches": [{"name": r["name"], "version": r["query_version"],
                         "ids": r["advisory_ids"]} for r in results if r["advisory_ids"]],
            "yyjson_declared_version": "0.12.0",
            "yyjson_source_lineage": yyjson,
            "yyjson_matches_orjson_3_13_0_vendored_source": True,
            "yyjson_exact_upstream_release_match": False,
            "yyjson_upstream_tag_commit": "8b4a38dc994a110abaec8a400615567bd996105f",
            "native_binary_equivalence_verified": False,
            "coverage": "source lock candidates only; vendored C and actual wheel build remain unqualified"}


def orjson_research(graphs, source, revision, catalog, env, work):
    """Inspect the replacement without installing the rejected original."""
    report = {"status": "ORJSON_MIGRATION_REVIEW_REQUIRED", "approval": "NOT_APPROVED",
              "disclosure_date": "2026-12-10",
              "observed_advisories": ["PYSEC-2026-4403", "PYSEC-2026-4404",
                                      "PYSEC-2026-4405", "PYSEC-2026-4406"],
              "known_affected_frozen_version": True, "arms": {}}
    meteor = None
    for scope, graph in graphs.items():
        compiler = closure.MATCHED if scope == "torch_matched" else closure.HISTORICAL
        roots = closure.root_requirements(source, compiler)
        report["arms"][scope] = {
            "frozen_orjson_version": graph["orjson"]["version"],
            "current_json_roots": [str(r) for r in roots
                                  if closure.identifier(r)[0] in ("orjson", "meteorjson")],
            "active_incoming_requirements": stage1.incoming(graph, "orjson", env)}
    try:
        report["source_inventory"] = orjson_source_inventory(source, revision)
        require(report["source_inventory"]["runtime_import_file_count"] == 0,
                "unresolved active orjson runtime imports")
        row = cpu.exact_candidate(catalog, "meteorjson", METEOR_VERSION)
        require(row["artifact_sha256"] == METEOR_SHA, "MeteorJSON publisher digest changed")
        path = setuptools_research.get_archive(row, work)
        try:
            cpu.verify_wheel(row, path)
            links = stage1.native_links(path, work)
            with zipfile.ZipFile(path) as z:
                _, members = closure.lock.archive_inventory(z)
                comparisons = {name: stage1.git_blob(z.read(members[name])) == expected
                               for name, expected in METEOR_BLOBS.items()
                               if name in members and members[name].file_size <= 1024**2}
                license_members = [name for name in members
                                   if ".dist-info/licenses/" in name]
                license_matches = {}
                for name, expected in METEOR_LICENSE_BLOBS.items():
                    matches = [member for member in license_members if Path(member).name == name]
                    license_matches[name] = (len(matches) == 1 and
                                             members[matches[0]].file_size <= 1024**2 and
                                             stage1.git_blob(z.read(members[matches[0]])) == expected)
            require(len(links["needed"]) > 0 and links["elf_count"] == 1
                    and not links["cuda_needed"], "unexpected MeteorJSON ELF inventory")
        finally:
            path.unlink(missing_ok=True)
        checks = screen.screen({("meteorjson", METEOR_VERSION): [
            {"basis": "exact_public_migration_candidate"}]})
        provenance = len(comparisons) == len(METEOR_BLOBS) and all(comparisons.values())
        report["migration_candidate"] = {
            "name": row["name"], "version": row["version"], "file": row["file"],
            "artifact_sha256": row["artifact_sha256"], "strict_wheel_verified": True,
            "requires_dist": row["requires_dist"], "provides_extra": row["provides_extra"],
            "native_links": links, "advisories": checks,
            "upstream_source_commit": METEOR_COMMIT,
            "python_source_comparison": comparisons,
            "python_source_matched": provenance,
            "license_file_count": len(license_members),
            "upstream_license_blob_matches": license_matches,
            "native_source_binary_equivalence_verified": False,
            "import_shim_approved": False, "runtime_qualified": False}
        require(provenance and license_members and all(license_matches.values())
                and all(r["status"] == "QUERIED"
                and not r["advisory_ids"] for r in checks), "MeteorJSON provenance or advisory review blocked")
        for scope, graph in graphs.items():
            compiler = closure.MATCHED if scope == "torch_matched" else closure.HISTORICAL
            require_json_migration(closure.root_requirements(source, compiler), graph, row, env)
        try:
            report["native_source_review"] = meteor_native_source_review(catalog)
        except ERRORS as exc:
            report["native_source_review"] = {"status": "NATIVE_SOURCE_REVIEW_BLOCKED",
                                              "error_kind": type(exc).__name__}
        meteor = row
        report["status"] = "SOURCE_MIGRATION_AND_WHEEL_IDENTITY_RESEARCH_PASS"
    except ERRORS as exc:
        report["error_kind"] = type(exc).__name__
        if str(exc) in ("unresolved active orjson runtime imports",
                        "MeteorJSON publisher digest changed",
                        "unexpected MeteorJSON ELF inventory",
                        "MeteorJSON provenance or advisory review blocked",
                        "unexpected current JSON requirement", "unresolved transitive JSON migration",
                        "unexpected MeteorJSON candidate"):
            report["reason"] = str(exc)
    return report, meteor


# Use the actual migrated source and exact verified wheel closure. The API and
# batch functions are extracted verbatim to avoid importing the GPU engine;
# the HF3FS module is loaded in full and exercised via in-process HTTP.
JSON_SOURCE = {
    "api_utils.py": "vllm/entrypoints/serve/utils/api_utils.py",
    "run_batch.py": "vllm/entrypoints/launchers/run_batch.py",
    "metadata_server.py": "vllm/distributed/kv_transfer/kv_connector/v1/hf3fs/hf3fs_metadata_server.py",
}
# Keep pip's extraction/target staging on the bounded private work volume,
# not the OCI guest's intentionally small 64 MiB /tmp tmpfs. Keep all
# resolver/hash restrictions, and report only fixed failure categories.
JSON_INSTALL_CATEGORIES = (
    "DISK_SPACE", "HASH_MISMATCH", "NO_MATCHING_DISTRIBUTION",
    "RESOLUTION_CONFLICT", "PYTHON_VERSION", "INVALID_WHEEL",
    "PERMISSION", "MEMORY", "OTHER",
)
JSON_INSTALL = r'''
import importlib.metadata as md
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def classify_failure(text):
    checks = (
        ("DISK_SPACE", r"no space left on device|disk quota exceeded|errno 28"),
        ("HASH_MISMATCH", r"do not match the hashes|hash mismatch|hashes are required"),
        ("NO_MATCHING_DISTRIBUTION", r"no matching distribution|could not find a version"),
        ("RESOLUTION_CONFLICT", r"resolutionimpossible|conflicting dependencies|dependency conflict"),
        ("PYTHON_VERSION", r"requires a different python|requires-python|requires python"),
        ("INVALID_WHEEL", r"invalid wheel|not a supported wheel|wheel.*invalid"),
        ("PERMISSION", r"permission denied|read-only file system|operation not permitted"),
        ("MEMORY", r"out of memory|memoryerror|cannot allocate memory"),
    )
    return [name for name, pattern in checks if re.search(pattern, text, re.I)] or ["OTHER"]


def expected_identities(lines):
    expected = {}
    for line in lines:
        match = re.fullmatch(r"([a-z0-9-]+)(?:\[[a-z0-9_.,-]+\])?=="
                             r"([^ ]+) --hash=sha256:[0-9a-f]{64}", line)
        assert match is not None
        assert match[1] not in expected
        expected[match[1]] = match[2]
    return expected


def main():
    assert os.getuid() != 0
    assert os.readlink("/proc/self/ns/net") != sys.argv[1]
    assert not any(Path(p).exists() for p in ("/dev/kfd", "/dev/dri", "/var/run/docker.sock"))
    os.environ["TMPDIR"] = "/work/tmp"
    assert Path("/work/tmp").is_dir()
    # The host has independently verified these exact wheels. Pip must
    # still resolve all requirements, verify hashes and install offline.
    args = [sys.executable, "-I", "-m", "pip", "--isolated", "install",
            "--no-index", "--only-binary=:all:", "--require-hashes",
            "--ignore-installed", "--no-compile", "--no-cache-dir",
            "--find-links=/inputs", "--target=/work/site",
            "-r", "/inputs/requirements.txt"]
    proc = subprocess.run(args, capture_output=True, timeout=180, check=False)
    report = {"exit": proc.returncode, "private_disk_tmp": True,
              "python_version": ".".join(map(str, sys.version_info[:3]))}
    if proc.returncode:
        # Raw pip text can contain paths or publisher metadata; never export it.
        text = (proc.stdout[-262144:] + proc.stderr[-262144:]).decode(
            "utf-8", errors="replace")
        report["categories"] = classify_failure(text)
    else:
        expected = expected_identities(
            Path("/inputs/requirements.txt").read_text().splitlines())
        observed = {}
        for dist in md.distributions(path=["/work/site"]):
            name = re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
            assert name not in observed
            observed[name] = dist.version
        report["installed_identity_match"] = observed == expected
    Path("/work/json-install.json").write_text(json.dumps(report))
    if proc.returncode or not report.get("installed_identity_match", False):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
'''


def read_json_install_diagnostic(writable):
    path = writable / "json-install.json"
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 4096:
        return {}
    try:
        raw = json.loads(path.read_text(), object_pairs_hook=closure.lock.unique_object)
        result = {}
        if type(raw.get("exit")) is int and -255 <= raw["exit"] <= 255:
            result["exit"] = raw["exit"]
        for flag in ("private_disk_tmp", "installed_identity_match"):
            if type(raw.get(flag)) is bool:
                result[flag] = raw[flag]
        if isinstance(raw.get("python_version"), str) and re.fullmatch(
                r"3\.12\.[0-9]{1,3}", raw["python_version"]):
            result["python_version"] = raw["python_version"]
        if isinstance(raw.get("categories"), list) and all(
                category in JSON_INSTALL_CATEGORIES for category in raw["categories"]):
            result["categories"] = sorted(set(raw["categories"]))
        return result
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


JSON_SMOKE = r'''
import ast
import importlib.metadata as md
import importlib.util
import json
import os
import site
import sys
from collections.abc import Sequence
from http import HTTPStatus
from pathlib import Path
from typing import Any

assert os.getuid() != 0
assert os.readlink("/proc/self/ns/net") != sys.argv[1]
assert not any(Path(p).exists() for p in ("/dev/kfd", "/dev/dri", "/var/run/docker.sock"))
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
site.addsitedir("/work/site")
import meteorjson
import numpy as np
from fastapi.responses import JSONResponse, Response
from fastapi.testclient import TestClient
from pydantic import BaseModel

assert md.version("meteorjson") == "3.13.0"
assert importlib.util.find_spec("orjson") is None
assert importlib.util.find_spec("meteorjson_orjson") is None
assert "orjson" not in sys.modules
checks = []

def check(name, fn):
    fn()
    checks.append(name)

def parser_values():
    value = {"text": "caf\u00e9", "number": 7, "items": [True, None]}
    assert meteorjson.loads(meteorjson.dumps(value)) == value
    try:
        meteorjson.loads(b'{"bad":}')
    except meteorjson.JSONDecodeError:
        pass
    else:
        raise AssertionError("invalid JSON accepted")

def numeric_values():
    arr = np.array([np.float32(0.000007177709), np.float32("nan")], dtype=np.float32)
    raw = meteorjson.dumps(arr, option=meteorjson.OPT_SERIALIZE_NUMPY)
    values = json.loads(raw)
    assert values[1] is None and np.float32(values[0]) == arr[0]
    assert json.loads(meteorjson.dumps({7: "ok"}, option=meteorjson.OPT_NON_STR_KEYS)) == {"7": "ok"}

def actual_function(path, function, parent=None):
    tree = ast.parse(Path(path).read_bytes(), filename=path)
    nodes = tree.body if parent is None else next(
        n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == parent)
    selected = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == function]
    assert len(selected) == 1 and not selected[0].decorator_list
    namespace = dict(globals())
    exec(compile(ast.Module(body=selected, type_ignores=[]), path, "exec"), namespace)
    return namespace[function]

class ErrorResponse(BaseModel):
    # Sentinel type only for the extracted common response path.
    error: dict

class Model(BaseModel):
    number: int

def api_response():
    create = actual_function("/inputs/api_utils.py", "create_json_response")
    response = create({"array": np.array([1, 2], dtype=np.int32), 4: "caf\u00e9"}, status_code=201)
    assert response.status_code == 201 and response.media_type == "application/json"
    assert json.loads(response.body) == {"array": [1, 2], "4": "caf\u00e9"}
    assert json.loads(create(Model(number=5)).body) == {"number": 5}
    assert json.loads(create([Model(number=6)]).body) == [{"number": 6}]
    # The stdlib fallback must continue supporting integers beyond 64 bits.
    assert json.loads(create({"large": 2**100}).body) == {"large": 2**100}

def batch_response():
    method = actual_function("/inputs/run_batch.py", "to_json_line", "BatchRequestOutput")
    class Fixture:
        _raw_body = b'{"value":0.000007177709,"nan":null}'
        def model_dump(self, mode):
            assert mode == "json"
            return {"response": {"body": None}}
        def model_dump_json(self):
            return '{"fallback":true}'
    fixture = Fixture()
    assert fixture._raw_body.decode() in method(fixture)
    assert json.loads(method(fixture))["response"]["body"]["nan"] is None
    fixture._raw_body = None
    assert method(fixture) == '{"fallback":true}'

def metadata_http():
    spec = importlib.util.spec_from_file_location("r2o_hf3fs_fixture", "/inputs/metadata_server.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    with TestClient(module.Hf3fsMetadataServer().app) as client:
        response = client.post("/rank/0/initialize", json={"num_pages": 1})
        assert response.status_code == 200
        response = client.post("/keys/batch_allocate", json={"rank": 0, "keys": [["caf\u00e9", ""]]})
        assert response.status_code == 200 and response.headers["content-type"] == "application/json"
        assert response.content == '{"rank":0,"results":[["caf\u00e9",0]]}'.encode()
        response = client.post("/keys/confirm_write", json={"rank": 0, "confirmations": [["caf\u00e9", 0]]})
        assert response.status_code == 204 and response.content == b""

for name, fn in (("parser_values", parser_values), ("numpy_and_numeric_keys", numeric_values),
                 ("actual_api_response_function", api_response),
                 ("actual_batch_response_method", batch_response), ("actual_hf3fs_http", metadata_http)):
    check(name, fn)
    Path("/work/json-checks.json").write_text(json.dumps(checks))
assert "orjson" not in sys.modules
'''
JSON_CHECKS = ["parser_values", "numpy_and_numeric_keys", "actual_api_response_function",
               "actual_batch_response_method", "actual_hf3fs_http"]


def meteor_cpu_probe(graph, source, revision, env, work):
    roots = [Requirement(name) for name in (
        "meteorjson==" + METEOR_VERSION, "numpy", "fastapi", "pydantic", "requests", "httpx")]
    rows = build_input_rows(graph, roots, env)
    require("orjson" not in rows and "meteorjson-orjson" not in rows
            and sum(r["size"] for r in rows.values()) <= 128 * 1024**2,
            "unexpected JSON smoke dependencies")
    inputs, writable = work / "meteor-inputs", work / "meteor-work"
    inputs.mkdir(mode=0o700)
    writable.mkdir(mode=0o700)
    try:
        (writable / "home").mkdir()
        (writable / "tmp").mkdir()
        lines = []
        for name, row in sorted(rows.items()):
            path = setuptools_research.get_archive(row, inputs)
            cpu.verify_wheel(row, path)
            extras = "[" + ",".join(row["selected_extras"]) + "]" if row["selected_extras"] else ""
            lines.append(name + extras + "==" + row["version"] +
                         " --hash=sha256:" + row["artifact_sha256"])
        identities = {}
        for filename, path in JSON_SOURCE.items():
            raw = subprocess.check_output(["git", "-C", str(source), "show",
                                           revision + ":" + path], timeout=20)
            require(0 < len(raw) <= 2 * 1024**2, "JSON source fixture size")
            (inputs / filename).write_bytes(raw)
            identities[path] = hashlib.sha256(raw).hexdigest()
        (inputs / "requirements.txt").write_text("\n".join(lines) + "\n")
        (inputs / "smoke.py").write_text(JSON_SMOKE)
        (inputs / "install.py").write_text(JSON_INSTALL)
        run, evidence = cpu.isolated_runner(inputs, writable)
        report = {**evidence, "input_count": len(rows), "actual_source_sha256": identities,
                  "approval": "NOT_APPROVED", "full_serving_stack_tested": False}
        if run is None:
            return report
        rc = run(["-I", "-S", "/inputs/install.py", os.readlink("/proc/self/ns/net")], 210)
        report["install_diagnostic"] = read_json_install_diagnostic(writable)
        if rc or not report["install_diagnostic"].get("installed_identity_match"):
            return {**report, "status": "JSON_OFFLINE_INSTALL_FAILED", "exit": rc}
        rc = run(["-I", "-S", "/inputs/smoke.py", os.readlink("/proc/self/ns/net")], 120)
        observed = writable / "json-checks.json"
        checks = []
        if observed.is_file() and not observed.is_symlink() and observed.stat().st_size <= 1024:
            raw = json.loads(observed.read_text())
            if isinstance(raw, list) and raw == JSON_CHECKS[:len(raw)]:
                checks = raw
        return {**report, "status": "JSON_CPU_BEHAVIOR_PASS_NOT_RELEASE_QUALIFICATION"
                if rc == 0 and checks == JSON_CHECKS else "JSON_CPU_BEHAVIOR_REVIEW_REQUIRED",
                "checks_passed": checks, "exit": rc}
    finally:
        shutil.rmtree(writable)
        shutil.rmtree(inputs)


def complete_research_graphs(reports):
    return (set(reports) == {"torch_matched", "historical_simulated_exception"}
            and all(r.get("status") == "ARTIFACT_IDENTITY_GRAPH_RESEARCH_ONLY"
                    and r.get("unresolved") == []
                    and r.get("metadata_comparator_pass") is True
                    and r.get("metadata_without_torch_triton_exception_pass")
                    is (scope == "torch_matched")
                    and r.get("wheel_identity_count") == r.get("distribution_count") == 227
                    for scope, r in reports.items()))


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
    meteor = None
    try:
        result["orjson_remediation"], meteor = orjson_research(
            graphs, source, revision, catalog, env, work)
    except ERRORS as exc:
        result["orjson_remediation"] = {"status": "ORJSON_MIGRATION_REVIEW_REQUIRED",
                                        "error_kind": type(exc).__name__}
    selected, reports = research_graphs(graphs, source, env,
                                        {"setuptools": patched, stage1.FFI: ffi}, built,
                                        meteor=meteor)
    result["closures"] = reports
    if meteor is not None:
        try:
            result["meteorjson_cpu"] = meteor_cpu_probe(
                selected["torch_matched"], source, revision, env, work)
        except ERRORS as exc:
            result["meteorjson_cpu"] = {"status": "JSON_CPU_RESEARCH_BLOCKED",
                                       "error_kind": type(exc).__name__}
    try:
        result["full_vllm_build_inputs"] = native_build_manifest(
            selected["torch_matched"], env, built is not None, full=True)
        result["native_build_inputs"] = native_build_manifest(
            selected["torch_matched"], env, built is not None)
    except ERRORS as exc:
        result["native_build_inputs"] = {
            "status": "NATIVE_BUILD_INPUT_REVIEW_BLOCKED",
            "approval": "NOT_APPROVED", "error_kind": type(exc).__name__,
            "reason": safe_build_error(exc)}
    try:
        result["os_advisory_screen"] = research_os_screen(work)
    except ERRORS as exc:
        result["os_advisory_screen"] = {"status": "OS_RESEARCH_BLOCKED",
                                        "approval": "NOT_APPROVED",
                                        "error_kind": type(exc).__name__}
    try:
        result["native_compile"], derivative = native_compile_trial(
            result["native_build_inputs"], result["native_source_recipe"], selector_path, work)
        if derivative is not None:
            selected, reports = research_graphs(graphs, source, env,
                {"setuptools": patched, stage1.FFI: ffi}, built, derivative, meteor=meteor)
            result["closures"] = reports
    except ERRORS as exc:
        result["native_compile"] = {"status": "NATIVE_BUILD_REVIEW_BLOCKED",
                                    "approval": "NOT_APPROVED", "error_kind": type(exc).__name__,
                                    "reason": safe_build_error(exc)}
    result["graph_comparison"] = screen.compare_graphs(
        selected["torch_matched"], selected["historical_simulated_exception"])
    result["graph_comparison"]["both_metadata_comparators_present"] = True
    result["graph_comparison"]["both_graphs_resolved"] = complete_research_graphs(reports)
    result["graph_comparison"]["both_artifact_graphs_complete"] = result["graph_comparison"]["both_graphs_resolved"]
    # Only public upstream identities are sent. The rejected original DLPack
    # version is a comparator, not a selected or approved binary artifact.
    # Screen the public upstream comparator, not a private local version.
    public_selected = {scope: {**graph, stage1.EXT: graphs[scope][stage1.EXT]}
                       for scope, graph in selected.items()}
    queries = screen.query_inventory({"packages": []}, {"packages": []}, public_selected)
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
    result["candidate_install"] = {"status": "BLOCKED_PRIOR_RESEARCH_EVIDENCE_REQUIRED",
                                   "approval": "NOT_APPROVED", "production_lock_created": False}
    if (complete_research_graphs(reports)
            and result.get("native_compile", {}).get("private_candidate_retained") is True
            and result.get("actual_vllm_metadata", {}).get("status")
            == "PAIRED_ACTUAL_METADATA_PASS_NOT_NATIVE_BUILD"
            and result.get("meteorjson_cpu", {}).get("status")
            == "JSON_CPU_BEHAVIOR_PASS_NOT_RELEASE_QUALIFICATION"
            and result["advisory_summary"]["completed"] == result["advisory_summary"]["queries"]
            and not result["advisory_summary"]["matches"]):
        from r2o_stage1_candidate import run_candidate
        result["candidate_install"] = run_candidate(
            selected["torch_matched"], source, revision, env, work, selector_path,
            work / "retained-native-candidate" / result["native_compile"]["candidate"]["file"],
            result["actual_vllm_metadata"]["results"][1]["metadata"])
    return result
