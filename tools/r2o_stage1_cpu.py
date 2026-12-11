# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Research-only FFI pair checks and sandboxed CPU setuptools comparison."""

import argparse
import ast
import configparser
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid
import zipfile
from pathlib import Path

from packaging.requirements import Requirement
from packaging.tags import sys_tags
from packaging.utils import parse_sdist_filename, parse_wheel_filename
from packaging.version import Version

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2o_dependency_closure as closure
import r2o_dependency_inventory as inventory
import r2o_dependency_screen as screen
import r2o_install_lock as lock
import r2o_research_archives as archives
import r2o_setuptools_research as setuptools_research
import r2o_stage1_research as stage1

FFI = stage1.FFI
TILE = stage1.TILE
PATCHED = "84.1.0"
PATCHED_SHA = "5231689c6ac8156cd155cfb98c3fd6fb252c3e7e9bd3d78b64d3c55f132624c9"
# Official linux/amd64 Python 3.12.16 slim-trixie manifest; research only.
DOCKER_IMAGE = "docker.io/library/python@sha256:4a68d3169325c47e1bafbb86425220f03fbdff6f079a419e8d39407183288217"
# Official Python 3.12.16-trixie linux/amd64 manifest observed on Docker Hub.
# Research compiler fixture only, never deployment.
BUILD_IMAGE = "docker.io/library/python@sha256:631acd64e92a5dab57dd4e3bfcb2357b5483647f4eb54bd6a1472a49254214c4"


def sandbox_image(profile):
    require(profile in ("cpu", "metadata", "native"), "unknown sandbox resource profile")
    return DOCKER_IMAGE if profile == "cpu" else BUILD_IMAGE
FFI_UPSTREAM = {
    "0.1.11": ("3c35034fd1026011736e19a4e0e1ed0f22058c42",
               "7012108478edc584cbca0e1b1f9ac769d9eca6ab",
               "7277568dbe762e740010d1fbaecdd1c163b74027"),
    "0.1.13": ("ff7e3d4f6ece3ffcf48b7111932fd7b6bd77db5d",
               "b50cc8bf01c924f530ef23b6418cb5c0f45659d4",
               "9e4f9a1663aa5afaef5931efdcaf0d5562f82d5d"),
    "0.1.16": ("e2179b2e82d39be91076da07d840720b6e706359",
               "3a0a4c5b04652ebd48f0084bdebf6a0aca9fcf0f",
               "703811594a4421836be1dd20ba004f1c47511504"),
}
FFI_COMPARATORS = ("0.1.12", "0.1.13", "0.1.13.post3", "0.1.14.post1",
                   "0.1.15.post2", "0.1.16")
CPU_ROOTS = ("setuptools", "setuptools-scm", "setuptools-rust", "wheel",
             "packaging", "pytest", "semantic-version", "sentry-sdk", "supervisor")
MAX_CPU_WHEELS = 40
MAX_CPU_BYTES = 64 * 1024**2
ERRORS = stage1.ERRORS + (AttributeError,)

require = stage1.require


def substitute_root(roots, name, old_version, new_version):
    selected = [r for r in roots if closure.identifier(r)[0] == name]
    require(len(selected) == 1 and str(selected[0].specifier) == "==" + old_version
            and not selected[0].extras and not selected[0].url
            and selected[0].marker is None, "unexpected exact root policy")
    return [Requirement(name + "==" + new_version) if r is selected[0] else r
            for r in roots]


def exact_candidate(catalog, name, version):
    rows = [r for r in catalog.candidates(name) if r["version"] == version]
    if len(rows) != 1:
        raise closure.ResearchBlocked("EXACT_COMPATIBLE_WHEEL_NOT_UNIQUE_OR_MISSING",
                                      name, version=version)
    row = rows[0]
    details = catalog.details(row)
    return {**row, **details, "selected_extras": []}


def verify_wheel(row, path):
    require(path.stat().st_size == row["size"] and
            archives.sha(path) == row["artifact_sha256"], "wheel identity mismatch")
    if row.get("metadata_sha256") and row.get("metadata_basis") == "pypi_hash_checked_sidecar":
        require(archives.inspect(path, row)["wheel_policy_verified"],
                "strict wheel or sidecar validation failed")
    else:
        details = inventory.inspect_wheel(path, row["name"], row["version"])
        require(all(details[k] == row[k] for k in archives.FIELDS),
                "wheel metadata differs from graph")


def ffi_source(row, path):
    """Compare the actual wheel loader AND generator with immutable upstream blobs."""
    verify_wheel(row, path)
    commit, expected_loader, expected_builder = FFI_UPSTREAM[row["version"]]
    with zipfile.ZipFile(path) as z:
        _, files = lock.archive_inventory(z)
        def read(name):
            require(name in files and files[name].file_size <= 1024**2,
                    "missing or oversized FFI source")
            return z.read(files[name])
        loader = read("tvm_ffi/_optional_torch_c_dlpack.py")
        builder = read("tvm_ffi/utils/_build_optional_torch_c_dlpack.py")
    require(stage1.git_blob(loader) == expected_loader and
            stage1.git_blob(builder) == expected_builder, "FFI upstream source mismatch")
    return {"status": "EXACT_SOURCE_MATCH_NOT_RUNTIME_PROOF", "version": row["version"],
            "wheel_sha256": row["artifact_sha256"], "upstream_commit": commit,
            "loader_git_blob": expected_loader, "generator_git_blob": expected_builder,
            "full_torch_abi_cache_identity": b"compiled_with_cxx11_abi()" in loader
                and b"abi_id" in loader and b"torch.__version__" in loader,
            "generator_cache_identity": b"source_tag" in loader,
            "torch_213_cpp20_selection": b"2.13.0" in builder and b"c++20" in builder,
            "explicit_rocm_build_arg": b"--build-with-rocm" in loader}


def publisher_availability(catalog, name, version):
    """Distinguish absent releases, incompatible wheels and source-only releases."""
    raw = catalog.request(inventory.PYPI + name + "/", closure.PYPI_HOST,
                          closure.MAX_INDEX, name, "application/vnd.pypi.simple.v1+json")
    if raw is None:
        return {"status": "INDEX_UNAVAILABLE"}
    data = json.loads(raw, object_pairs_hook=lock.unique_object)
    from packaging.utils import canonicalize_name
    require(canonicalize_name(data["name"]) == name and
            isinstance(data["files"], list) and len(data["files"]) <= 100_000,
            "invalid publisher index")
    tags = set(catalog.tags)
    counts = {"wheel_files": 0, "target_wheels": 0, "non_yanked_target_wheels": 0,
              "hashed_non_yanked_target_wheels": 0, "source_files": 0,
              "hashed_non_yanked_source_files": 0}
    for row in data["files"]:
        filename = row.get("filename", "")
        try:
            if filename.endswith(".whl"):
                n, v, _, supported = parse_wheel_filename(filename)
                if n != name or v != Version(version):
                    continue
                counts["wheel_files"] += 1
                if not tags.intersection(supported):
                    continue
                counts["target_wheels"] += 1
                if row.get("yanked") not in (False, None):
                    continue
                counts["non_yanked_target_wheels"] += 1
                if closure.require_sha(row.get("hashes", {}).get("sha256")):
                    counts["hashed_non_yanked_target_wheels"] += 1
            else:
                n, v = parse_sdist_filename(filename)
                if n != name or v != Version(version):
                    continue
                counts["source_files"] += 1
                if row.get("yanked") in (False, None) and closure.require_sha(
                        row.get("hashes", {}).get("sha256")):
                    counts["hashed_non_yanked_source_files"] += 1
        except (ValueError, TypeError, AttributeError):
            continue
    return {"status": "PUBLISHER_INVENTORY_ONLY", **counts}


def ffi_matrix(graphs, source, catalog, env, work):
    result = {"status": "RESEARCH_ONLY", "comparisons": [], "source_checks": [],
              "extension_remains_unresolved": True}
    original = graphs["torch_matched"]
    ffi = {"0.1.11": original[FFI]}
    for version in FFI_COMPARATORS:
        try:
            ffi[version] = exact_candidate(catalog, FFI, version)
        except ERRORS as exc:
            record = {"version": version, "status": "METADATA_BLOCKED"}
            if isinstance(exc, closure.ResearchBlocked):
                record["diagnostic"] = exc.report()
            try:
                record["publisher_availability"] = publisher_availability(catalog, FFI, version)
            except ERRORS:
                record["publisher_availability"] = {"status": "INVENTORY_BLOCKED"}
            result["source_checks"].append(record)
    for version, row in sorted(ffi.items()):
        path = work / row["file"]
        try:
            require(row["size"] <= archives.MAX_ARCHIVE, "FFI wheel over budget")
            setuptools_research.get_archive(row, work)
            verify_wheel(row, path)
            evidence = {"version": version, "wheel_sha256": row["artifact_sha256"],
                        "status": "ARCHIVE_VERIFIED_NOT_RUNTIME_PROOF"}
            if version in FFI_UPSTREAM:
                evidence = ffi_source(row, path)
            result["source_checks"].append(evidence)
        except ERRORS:
            result["source_checks"].append({"version": version, "status": "ARCHIVE_OR_SOURCE_BLOCKED"})
        finally:
            path.unlink(missing_ok=True)
    for tile_version in ("0.1.10", "0.1.12", "0.1.16"):
        try:
            tile = original[TILE] if tile_version == "0.1.10" else exact_candidate(
                catalog, TILE, tile_version)
        except ERRORS:
            result["comparisons"].append({"tilelang": tile_version, "status": "METADATA_BLOCKED"})
            continue
        for ffi_version, row in sorted(ffi.items()):
            checks = {}
            for scope, graph in graphs.items():
                compiler = closure.MATCHED if scope == "torch_matched" else closure.HISTORICAL
                roots = closure.frozen_root_requirements(source, compiler)
                roots = substitute_root(roots, TILE, "0.1.10", tile_version)
                roots = substitute_root(roots, FFI, "0.1.11", ffi_version)
                selected = {**graph, TILE: tile, FFI: row}
                checks[scope] = stage1.graph_check(selected, roots, scope)
            result["comparisons"].append({
                "tilelang": tile_version, "ffi": ffi_version, "fixed_graph_checks": checks,
                "extension_edges": stage1.incoming({**original, TILE: tile, FFI: row},
                                                   stage1.EXT, env),
                "status": "COUNTERFACTUAL_METADATA_ONLY"})
    result["advisories"] = screen.screen({(FFI, v): [{"basis": "exact_public_version",
        "scopes": ["stage1_ffi_comparator"]}] for v in ffi})
    return result


def cpu_subset(graph, env, roots=None):
    """Traverse exact base metadata; fail closed on missing or incompatible edges."""
    pending = [(Requirement(name), "") for name in (CPU_ROOTS if roots is None else roots)]
    selected = {}
    visited = set()
    while pending:
        req, extra = pending.pop()
        name, extras = closure.identifier(req)
        require(req.url is None and name in graph, "unexpected CPU dependency")
        row = graph[name]
        require(req.specifier.contains(row["version"], prereleases=True)
                and set(extras) <= set(row["provides_extra"]), "CPU dependency incompatible")
        require(name not in ("torch", "triton", "rocm", stage1.EXT, TILE, FFI)
                and not name.startswith(("rocm-", "amd-")), "unexpected native dependency")
        inventory.validated_url(row["url"], closure.FILE_HOST)
        selected[name] = row
        for e in {"", *extras}:
            key = (name, e)
            if key in visited:
                continue
            visited.add(key)
            for child in closure.active_requirements(row["requires_dist"], [e] if e else [], env):
                pending.append((child, e))
    require(len(selected) <= MAX_CPU_WHEELS and
            sum(r["size"] for r in selected.values()) <= MAX_CPU_BYTES,
            "CPU closure budget exceeded")
    return selected


# The sandbox receives only the verified subset, a synthetic fixture and a
# fresh private writable directory. No repository, host home, network, GPU
# devices, credentials or Actions runner sockets are mounted.
SMOKE = r'''
import importlib.metadata as md
import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, "/work/site")
expected = sys.argv[1]
assert os.getuid() != 0
assert os.readlink("/proc/self/ns/net") != sys.argv[2]
assert not Path("/home/runner").exists()
assert not Path("/dev/kfd").exists()
assert not Path("/var/run/docker.sock").exists()
assert not any("TOKEN" in key or key.startswith("GITHUB_") for key in os.environ)
assert md.version("setuptools") == expected
assert all(not str(d.locate_file("")).startswith("/usr/")
           for d in md.distributions())
if expected == "84.1.0":
    assert importlib.util.find_spec("pkg_resources") is None
import pytest
import semantic_version
import setuptools
import setuptools_scm
import setuptools_rust
import wheel
from sentry_sdk.utils import _generate_installed_modules
from supervisor import compat
assert semantic_version.Version("2.10.0").major == 2
mp = pytest.MonkeyPatch()
mp.syspath_prepend("/work")
mp.undo()
assert "setuptools" in dict(_generate_installed_modules())
assert compat.import_spec("json:loads")('{"ok":true}')["ok"] is True
if expected == "84.1.0":
    assert "pkg_resources" not in sys.modules
root = Path("/work/fixture")
root.mkdir()
(root / "pyproject.toml").write_text(
    '[build-system]\nrequires=["setuptools"]\nbuild-backend="setuptools.build_meta"\n'
    '[project]\nname="r2o-cpu-fixture"\nversion="1.0.0"\n'
    '[tool.setuptools]\npy-modules=["r2o_cpu_fixture"]\n')
(root / "r2o_cpu_fixture.py").write_text("value = 42\n")
os.chdir(root)
from setuptools import build_meta
build_meta.build_wheel("/work/out")
'''


def sandbox_command(inputs, writable):
    return ["/usr/bin/bwrap", "--unshare-all", "--unshare-user", "--unshare-net",
            "--disable-userns", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
            "--clearenv", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/sbin", "/sbin", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--dir", "/etc", "--ro-bind", "/etc/ld.so.cache",
            "/etc/ld.so.cache", "--dir", "/home", "--ro-bind", str(inputs), "/inputs",
            "--bind", str(writable), "/work", "--chdir", "/work", "--setenv", "HOME",
            "/work/home", "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "LC_ALL",
            "C.UTF-8", "--setenv", "SOURCE_DATE_EPOCH", "1700000000", "--setenv",
            "PIP_CONFIG_FILE", "/dev/null", "--setenv", "PIP_DISABLE_PIP_VERSION_CHECK", "1"]


def docker_command(prefix, inputs, writable, name, profile="cpu"):
    """No privileged mode, host namespace, credentials or daemon socket in guest."""
    require(inputs.is_absolute() and writable.is_absolute() and
            "," not in str(inputs) and "," not in str(writable) and
            not inputs.is_symlink() and not writable.is_symlink(),
            "invalid research mount")
    image = sandbox_image(profile)
    memory, pids = (("5g", "192") if profile == "native" else
                    ("4g", "192") if profile == "metadata" else ("768m", "96"))
    return [*prefix, "run", "--rm", "--name", name, "--pull=never",
            "--platform=linux/amd64", "--network=none", "--read-only",
            "--user", f"{os.getuid()}:{os.getgid()}", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--pids-limit=" + pids,
            "--memory=" + memory, "--cpus=2", "--ipc=none",
            "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=64m",
            "--mount", f"type=bind,src={inputs},dst=/inputs,readonly",
            "--mount", f"type=bind,src={writable},dst=/work",
            "--workdir=/work", "--env=HOME=/work/home", "--env=LC_ALL=C.UTF-8",
            "--env=SOURCE_DATE_EPOCH=1700000000", "--env=PIP_CONFIG_FILE=/dev/null",
            "--env=PIP_DISABLE_PIP_VERSION_CHECK=1",
            *(["--env=TMPDIR=/work/tmp", "--env=ROCM_SDK_TARGET_FAMILY=gfx1030"]
              if profile in ("metadata", "native") else []),
            "--entrypoint=/usr/local/bin/python3", image]


def isolated_runner(inputs, writable, profile="cpu"):
    """Try namespaces first, then a separately pinned restricted OCI container.

    Failure of either isolation preflight never authorizes host execution.
    The OCI image is only a research fixture, not a production base image.
    """
    image = sandbox_image(profile)
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
    netns = os.readlink("/proc/self/ns/net")
    preflight = ["-I", "-S", "-c",
                 "import os,sys; assert os.getuid()!=0; "
                 "assert sys.version_info[:2]==(3,12); "
                 "assert os.readlink('/proc/self/ns/net')!=sys.argv[1]; "
                 "assert not os.path.exists('/home/runner'); "
                 "assert not os.path.exists('/dev/kfd'); "
                 "assert not os.path.exists('/dev/dri'); "
                 "assert not os.path.exists('/var/run/docker.sock'); "
                 "assert not any('TOKEN' in k or k.startswith('GITHUB_') for k in os.environ)",
                 netns]

    def call(cmd, timeout):
        return subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=timeout, check=False).returncode

    def bwrap_run(args, timeout):
        return call([*sandbox_command(inputs, writable), "/usr/bin/python3", *args], timeout)

    try:
        code = bwrap_run(preflight, 20) if profile == "cpu" else None
        if code == 0:
            return bwrap_run, {"sandbox": "bubblewrap", "network_isolated": True}
    except (OSError, subprocess.SubprocessError):
        code = None

    report = {"status": "SANDBOX_UNAVAILABLE", "bubblewrap_preflight_exit": code}
    try:
        config = writable.parent / "docker-empty-config"
        config.mkdir(mode=0o700, exist_ok=True)
        require(config.is_dir() and not config.is_symlink(), "invalid Docker config")
        prefix = ["/usr/bin/docker", "--host=unix:///var/run/docker.sock",
                  "--config", str(config)]
        if call([*prefix, "pull", "--platform=linux/amd64", image], 240):
            return None, {**report, "oci_status": "PINNED_IMAGE_PULL_BLOCKED"}
        inspect = subprocess.run([*prefix, "image", "inspect", "--format",
                                  "{{.Os}}/{{.Architecture}} {{json .RepoDigests}}",
                                  image], env=env, capture_output=True,
                                 timeout=20, check=False)
        require(inspect.returncode == 0 and len(inspect.stdout) <= 8192,
                "OCI image inspection failed")
        osarch, _, digests = inspect.stdout.decode().strip().partition(" ")
        require(osarch == "linux/amd64" and any(
            d.split("@")[-1] == image.split("@")[-1]
            and d.split("@")[0] in ("python", "library/python", "docker.io/library/python")
            for d in json.loads(digests)), "OCI manifest identity mismatch")

        def docker_run(args, timeout):
            name = "r2o-cpu-" + uuid.uuid4().hex
            try:
                return call([*docker_command(prefix, inputs, writable, name, profile), *args], timeout)
            except subprocess.TimeoutExpired:
                # A killed CLI does not guarantee the daemon stopped the
                # container. Remove only our unpredictable invocation name.
                call([*prefix, "rm", "-f", name], 20)
                raise

        # Independently confirm no effective/bounding capabilities and NNP
        # inside the OCI container before importing any candidate.
        extra = preflight.copy()
        extra[3] += ("; status=open('/proc/self/status').read().splitlines(); "
                     "fields=dict(line.split(':',1) for line in status if ':' in line); "
                     "assert int(fields['CapEff'].strip(),16)==0; "
                     "assert int(fields['CapBnd'].strip(),16)==0; "
                     "assert fields['NoNewPrivs'].strip()=='1'")
        rc = docker_run(extra, 30)
        if rc:
            return None, {**report, "oci_status": "OCI_PREFLIGHT_BLOCKED", "oci_exit": rc}
        return docker_run, {"sandbox": "restricted_oci", "network_isolated": True,
                            "oci_image": image,
                            "bubblewrap_preflight_exit": code}
    except ERRORS:
        return None, {**report, "oci_status": "OCI_UNAVAILABLE_OR_IDENTITY_BLOCKED"}


def run_sandbox(inputs, writable, version):
    run, evidence = isolated_runner(inputs, writable)
    if run is None:
        return evidence
    installed = run(["-I", "-m", "pip", "--isolated", "install",
                     "--no-index", "--only-binary=:all:", "--require-hashes",
                     "--ignore-installed", "--no-compile", "--find-links=/inputs",
                     "--target=/work/site", "-r", "/inputs/requirements.txt"], 120)
    if installed:
        return {**evidence, "status": "OFFLINE_INSTALL_FAILED", "exit": installed}
    tested = run(["-I", "-S", "/inputs/smoke.py", version,
                  os.readlink("/proc/self/ns/net")], 120)
    if tested:
        return {**evidence, "status": "CPU_SMOKE_FAILED", "exit": tested}
    require((writable / "out").is_dir() and not (writable / "out").is_symlink(),
            "invalid fixture output directory")
    outputs = list((writable / "out").iterdir())
    require(len(outputs) == 1 and outputs[0].is_file() and not outputs[0].is_symlink()
            and outputs[0].stat().st_size <= 1024**2, "invalid fixture output")
    require(lock.wheel_metadata(outputs[0]) == ("r2o-cpu-fixture", "1.0.0"),
            "fixture wheel metadata mismatch")
    return {**evidence, "status": "CPU_SUBSET_SMOKE_PASS_NOT_RELEASE_QUALIFICATION",
            "fixture_wheel_sha256": archives.sha(outputs[0]),
            "fixture_wheel_strict_verified": True,
            "candidate_runtime_tested": True}


def cpu_research(graph, catalog, env, work):
    # These CPU-only installations are not inputs to the later native build.
    # Discard only this invocation's private tree once its report is captured.
    with tempfile.TemporaryDirectory(prefix="cpu-subset-", dir=work) as tmp:
        return _cpu_research(graph, catalog, env, Path(tmp))


def _cpu_research(graph, catalog, env, work):
    patched = exact_candidate(catalog, "setuptools", PATCHED)
    require(patched["artifact_sha256"] == PATCHED_SHA, "patched setuptools digest changed")
    result = []
    for version, selected in ((graph["setuptools"]["version"], graph),
                              (PATCHED, {**graph, "setuptools": patched})):
        record = {"version": version, "status": "CPU_RESEARCH_BLOCKED"}
        try:
            subset = cpu_subset(selected, env)
            inputs = work / ("inputs-" + version)
            writable = work / ("sandbox-" + version)
            inputs.mkdir(mode=0o700)
            writable.mkdir(mode=0o700)
            (writable / "home").mkdir()
            (writable / "out").mkdir()
            record["packages"] = {name: row["version"] for name, row in sorted(subset.items())}
            lines = []
            for name, row in sorted(subset.items()):
                path = setuptools_research.get_archive(row, inputs)
                verify_wheel(row, path)
                lines.append(name + "==" + row["version"] + " --hash=sha256:" +
                             row["artifact_sha256"])
            (inputs / "requirements.txt").write_text("\n".join(lines) + "\n")
            (inputs / "smoke.py").write_text(SMOKE)
            record.update(run_sandbox(inputs, writable, version))
        except ERRORS:
            pass
        result.append(record)
    return result


# Exact upstream build template reviewed independently of the publisher sdist.
SELECTOR_SOURCE_SHA = "e6616e62ebd1324031681e6e59349d46ee4f143a8d8f4f901a91c35c993041fc"
SELECTOR_INVENTORY_SHA = "ee3deea81a4043b1f36209c4f03a616fd13bdd8ba1ad31079e80d288a0062d79"
SELECTOR_SETUP_CFG_SHA = "1c473cbaee8da5fc46e7f0158794af5cea4414c34a3cf3f180c2001f5e38bd3e"
SELECTOR_UPSTREAM = "50dc7263a723e19ebc4a30f41fa9a845857c3869"
SELECTOR_BLOBS = {
    "setup.py": "2849d449b9dee187509c90cff56cf40063cc2703",
    "pyproject.toml": "ca09f26cd20450675b65298facfa327fd084b31a",
    "src/rocm_sdk/__init__.py": "a00052bbd5538fedcc92fc3ca163bfb73a5747b4",
    "src/rocm_sdk/__main__.py": "fd6e82485d1e8ec92458ad797e1d79e757e219f4",
    "src/rocm_sdk/_devel.py": "3af83986aca88186c6290fcc58a5102e14acee4f",
    "src/rocm_sdk/tests/__init__.py": "e0c8bf852b66558dbd406d7727f9e4ae883272fa",
    "src/rocm_sdk/tests/base_test.py": "66412ad20b911a7929d24fa7ce78915885e48672",
    "src/rocm_sdk/tests/core_test.py": "6fbd29b3073e11a596553b74547aa920188de63c",
    "src/rocm_sdk/tests/devel_test.py": "7f6509469ecae1439bc4d2fe14a2645e9880786b",
    "src/rocm_sdk/tests/libraries_test.py": "9a6ae88abfa6c37237743365196c6bafba3a7de7",
    "src/rocm_sdk/tests/profiler_test.py": "88eac54a8e618ea6bec99fb77099af9cf2315072",
    "src/rocm_sdk/tests/utils.py": "b1df8ed77342c22ca521aa9401116ccbec9c33c4",
}
DIST_INFO = "src/rocm_sdk/_dist_info.py"
DIST_INFO_TEMPLATE_BLOB = "7c7b6fb53a48170bde825a42e637dafb6b8db0b2"
# TheRock appends a small generated trailer rather than replacing the
# template's default values. See build_tools/_therock_utils/py_packaging.py
# at SELECTOR_UPSTREAM, blob d993dcd7a8001ae7a46c170d90d6012ce15f4af8.
DIST_INFO_TEMPLATE_BYTES = 15299
TARGET_FAMILY = re.compile(r"gfx[0-9A-Za-z_-]+(?::xnack[+-])?")
LIBRARIES_OVERRIDE = 'ALL_PACKAGES["libraries"].dist_package_template = "rocm-sdk-libraries"'
TARGET_LISTS = ("AVAILABLE_TARGET_FAMILIES", "LINUX_TARGET_FAMILIES",
                "WINDOWS_TARGET_FAMILIES")


def generated_dist_info(raw):
    """Authenticate every template byte and parse only upstream's literal trailer.

    The base template is independently reviewed. No arbitrary AST statement,
    changed template byte, shell expression, or other generated code is allowed.
    """
    base = raw[:DIST_INFO_TEMPLATE_BYTES]
    require(stage1.git_blob(base) == DIST_INFO_TEMPLATE_BLOB,
            "distribution template identity mismatch")
    trailer = raw[DIST_INFO_TEMPLATE_BYTES:].decode("ascii")
    require(0 < len(trailer) <= 32768 and trailer.endswith("\n"),
            "generated trailer size or termination")
    lines = trailer.splitlines()
    require(3 <= len(lines) <= 400, "generated trailer line budget")

    def value(line, prefix):
        require(line.startswith(prefix), "unexpected generated field order")
        literal = line[len(prefix):]
        result = ast.literal_eval(literal)
        require(isinstance(result, str) and repr(result) == literal,
                "noncanonical generated string literal")
        return result

    require(value(lines[0], "__version__ = ") == "10.1.0",
            "unexpected generated selector version")
    nonce = value(lines[1], "PY_PACKAGE_SUFFIX_NONCE = ")
    require(re.fullmatch(r"[A-Za-z0-9_.-]{0,128}", nonce) is not None,
            "invalid generated suffix")
    pos = 2
    split = lines[pos] == LIBRARIES_OVERRIDE
    if split:
        pos += 1
    require(pos < len(lines), "missing default target")
    default = value(lines[pos], "DEFAULT_TARGET_FAMILY = ")
    pos += 1
    targets = {}
    for field in TARGET_LISTS:
        result = []
        prefix = field + ".append("
        while pos < len(lines) and lines[pos].startswith(prefix):
            require(lines[pos].endswith(")"), "invalid target append")
            item = value(lines[pos][:-1], prefix)
            require(TARGET_FAMILY.fullmatch(item) is not None and item not in result,
                    "invalid or duplicate generated target")
            result.append(item)
            pos += 1
        require(len(result) <= 128, "target list over budget")
        targets[field] = result
    # The same pinned upstream PopulatedDistPackage generator appends the
    # identity of this (non-family-specific) meta package. No other target
    # or logical package assignment is permitted.
    require(lines[pos:] == ["THIS_TARGET_FAMILY = None",
                            "THIS_PACKAGE_ENTRY = ALL_PACKAGES['meta']"],
            "unexpected generated trailer statement")
    available = set(targets["AVAILABLE_TARGET_FAMILIES"])
    linux = set(targets["LINUX_TARGET_FAMILIES"])
    windows = set(targets["WINDOWS_TARGET_FAMILIES"])
    require(default in available and "gfx1030" in available,
            "explicit gfx1030 target unavailable")
    require(not (linux or windows) or linux | windows == available,
            "generated platform target inventory mismatch")
    require(not linux or "gfx1030" in linux, "gfx1030 unavailable on Linux")
    # This selector's frozen SDK uses an architecture-neutral libraries wheel.
    require(split, "unexpected architecture-specific libraries template")
    return {"normalized_dist_info_git_blob": stage1.git_blob(base),
            "generated_trailer_sha256": hashlib.sha256(raw[len(base):]).hexdigest(),
            "gfx1030_available": True, "available_target_count": len(available),
            "linux_target_count": len(linux), "windows_target_count": len(windows),
            "arch_neutral_libraries": split}


def template_observations(files):
    """Report public reviewed paths and Git identities, never source text."""
    return [{"path": name, "expected_git_blob": expected,
             "observed_git_blob": stage1.git_blob(files[name]) if name in files else None,
             "matches": name in files and stage1.git_blob(files[name]) == expected}
            for name, expected in sorted(SELECTOR_BLOBS.items())]


def selector_generated_diagnostics(raw):
    """Bounded inert identity evidence from the pinned public publisher source."""
    import base64
    require(len(raw) <= 64 * 1024, "generated file too large")
    # The generator appends an exact version assignment after the static base.
    # Retain only a bounded public trailer, encoded so it cannot issue log commands.
    marker = re.search(rb"\n__version__ = (?:'10\.1\.0'|\"10\.1\.0\")\n", raw)
    if marker:
        pos = marker.start() + 1
        prefix, tail = raw[:pos], raw[pos:]
    else:
        prefix, tail = raw, raw[-4096:]
    return {"file_git_blob": stage1.git_blob(raw), "file_bytes": len(raw),
            "template_prefix_bytes": len(prefix), "template_prefix_git_blob": stage1.git_blob(prefix),
            "trailer_marker_found": marker is not None,
            "public_trailer_base64": base64.b64encode(tail[:8192]).decode("ascii"),
            "trailer_truncated": len(tail) > 8192,
            "expected_length_prefix_blob": stage1.git_blob(raw[:DIST_INFO_TEMPLATE_BYTES])}


def selector_sources(path, row):
    require(row["artifact_sha256"] == SELECTOR_SOURCE_SHA and
            archives.sha(path) == SELECTOR_SOURCE_SHA, "selector source digest mismatch")
    observed = inventory.selector_review(path)
    require(observed["source_inventory_sha256"] == SELECTOR_INVENTORY_SHA and
            all(observed[k] == row[k] for k in archives.FIELDS), "selector inventory mismatch")
    files = {}
    with tarfile.open(path, "r:gz") as z:
        for member in z:
            if member.isfile():
                name = member.name.split("/", 1)[1]
                require(member.size <= 2 * 1024**2, "selector member over budget")
                with z.extractfile(member) as stream:
                    raw = stream.read(member.size + 1)
                require(len(raw) == member.size, "truncated selector source")
                files[name] = raw
    comparisons = template_observations(files)
    unmatched = [item for item in comparisons if not item["matches"]]
    record = {"status": "SOURCE_TEMPLATE_REVIEW_BLOCKED", "upstream": SELECTOR_UPSTREAM,
              "source_sha256": SELECTOR_SOURCE_SHA,
              "source_inventory_sha256": SELECTOR_INVENTORY_SHA,
              "exact_template_blobs_matched": len(comparisons) - len(unmatched),
              "exact_template_blobs_expected": len(SELECTOR_BLOBS),
              "unmatched_template_blobs": unmatched}
    if unmatched:
        record["reason"] = "PUBLISHER_TEMPLATE_BLOB_MISMATCH"
        return record, None
    if {name for name in files if name.endswith(".py")} != (
            {name for name in SELECTOR_BLOBS if name.endswith(".py")} | {DIST_INFO}):
        record["reason"] = "UNEXPECTED_PYTHON_SOURCE_INVENTORY"
        return record, None
    try:
        record.update(generated_dist_info(files[DIST_INFO]))
    except ERRORS as exc:
        record["reason"] = "GENERATED_TARGET_FIELDS_REQUIRE_REVIEW"
        record["generated_diagnostic"] = selector_generated_diagnostics(files[DIST_INFO])
        known = ("distribution template identity mismatch", "generated trailer size or termination",
                 "generated trailer line budget", "unexpected generated field order",
                 "noncanonical generated string literal", "unexpected generated selector version",
                 "invalid generated suffix", "missing default target", "invalid target append",
                 "invalid or duplicate generated target", "target list over budget",
                 "unexpected generated trailer statement", "explicit gfx1030 target unavailable",
                 "generated platform target inventory mismatch", "gfx1030 unavailable on Linux",
                 "unexpected architecture-specific libraries template")
        record["generated_failure"] = str(exc) if str(exc) in known else type(exc).__name__
        return record, None
    if record["normalized_dist_info_git_blob"] != DIST_INFO_TEMPLATE_BLOB:
        record["reason"] = "GENERATED_TEMPLATE_CONTENT_MISMATCH"
        return record, None
    if hashlib.sha256(files["setup.cfg"]).hexdigest() != SELECTOR_SETUP_CFG_SHA:
        record["reason"] = "GENERATED_SETUP_CONFIG_MISMATCH"
        return record, None
    cfg = configparser.ConfigParser(interpolation=None, strict=True)
    cfg.read_string(files["setup.cfg"].decode())
    require(not cfg.defaults() and set(cfg.sections()) <= {"egg_info"}
            and all(set(cfg[s]) <= {"tag_build", "tag_date", "tag_svn_revision"}
                    for s in cfg.sections()), "unexpected selector setup configuration")
    # The source archive has already matched the pinned full inventory;
    # still reject unexpected build-active file types or extra config.
    for name in files:
        require(name in SELECTOR_BLOBS or name == DIST_INFO
                or name in ("setup.cfg", "MANIFEST.in", "README.md", "PKG-INFO", "LICENSE",
                            "NOTICE", "LICENSE.txt")
                or re.fullmatch(r"src/rocm\.egg-info/(?:PKG-INFO|SOURCES\.txt|dependency_links\.txt|"
                                r"entry_points\.txt|requires\.txt|top_level\.txt)", name),
                "unexpected selector source file")
    if "MANIFEST.in" in files:
        require(stage1.git_blob(files["MANIFEST.in"]) ==
                "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391", "unexpected manifest hooks")
    record["status"] = "EXACT_BUILD_TEMPLATE_REVIEW_PASS"
    return record, files


SELECTOR_BUILD = r'''
import importlib.metadata as md
import os
import shutil
import sys
from pathlib import Path
sys.path.insert(0, "/work/site")
assert os.getuid() != 0
assert os.readlink("/proc/self/ns/net") != sys.argv[1]
assert md.version("setuptools") == "84.1.0"
assert not Path("/dev/kfd").exists()
assert not Path("/dev/dri").exists()
os.environ["ROCM_SDK_TARGET_FAMILY"] = "gfx1030"
os.environ["ROCM_SDK_VERBOSE"] = "0"
shutil.copytree("/inputs/source", "/work/source")
os.chdir("/work/source")
from setuptools import build_meta
build_meta.build_wheel("/work/out")
'''


def selector_research(graphs, source, catalog, env, work, retain=None):
    # The paired selector hash and the explicitly retained verified wheel are
    # the only outputs needed by the next stage. Remove the private build
    # trees, extracted copies and installed CPU packages before native work.
    with tempfile.TemporaryDirectory(prefix="selector-research-", dir=work) as tmp:
        return _selector_research(graphs, source, catalog, env, Path(tmp), retain)


def _selector_research(graphs, source, catalog, env, work, retain=None):
    row = graphs["torch_matched"]["rocm"]
    path = work / row["file"]
    try:
        setuptools_research.get_archive(row, work)
        review, files = selector_sources(path, row)
    finally:
        path.unlink(missing_ok=True)
    if files is None:
        return {"source_review": review, "status": "SOURCE_REVIEW_BLOCKED",
                "source_execution_performed": False}
    patched = exact_candidate(catalog, "setuptools", PATCHED)
    require(patched["artifact_sha256"] == PATCHED_SHA, "patched setuptools digest changed")
    graph = {**graphs["torch_matched"], "setuptools": patched}
    subset = cpu_subset(graph, env, roots=("setuptools", "wheel", "packaging"))
    inputs = work / "selector-inputs"
    inputs.mkdir(mode=0o700)
    src = inputs / "source"
    src.mkdir()
    for name, raw in files.items():
        dest = src / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(raw)
    lines = []
    for name, dep in sorted(subset.items()):
        wheel = setuptools_research.get_archive(dep, inputs)
        verify_wheel(dep, wheel)
        lines.append(name + "==" + dep["version"] + " --hash=sha256:" + dep["artifact_sha256"])
    (inputs / "requirements.txt").write_text("\n".join(lines) + "\n")
    (inputs / "build.py").write_text(SELECTOR_BUILD)
    builds = []
    for i in range(2):
        writable = work / ("selector-build-" + str(i))
        writable.mkdir(mode=0o700)
        (writable / "home").mkdir()
        (writable / "out").mkdir()
        run, evidence = isolated_runner(inputs, writable)
        if run is None:
            builds.append(evidence)
            continue
        installed = run(["-I", "-m", "pip", "--isolated", "install",
                         "--no-index", "--only-binary=:all:", "--require-hashes",
                         "--ignore-installed", "--no-compile", "--find-links=/inputs",
                         "--target=/work/site", "-r", "/inputs/requirements.txt"], 120)
        if installed:
            builds.append({**evidence, "status": "OFFLINE_BUILD_INPUT_INSTALL_FAILED", "exit": installed})
            continue
        rc = run(["-I", "-S", "/inputs/build.py", os.readlink("/proc/self/ns/net")], 120)
        if rc:
            builds.append({**evidence, "status": "SELECTOR_BUILD_FAILED", "exit": rc})
            continue
        out = writable / "out"
        require(out.is_dir() and not out.is_symlink(), "invalid selector output directory")
        output = list(out.iterdir())
        require(len(output) == 1 and output[0].is_file() and not output[0].is_symlink()
                and output[0].stat().st_size <= 8 * 1024**2, "invalid selector build output")
        wheel = output[0]
        details = inventory.inspect_wheel(wheel, "rocm", "10.1.0")
        with zipfile.ZipFile(wheel) as z:
            _, members = lock.archive_inventory(z)
            require(not any(name.endswith((".so", ".dll", ".dylib", ".pth"))
                            for name in members), "selector output not pure Python")
        require(wheel.name == "rocm-10.1.0-py3-none-any.whl", "unexpected selector wheel tags")
        built = {**row, **details}
        checks = {}
        for scope, original in graphs.items():
            compiler = closure.MATCHED if scope == "torch_matched" else closure.HISTORICAL
            checks[scope] = stage1.graph_check({**original, "rocm": built},
                                               closure.frozen_root_requirements(source, compiler), scope)
        builds.append({**evidence, "status": "SELECTOR_RESEARCH_WHEEL_BUILT",
                       "wheel_sha256": archives.sha(wheel), "filename": wheel.name,
                       "metadata_equal_to_source": all(details[k] == row[k] for k in archives.FIELDS),
                       "fixed_graph_metadata_checks": checks,
                       "active_requirements": [str(r) for r in closure.active_requirements(
                           details["requires_dist"], row["selected_extras"], env)]})
    reproducible = (len(builds) == 2 and all(
        b["status"] == "SELECTOR_RESEARCH_WHEEL_BUILT" for b in builds)
        and builds[0]["wheel_sha256"] == builds[1]["wheel_sha256"]
        and all(all(b["fixed_graph_metadata_checks"].values()) for b in builds))
    if reproducible and retain is not None:
        retain.mkdir(mode=0o700)
        candidate = work / "selector-build-0" / "out" / builds[0]["filename"]
        target = retain / candidate.name
        require(archives.sha(candidate) == builds[0]["wheel_sha256"], "selector output changed")
        shutil.copyfile(candidate, target)
        require(archives.sha(target) == builds[0]["wheel_sha256"], "retained selector changed")
    return {"status": "REPRODUCIBLE_RESEARCH_WHEEL_NOT_APPROVED" if reproducible
            else "SELECTOR_BUILD_REVIEW_REQUIRED", "source_review": review, "builds": builds,
            "build_input_sha256": {n: r["artifact_sha256"] for n, r in sorted(subset.items())},
            "independent_build_hashes_equal_and_metadata_compatible": reproducible,
            "production_lock_changed": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "source", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--retain-selector-dir", type=Path,
                   help="Private, new directory for the independently reproduced research wheel")
    args = p.parse_args()
    os.umask(0o077)
    require(re.fullmatch(r"[0-9a-f]{40}", args.revision) and
            sys.version_info[:2] == (3, 12) and sys.platform == "linux" and
            platform.machine() == "x86_64", "invalid research environment")
    require(subprocess.check_output(["git", "-C", str(args.source), "rev-parse",
                                    "HEAD"], text=True).strip() == args.revision,
            "source revision mismatch")
    with tempfile.TemporaryDirectory(prefix="r2o-stage1-cpu-") as tmp:
        work = Path(tmp)
        data, graphs, csha = archives.frozen_graphs(args.input, work)
        env = data["target_marker_environment"]
        catalog = closure.Catalog(work, env, list(sys_tags()))
        matrix = ffi_matrix(graphs, args.source, catalog, env, work)
        try:
            cpu = cpu_research(graphs["torch_matched"], catalog, env, work)
        except ERRORS:
            cpu = [{"status": "CPU_RESEARCH_BLOCKED"}]
        try:
            selector = selector_research(graphs, args.source, catalog, env, work,
                                         retain=work / "retained-selector")
        except ERRORS:
            selector = {"status": "SELECTOR_RESEARCH_BLOCKED"}
        if args.retain_selector_dir is not None:
            require(selector.get("status") == "REPRODUCIBLE_RESEARCH_WHEEL_NOT_APPROVED",
                    "selector retention requires paired verification")
            destination = args.retain_selector_dir
            require(not destination.exists() and not destination.is_symlink(),
                    "selector retention directory must be new")
            destination.mkdir(mode=0o700)
            candidate = work / "retained-selector" / "rocm-10.1.0-py3-none-any.whl"
            target = destination / candidate.name
            with target.open("xb") as stream:
                with candidate.open("rb") as source_stream:
                    shutil.copyfileobj(source_stream, stream)
            require(archives.sha(target) == selector["builds"][0]["wheel_sha256"],
                    "retained selector changed")
        from r2o_stage1_followup import run_followup
        try:
            retained = work / "retained-selector" / "rocm-10.1.0-py3-none-any.whl"
            followup = run_followup(graphs, args.source, args.revision,
                                    closure.Catalog(work, env, list(sys_tags())), env, work,
                                    retained if retained.is_file() else None)
        except ERRORS as exc:
            followup = {"approval": "NOT_APPROVED", "status": "FOLLOWUP_RESEARCH_BLOCKED",
                        "error_kind": type(exc).__name__}
        with (args.output.parent / "stage1-followup.json").open("x") as stream:
            json.dump(followup, stream, indent=2, sort_keys=True)
            stream.write("\n")
        print(json.dumps({"stage1_followup": {**{k: v for k, v in followup.items()
                                                if k not in ("closures", "advisories", "native_build_inputs", "full_vllm_build_inputs", "os_advisory_screen", "native_compile", "orjson_remediation", "candidate_install")},
                          "candidate_install": {k: v for k, v in followup.get("candidate_install", {}).items()
                                                if k not in ("wheel_manifest", "actual_metadata")},
                          "orjson_remediation": {**{k: v for k, v in followup.get("orjson_remediation", {}).items()
                                                    if k != "source_inventory"},
                                                 "source_inventory": {k: v for k, v in followup.get("orjson_remediation", {}).get("source_inventory", {}).items()
                                                                      if k not in ("tracked_token_paths", "direct_imports")}},
                          "full_vllm_build_input_count": len(followup.get("full_vllm_build_inputs", {}).get("artifacts", [])),
                          "native_compile": {**{k: v for k, v in followup.get("native_compile", {}).items()
                                                  if k != "elf_inventory"},
                                             "elf_inventory": {k: v for k, v in followup.get("native_compile", {}).get("elf_inventory", {}).items()
                                                               if k != "packages"}},
                          "os_advisory_screen": {k: v for k, v in followup.get("os_advisory_screen", {}).items()
                                                 if k != "results"},
                          "native_build_inputs": {k: v for k, v in followup.get("native_build_inputs", {}).items()
                                                  if k != "artifacts"},
                          "native_build_input_count": len(followup.get("native_build_inputs", {}).get("artifacts", [])),
                          "closures": {scope: {k: v for k, v in data.items()
                                               if k not in ("artifacts", "research_root_requirements")}
                                       for scope, data in followup.get("closures", {}).items()}}},
                         sort_keys=True))
        report = {"schema": 1, "revision": args.revision, "approval": "NOT_APPROVED",
                  "frozen_closure_sha256": csha, "ffi": matrix, "setuptools_cpu": cpu,
                  "selector_build": selector,
                  "production_pins_changed": False, "gpu_qualified": False}
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
        print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
