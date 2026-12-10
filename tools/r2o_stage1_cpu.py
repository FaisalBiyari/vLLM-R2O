# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Research-only FFI pair checks and sandboxed CPU setuptools comparison."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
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
FFI_UPSTREAM = {
    "0.1.11": ("3c35034fd1026011736e19a4e0e1ed0f22058c42",
               "7012108478edc584cbca0e1b1f9ac769d9eca6ab",
               "7277568dbe762e740010d1fbaecdd1c163b74027"),
    "0.1.13": ("ff7e3d4f6ece3ffcf48b7111932fd7b6bd77db5d",
               "b50cc8bf01c924f530ef23b6418cb5c0f45659d4",
               "9e4f9a1663aa5afaef5931efdcaf0d5562f82d5d"),
}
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
    for version in ("0.1.12", "0.1.13"):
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
                roots = closure.root_requirements(source, compiler)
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


def cpu_subset(graph, env):
    """Traverse exact base metadata; fail closed on missing or incompatible edges."""
    pending = [(Requirement(name), "") for name in CPU_ROOTS]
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


def docker_command(prefix, inputs, writable, name):
    """No privileged mode, host namespace, credentials or daemon socket in guest."""
    require(inputs.is_absolute() and writable.is_absolute() and
            "," not in str(inputs) and "," not in str(writable) and
            not inputs.is_symlink() and not writable.is_symlink(),
            "invalid research mount")
    return [*prefix, "run", "--rm", "--name", name, "--pull=never",
            "--platform=linux/amd64", "--network=none", "--read-only",
            "--user", f"{os.getuid()}:{os.getgid()}", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--pids-limit=96",
            "--memory=768m", "--cpus=2", "--ipc=none",
            "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=64m",
            "--mount", f"type=bind,src={inputs},dst=/inputs,readonly",
            "--mount", f"type=bind,src={writable},dst=/work",
            "--workdir=/work", "--env=HOME=/work/home", "--env=LC_ALL=C.UTF-8",
            "--env=SOURCE_DATE_EPOCH=1700000000", "--env=PIP_CONFIG_FILE=/dev/null",
            "--env=PIP_DISABLE_PIP_VERSION_CHECK=1",
            "--entrypoint=/usr/local/bin/python3", DOCKER_IMAGE]


def isolated_runner(inputs, writable):
    """Try namespaces first, then a separately pinned restricted OCI container.

    Failure of either isolation preflight never authorizes host execution.
    The OCI image is only a research fixture, not a production base image.
    """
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
        code = bwrap_run(preflight, 20)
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
        if call([*prefix, "pull", "--platform=linux/amd64", DOCKER_IMAGE], 120):
            return None, {**report, "oci_status": "PINNED_IMAGE_PULL_BLOCKED"}
        inspect = subprocess.run([*prefix, "image", "inspect", "--format",
                                  "{{.Os}}/{{.Architecture}} {{json .RepoDigests}}",
                                  DOCKER_IMAGE], env=env, capture_output=True,
                                 timeout=20, check=False)
        require(inspect.returncode == 0 and len(inspect.stdout) <= 8192,
                "OCI image inspection failed")
        osarch, _, digests = inspect.stdout.decode().strip().partition(" ")
        require(osarch == "linux/amd64" and any(
            d.split("@")[-1] == DOCKER_IMAGE.split("@")[-1]
            and d.split("@")[0] in ("python", "library/python", "docker.io/library/python")
            for d in json.loads(digests)), "OCI manifest identity mismatch")

        def docker_run(args, timeout):
            name = "r2o-cpu-" + uuid.uuid4().hex
            try:
                return call([*docker_command(prefix, inputs, writable, name), *args], timeout)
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
                            "oci_image": DOCKER_IMAGE,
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "source", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--revision", required=True)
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
        report = {"schema": 1, "revision": args.revision, "approval": "NOT_APPROVED",
                  "frozen_closure_sha256": csha, "ffi": matrix, "setuptools_cpu": cpu,
                  "production_pins_changed": False, "gpu_qualified": False}
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
        print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
