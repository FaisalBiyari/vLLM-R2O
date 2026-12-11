# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage 1: inert dependency-remediation research, never installation approval."""

import argparse
import ast
import contextlib
import hashlib
import io
import json
import os
import platform
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

from packaging.requirements import Requirement
from packaging.tags import sys_tags
from packaging.version import Version

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2o_dependency_closure as closure
import r2o_dependency_inventory as inventory
import r2o_dependency_screen as screen
import r2o_install_lock as lock
import r2o_research_archives as archives
import r2o_setuptools_research as setuptools_research

EXT = "torch-c-dlpack-ext"
TILE = "tilelang"
FFI = "apache-tvm-ffi"
MAX_EXT = 12
EXT_SOURCE_SHA = "d06f0357d575d22a168cc77acb9020fc4bae30968ceb6718a055dcbe92bacabe"
EXT_SOURCE_COMMIT = "dcd07cfe27465287ee5b203b742e85dcfb99606a"
EXT_SOURCE_BLOBS = {
    "pyproject.toml": "4eb7d584f7c559528df6d111528cf583d82e622f",
    "build_backend.py": "639977e5fa4029139265f60e26a49a99a46e0563",
    "torch_c_dlpack_ext/core.py": "6b63e0a8bc32ddce8632a09e32e200cbb5b3cb28",
}
FFI_SOURCE_COMMIT = "3c35034fd1026011736e19a4e0e1ed0f22058c42"
FFI_LOADER_BLOB = "7012108478edc584cbca0e1b1f9ac769d9eca6ab"
TILE_VERSIONS = {"0.1.9", "0.1.10", "0.1.11", "0.1.12", "0.1.13",
                 "0.1.14", "0.1.15", "0.1.16"}
MAX_NATIVE = 32 * 1024**2
MAX_NATIVE_FILES = 32
SONAME = re.compile(r"[A-Za-z0-9_.+-]{1,180}")
CUDA = re.compile(r"^(?:lib(?:torch_cuda|c10_cuda|cuda|cudart|cublas|cudnn|"
                  r"cusparse|cusolver|cufft|curand|nvrtc|nvJitLink|nccl|"
                  r"cupti|nvToolsExt))(?:[_.-]|$)", re.I)
ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError, zipfile.BadZipFile,
          tarfile.TarError, subprocess.SubprocessError, SyntaxError)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def native_links(path, work):
    """Read ELF DT_NEEDED only; never use ldd, dlopen, or execute a wheel."""
    with zipfile.ZipFile(path) as z:
        members = z.infolist()
        require(len(members) <= archives.MAX_MEMBERS and
                sum(m.file_size for m in members) <= archives.MAX_UNPACKED,
                "archive expansion limit")
        _, files = lock.archive_inventory(z)
        dist = [n.rsplit("/", 1)[0] for n in files
                if re.fullmatch(r"[^/]+\.dist-info/RECORD", n)]
        require(len(dist) == 1, "ambiguous RECORD")
        lock.verify_record(z, files, dist[0])
        elf = []
        for name, member in sorted(files.items()):
            with z.open(member) as stream:
                magic = stream.read(4)
            if magic == b"\x7fELF":
                elf.append(member)
        require(0 < len(elf) <= MAX_NATIVE_FILES and
                sum(m.file_size for m in elf) <= MAX_NATIVE,
                "ELF inspection budget or missing native objects")
        needed = set()
        for index, member in enumerate(elf):
            dest = work / ("elf-" + str(index))
            try:
                with dest.open("xb") as stream:
                    stream.write(z.read(member))
                proc = subprocess.run(
                    ["/usr/bin/readelf", "-d", "--wide", str(dest)],
                    capture_output=True, timeout=20, check=False,
                    env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"})
                require(proc.returncode == 0 and len(proc.stdout) <= 1024**2,
                        "ELF dynamic section inspection failed")
                for line in proc.stdout.decode("ascii", errors="replace").splitlines():
                    if "(NEEDED)" not in line:
                        continue
                    match = re.search(r"Shared library: \[([^\]]+)\]", line)
                    require(match and SONAME.fullmatch(match[1]), "invalid ELF SONAME")
                    needed.add(match[1])
            finally:
                dest.unlink(missing_ok=True)
    return {"elf_count": len(elf), "record_verified": True,
            "needed": sorted(needed),
            "cuda_needed": sorted(n for n in needed if CUDA.match(n)),
            "status": "CUDA_LINKAGE_BLOCKER" if any(CUDA.match(n) for n in needed)
            else "NO_DIRECT_CUDA_NEEDED_OBSERVED_NOT_ABI_PROOF"}


def graph_check(graph, roots, scope):
    policy = {"wheels": [{"name": n, "version": r["version"]}
                         for n, r in graph.items()]}
    if scope != "torch_matched":
        policy["torch_triton_exception"] = {
            "requirement": closure.OBSERVED_EDGE,
            "reason": "Frozen compiler comparison only"}
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            closure.checker.check(policy, setuptools_research.distributions(graph),
                                  [str(r) for r in roots])
        except ValueError:
            return False
    return True


def incoming(graph, target, env):
    return [{"parent": name, "requirement": str(req)}
            for name, row in sorted(graph.items())
            for req in closure.active_requirements(row["requires_dist"],
                                                   row["selected_extras"], env)
            if closure.identifier(req)[0] == target]


def substitute_tile_root(roots, version):
    selected = [r for r in roots if closure.identifier(r)[0] == TILE]
    require(len(selected) == 1 and str(selected[0].specifier) == "==0.1.10"
            and not selected[0].extras and not selected[0].url
            and selected[0].marker is None, "unexpected TileLang root policy")
    return [Requirement(TILE + "==" + version) if r is selected[0] else r
            for r in roots]


def ext_candidate(row, frozen, graphs, source, catalog, env, work):
    report = {k: row[k] for k in ("name", "version", "file", "size", "url",
                                  "artifact_sha256")}
    path = work / row["file"]
    report["status"] = "CANDIDATE_BLOCKED"
    report["wheel_policy_verified"] = False
    try:
        require(row["size"] <= MAX_NATIVE, "extension archive over budget")
        setuptools_research.get_archive(row, work)
        report["bytes_verified"] = True
        # Even a malformed WHEEL can be examined inertly if its exact bytes
        # and RECORD are verified. This never changes the strict verdict.
        report["native_links"] = native_links(path, work)
        with zipfile.ZipFile(path) as z:
            _, files = lock.archive_inventory(z)
            wheel = [n for n in files if re.fullmatch(r"[^/]+\.dist-info/WHEEL", n)]
            require(len(wheel) == 1, "ambiguous WHEEL")
            msg = lock.header_message(z, files, wheel[0], 65536)
            report["root_is_purelib"] = [v if v.lower() in ("true", "false")
                                         else "NONCANONICAL"
                                         for v in msg.get_all("Root-Is-Purelib", [])]
        details = inventory.inspect_wheel(path, EXT, row["version"])
        if row.get("metadata_sha256"):
            enriched = {**row, **catalog.details(row), "selected_extras": []}
            require(archives.inspect(path, enriched)["wheel_policy_verified"],
                    "strict archive or sidecar rejected")
        else:
            enriched = {**row, **details, "selected_extras": []}
        report["wheel_policy_verified"] = True
        report["scenarios"] = {}
        for scope, graph in graphs.items():
            compiler = closure.MATCHED if scope == "torch_matched" else closure.HISTORICAL
            report["scenarios"][scope] = graph_check(
                {**graph, EXT: enriched}, closure.frozen_root_requirements(source, compiler), scope)
        report["status"] = ("CUDA_LINKAGE_BLOCKER"
                            if report["native_links"]["cuda_needed"]
                            else "REVIEW_REQUIRED_NOT_APPROVED")
    except ERRORS:
        pass
    finally:
        path.unlink(missing_ok=True)
    if row["version"] == frozen["version"]:
        report["matches_frozen_bytes"] = row["artifact_sha256"] == frozen["artifact_sha256"]
    return report


def tile_candidate(row, graphs, source, catalog, env):
    result = {k: row[k] for k in ("name", "version", "file", "artifact_sha256")}
    result["status"] = "METADATA_REVIEW_BLOCKED"
    try:
        candidate = {**row, **catalog.details(row), "selected_extras": []}
        result["metadata_basis"] = row["metadata_basis"]
        graph = graphs["torch_matched"]
        result["scenarios"] = {}
        for scope, graph in graphs.items():
            compiler = closure.MATCHED if scope == "torch_matched" else closure.HISTORICAL
            roots = substitute_tile_root(closure.frozen_root_requirements(source, compiler),
                                         row["version"])
            updated = {**graph, TILE: candidate}
            result["scenarios"][scope] = {
                "fixed_other_versions_metadata_compatible": graph_check(updated, roots, scope),
                "extension_incoming": incoming(updated, EXT, env),
                "ffi_incoming": incoming(updated, FFI, env)}
        result["status"] = "COUNTERFACTUAL_METADATA_ONLY"
    except ERRORS:
        pass
    return result


def selector_static(path, row, graph):
    """Review exact selector source/build metadata with no extraction or execution."""
    observed = inventory.selector_review(path)
    require(all(observed[k] == row[k] for k in archives.FIELDS),
            "selector metadata differs from frozen graph")
    build = None
    imports = set()
    calls = set()
    target_refs = 0
    py_count = 0
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            relative = member.name.split("/", 1)[-1]
            if relative != "pyproject.toml" and not relative.endswith(".py"):
                continue
            require(member.size <= 2 * 1024**2, "selector source inspection budget")
            with archive.extractfile(member) as stream:
                raw = stream.read(member.size + 1)
            require(len(raw) == member.size, "truncated selector source")
            if relative == "pyproject.toml":
                build = tomllib.loads(raw.decode())["build-system"]
                continue
            py_count += 1
            target_refs += raw.count(b"ROCM_SDK_TARGET_FAMILY")
            tree = ast.parse(raw)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.update(n.name.split(".")[0] for n in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.add(node.module.split(".")[0])
                elif isinstance(node, ast.Call):
                    fn = node.func
                    if isinstance(fn, ast.Attribute):
                        calls.add(fn.attr)
                    elif isinstance(fn, ast.Name):
                        calls.add(fn.id)
    require(build is not None and isinstance(build["requires"], list)
            and isinstance(build.get("build-backend"), str)
            and re.fullmatch(r"[A-Za-z0-9_.:]+", build["build-backend"]),
            "unresolved selector build backend")
    requirements = []
    for raw in build["requires"]:
        req = Requirement(raw)
        require(not req.url, "selector direct build URL requires review")
        name = closure.identifier(req)[0]
        selected = graph.get(name)
        requirements.append({"requirement": str(req), "frozen_version":
                             selected["version"] if selected else None,
                             "version_satisfies": bool(selected and
                                 req.specifier.contains(selected["version"], prereleases=True))})
    return {"status": "STATIC_SOURCE_REVIEW_NOT_BUILT",
            "archive_sha256": row["artifact_sha256"],
            "source_inventory_sha256": observed["source_inventory_sha256"],
            "build_file_sha256": observed["build_file_sha256"],
            "build_backend": build["build-backend"],
            "has_backend_path": "backend-path" in build,
            "build_requirements": requirements,
            "python_files": py_count, "explicit_target_token_count": target_refs,
            "sensitive_import_categories": sorted(imports & {
                "subprocess", "socket", "urllib", "requests", "ctypes", "shutil",
                "os", "importlib", "sys", "platform"}),
            "sensitive_call_categories": sorted(calls & {
                "system", "popen", "run", "check_call", "check_output", "Popen",
                "urlopen", "urlretrieve", "connect", "CDLL", "eval", "exec",
                "import_module", "getenv", "get", "environ", "copy", "copytree"}),
            "source_execution_performed": False}


def git_blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def extension_source_review(catalog, work, retain=None):
    """Exact publisher sdist and the three reviewed upstream source identities."""
    name = EXT
    raw = catalog.request(inventory.PYPI + name + "/", closure.PYPI_HOST,
                          closure.MAX_INDEX, name, "application/vnd.pypi.simple.v1+json")
    require(raw is not None, "missing publisher index")
    index = json.loads(raw, object_pairs_hook=lock.unique_object)
    from packaging.utils import canonicalize_name
    require(canonicalize_name(index["name"]) == name, "source index identity")
    filename = "torch_c_dlpack_ext-0.1.5.tar.gz"
    matches = [r for r in index["files"] if r.get("filename") == filename]
    require(len(matches) == 1, "ambiguous publisher sdist")
    row = matches[0]
    from urllib.parse import unquote
    parts = inventory.validated_url(row["url"], closure.FILE_HOST)
    require(row.get("yanked") in (False, None) and not parts.fragment
            and unquote(parts.path.rsplit("/", 1)[-1]) == filename
            and row["hashes"]["sha256"] == EXT_SOURCE_SHA
            and type(row["size"]) is int and 0 < row["size"] <= 1024**2,
            "publisher sdist differs from reviewed hash")
    path = work / filename
    try:
        size, digest = inventory.download_artifact(
            {"url": row["url"], "index_sha256": EXT_SOURCE_SHA}, path, row["size"])
        require(size == row["size"] and digest == EXT_SOURCE_SHA and
                archives.sha(path) == digest, "sdist identity mismatch")
        files = {}
        seen = set()
        total = 0
        with tarfile.open(path, "r:gz") as archive:
            for member in archive:
                parts = member.name.rstrip("/").split("/")
                require(len(seen) < 256 and len(parts) >= 1 and
                        parts[0] == filename.removesuffix(".tar.gz") and
                        all(p not in ("", ".", "..") for p in parts) and
                        "\\" not in member.name and
                        not any(ord(ch) < 32 or ord(ch) == 127 for ch in member.name) and
                        member.name.rstrip("/") not in seen and
                        (member.isfile() or member.isdir()) and
                        0 <= member.size <= 2 * 1024**2 - total,
                        "unsafe or over-budget extension source archive")
                seen.add(member.name.rstrip("/"))
                total += member.size
                if member.isfile():
                    with archive.extractfile(member) as stream:
                        contents = stream.read(member.size + 1)
                    require(len(contents) == member.size and len(parts) > 1,
                            "truncated source member")
                    files["/".join(parts[1:])] = contents
        identities = {name: git_blob(files[name]) for name in EXT_SOURCE_BLOBS}
        require(identities == EXT_SOURCE_BLOBS, "source does not match reviewed publisher commit")
        cfg = tomllib.loads(files["pyproject.toml"].decode())
        require(canonicalize_name(cfg["project"]["name"]) == EXT and
                cfg["project"]["version"] == "0.1.5", "sdist project identity mismatch")
        if retain is not None:
            with retain.open("xb") as stream:
                stream.write(path.read_bytes())
        return {"status": "EXACT_SOURCE_BYTES_MATCH_NOT_APPROVED",
                "sha256": digest, "publisher_commit": EXT_SOURCE_COMMIT,
                "build_file_git_blobs": identities,
                "build_backend": cfg["build-system"]["build-backend"],
                "build_requirements": cfg["build-system"]["requires"],
                "has_backend_path": bool(cfg["build-system"].get("backend-path")),
                "runtime_requirements": cfg["project"]["dependencies"],
                "license_notice_present": "LICENSE" in files and "NOTICE" in files,
                "source_member_count": len(files), "source_execution_performed": False}
    finally:
        path.unlink(missing_ok=True)


def ffi_loader_review(row, work):
    """Check the pinned FFI wheel's actual source, not current upstream main."""
    path = work / row["file"]
    try:
        require(row["size"] <= archives.MAX_ARCHIVE, "FFI archive over budget")
        setuptools_research.get_archive(row, work)
        details = inventory.inspect_wheel(path, FFI, row["version"])
        require(all(details[k] == row[k] for k in archives.FIELDS),
                "FFI metadata differs from frozen graph")
        with zipfile.ZipFile(path) as z:
            _, files = lock.archive_inventory(z)
            name = "tvm_ffi/_optional_torch_c_dlpack.py"
            require(name in files and files[name].file_size <= 1024**2,
                    "FFI loader missing or oversized")
            raw = z.read(files[name])
        require(row["version"] == "0.1.11" and git_blob(raw) == FFI_LOADER_BLOB,
                "FFI loader differs from reviewed source")
        return {"status": "EXACT_LOADER_MATCH_NOT_RUNTIME_PROOF",
                "archive_sha256": row["artifact_sha256"],
                "source_commit": FFI_SOURCE_COMMIT, "loader_git_blob": git_blob(raw),
                "rocm_override": b"prefer_rocm_override" in raw,
                "explicit_rocm_build_arg": b"--build-with-rocm" in raw,
                "legacy_major_minor_cache_name": b"torch{major}{minor}-{device}{suffix}" in raw,
                "disable_env_present": b"TVM_FFI_DISABLE_TORCH_C_DLPACK" in raw,
                "source_execution_performed": False}
    finally:
        path.unlink(missing_ok=True)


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
    with tempfile.TemporaryDirectory(prefix="r2o-stage1-") as tmp:
        work = Path(tmp)
        data, graphs, csha = archives.frozen_graphs(args.input, work)
        env = data["target_marker_environment"]
        graph = graphs["torch_matched"]
        catalog = closure.Catalog(work, env, list(sys_tags()))
        ext_rows = catalog.candidates(EXT)
        require(0 < len(ext_rows) <= MAX_EXT, "extension catalog over budget")
        # Include the exact frozen artifact even if the publisher's preferred
        # wheel changes. Distinct current artifact identity is not equivalence.
        original = graph[EXT]
        if all(r["artifact_sha256"] != original["artifact_sha256"] for r in ext_rows):
            ext_rows = [original, *ext_rows]
        extensions = [ext_candidate(r, original, graphs, args.source, catalog, env, work)
                      for r in ext_rows]
        tiles = [tile_candidate(r, graphs, args.source, catalog, env)
                 for r in catalog.candidates(TILE) if r["version"] in TILE_VERSIONS]
        selector = graph["rocm"]
        path = work / selector["file"]
        try:
            setuptools_research.get_archive(selector, work)
            selector_result = selector_static(path, selector, graph)
        except ERRORS:
            selector_result = {"status": "SELECTOR_REVIEW_BLOCKED"}
        finally:
            path.unlink(missing_ok=True)
        try:
            extension_source = extension_source_review(catalog, work)
        except ERRORS:
            extension_source = {"status": "EXTENSION_SOURCE_REVIEW_BLOCKED"}
        try:
            ffi_loader = ffi_loader_review(graph[FFI], work)
        except ERRORS:
            ffi_loader = {"status": "FFI_LOADER_REVIEW_BLOCKED"}
        queries = {(r["name"], r["version"]): [{"basis": "exact_public_version",
                    "scopes": ["stage1_remediation"]}] for r in extensions + tiles}
        advisory = screen.screen(queries)
        report = {"schema": 1, "revision": args.revision, "approval": "NOT_APPROVED",
                  "frozen_closure_sha256": csha, "extension_candidates": extensions,
                  "tilelang_candidates": tiles, "selector": selector_result,
                  "extension_source": extension_source, "ffi_loader": ffi_loader,
                  "frozen_extension_incoming": incoming(graph, EXT, env),
                  "frozen_ffi_incoming": incoming(graph, FFI, env),
                  "advisories": advisory, "production_pins_changed": False,
                  "native_abi_qualified": False}
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
        print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
