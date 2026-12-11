# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare a separately identified ROCm DLPack source-build candidate.

Preparation is inert. The generated build script is for a reviewed, offline
disposable CPU build environment, never a production venv or serving process.
No wheel is repaired, renamed, or approved by this tool.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

from packaging.tags import sys_tags

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2o_dependency_closure as closure
import r2o_dependency_inventory as inventory
import r2o_install_lock as lock
import r2o_research_archives as archives
import r2o_setuptools_research as setuptools_research
import r2o_stage1_research as stage1

VERSION = "0.1.5+r2o.rocm101.torch213"
TORCH = "2.13.0+rocm10.1.0"
FFI = "0.1.16"
FFI_SHA = "30e63c6fee0028fb0458253752ffe31a7b27f123589edaabdc9132e8b6cb6285"
FFI_COMMIT = "e2179b2e82d39be91076da07d840720b6e706359"
FFI_BUILDER = "tvm_ffi/utils/_build_optional_torch_c_dlpack.py"
FFI_BUILDER_BLOB = "703811594a4421836be1dd20ba004f1c47511504"
FFI_LOADER_BLOB = "3a0a4c5b04652ebd48f0084bdebf6a0aca9fcf0f"
LIBRARY = "libtorch_c_dlpack_addon_torch213-rocm.so"
SDIST_FILES = {
    **stage1.EXT_SOURCE_BLOBS,
    "torch_c_dlpack_ext/__init__.py": "9cb6f9f8683ebbcb205e127963b196c88e9db2f4",
    "LICENSE": "8dada3edaf50dbc082c9a125058f25def75e625a",
    "NOTICE": "9e6e2afb76e0259d9120e5d697c0bf9a12cb22b3",
    "README.md": "a3ac58c0179a65f533d280e7f878821540e97cf2",
}
FFI_LICENSES = {
    "licenses/LICENSE.dlpack.txt": "20a9c8a7b4dce845c8bfa24bf5cd8fbd6beab479",
    "licenses/LICENSE.pytorch.txt": "966a609b61e537d94133d6dfbcf9d0a9a1c04e5a",
    "licenses/NOTICE.pytorch.txt": "6effb8b5d70709f90835f2f5d646352fd77b6943",
}
require = stage1.require


def source_files(path):
    require(path.stat().st_size <= 1024**2 and archives.sha(path) == stage1.EXT_SOURCE_SHA,
            "extension sdist identity mismatch")
    files, seen, total = {}, set(), 0
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            name = member.name.rstrip("/")
            parts = name.split("/")
            require(len(seen) < 256 and name not in seen and
                    parts[0] == "torch_c_dlpack_ext-0.1.5" and
                    all(p not in ("", ".", "..") for p in parts) and
                    "\\" not in name and all(32 <= ord(c) < 127 for c in name) and
                    (member.isfile() or member.isdir()) and
                    0 <= member.size <= 2 * 1024**2 - total,
                    "invalid extension source inventory")
            seen.add(name)
            total += member.size
            if member.isfile():
                require(len(parts) > 1, "invalid source root")
                relative = "/".join(parts[1:])
                if relative in SDIST_FILES:
                    with archive.extractfile(member) as stream:
                        raw = stream.read(member.size + 1)
                    require(len(raw) == member.size and
                            stage1.git_blob(raw) == SDIST_FILES[relative],
                            "reviewed extension source differs")
                    files[relative] = raw
    require(set(files) == set(SDIST_FILES), "reviewed extension source missing")
    return files


def ffi_generator(path):
    require(path.stat().st_size <= archives.MAX_ARCHIVE and archives.sha(path) == FFI_SHA,
            "FFI wheel digest mismatch")
    require(lock.wheel_metadata(path) == ("apache-tvm-ffi", FFI),
            "FFI wheel identity mismatch")
    with zipfile.ZipFile(path) as archive:
        _, files = lock.archive_inventory(archive)
        loader = "tvm_ffi/_optional_torch_c_dlpack.py"
        require(all(name in files and files[name].file_size <= 1024**2
                    for name in (loader, FFI_BUILDER)), "FFI build source missing")
        raw = archive.read(files[FFI_BUILDER])
        require(stage1.git_blob(raw) == FFI_BUILDER_BLOB and
                stage1.git_blob(archive.read(files[loader])) == FFI_LOADER_BLOB,
                "FFI generator/loader source mismatch")
    return raw


def derive_core(raw):
    """Preserve the upstream capsule implementation and existing API preference."""
    require(stage1.git_blob(raw) == SDIST_FILES["torch_c_dlpack_ext/core.py"],
            "unreviewed original loader")
    source = raw.decode("utf-8")
    def replace(old, new):
        nonlocal source
        require(source.count(old) == 1, "upstream loader anchor changed")
        source = source.replace(old, new)
    replace("import ctypes\n", "import ctypes\nimport hashlib\nimport json\n")
    replace("from packaging.version import Version\n", "import platform\n")
    replace('    if hasattr(torch.Tensor, "__dlpack_c_exchange_api__") or hasattr(\n',
            '''    # R2O research derivative: validate the precise build before using
    # either an existing Torch API or this explicitly ROCm-targeted addon.
    identity = json.loads((Path(__file__).parent / "_r2o_build.json").read_text())
    if (sys.platform != "linux" or platform.machine() != "x86_64"
            or sys.version_info[:2] != (3, 12)
            or torch.__version__ != identity["torch_version"]
            or torch.version.cuda is not None or torch.version.hip is None
            or torch.version.hip != identity["hip_version"]
            or bool(torch.compiled_with_cxx11_abi()) != identity["cxx11abi"]):
        raise ImportError("R2O DLPack research wheel ABI mismatch")
    if hasattr(torch.Tensor, "__dlpack_c_exchange_api__") or hasattr(
''')
    start = source.index("    version = Version(torch.__version__)")
    end = source.index("    lib = ctypes.CDLL(str(lib_path))", start)
    source = source[:start] + '''    lib_path = Path(__file__).parent / "libtorch_c_dlpack_addon_torch213-rocm.so"
    if not lib_path.is_file() or lib_path.is_symlink():
        raise ImportError("R2O DLPack research library missing")
    with lib_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != identity["library_sha256"]:
            raise ImportError("R2O DLPack research library digest mismatch")
''' + source[end:]
    replace("    dlpack_exchange_api_ptr_as_int = func()\n",
            '''    dlpack_exchange_api_ptr_as_int = func()
    if not dlpack_exchange_api_ptr_as_int:
        raise ImportError("R2O DLPack exchange API returned a null pointer")
''')
    compile(source, "derived-core.py", "exec")
    return source.encode("utf-8")


PROJECT = f"""[build-system]
requires = ["setuptools==84.1.0", "wheel==0.48.0"]
build-backend = "setuptools.build_meta"

[project]
name = "torch_c_dlpack_ext"
version = "{VERSION}"
requires-python = ">=3.12,<3.13"
description = "R2O research-only ROCm source derivative of torch-c-dlpack-ext"
readme = "README.r2o.md"
license = "Apache-2.0"
license-files = ["LICENSE", "NOTICE", "licenses/*.txt"]
dependencies = ["torch=={TORCH}"]

[tool.setuptools]
packages = ["torch_c_dlpack_ext"]
include-package-data = false

[tool.setuptools.package-data]
torch_c_dlpack_ext = ["{LIBRARY}", "_r2o_build.json"]
"""

SETUP = r'''# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from pathlib import Path

from setuptools import Distribution, setup

package = Path(__file__).resolve().parent / "torch_c_dlpack_ext"
lib = package / "libtorch_c_dlpack_addon_torch213-rocm.so"
identity = package / "_r2o_build.json"
if not lib.is_file() or lib.is_symlink() or not identity.is_file() or identity.is_symlink():
    raise RuntimeError("Use the explicit offline ROCm build procedure first")
with lib.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != json.loads(
            identity.read_text())["library_sha256"]:
        raise RuntimeError("Native research library digest mismatch")


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(distclass=BinaryDistribution)
'''

# Kept as generated source so the reviewed input tree is independent of
# the repository and the build does not need GitHub credentials or network.
BUILD = r'''# SPDX-License-Identifier: Apache-2.0
"""Offline research compiler entry point. Run only in a disposable sandbox."""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "torch_c_dlpack_ext"
LIBRARY = PACKAGE / "libtorch_c_dlpack_addon_torch213-rocm.so"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", type=Path, required=True)
    parser.add_argument("--compiler-sha256", required=True)
    parser.add_argument("--rocm-home", type=Path, required=True)
    parser.add_argument("--build-input-manifest", type=Path, required=True)
    parser.add_argument("--build-input-manifest-sha256", required=True)
    parser.add_argument("--source-plan-sha256", required=True)
    parser.add_argument("--wheelhouse", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(sys.platform == "linux" and platform.machine() == "x86_64"
            and sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12)
            and os.getuid() != 0, "requires non-root CPython 3.12 Linux x86_64")
    interfaces = {line.split(":", 1)[0].strip()
                  for line in Path("/proc/net/dev").read_text().splitlines()[2:]}
    require(interfaces <= {"lo"} and not any(Path(p).exists() for p in (
        "/dev/kfd", "/dev/dri", "/var/run/docker.sock", "/home/runner")),
        "requires a network-disabled disposable CPU sandbox")
    require(not any("TOKEN" in k or k.startswith("GITHUB_") for k in os.environ),
            "credentials present in build environment")
    require(all(re.fullmatch(r"[0-9a-f]{64}", value) for value in (
        args.compiler_sha256, args.build_input_manifest_sha256, args.source_plan_sha256)),
        "invalid build digest")
    require(args.compiler.is_absolute() and args.rocm_home.is_absolute() and
            args.output.is_absolute(), "explicit absolute build paths required")
    compiler = args.compiler.resolve(strict=True)
    require(compiler.is_file() and os.access(compiler, os.X_OK) and
            sha(compiler) == args.compiler_sha256, "compiler identity mismatch")
    rocm = args.rocm_home.resolve(strict=True)
    require(rocm.is_dir(), "invalid ROCm SDK root")
    require(not LIBRARY.exists() and not (PACKAGE / "_r2o_build.json").exists()
            and not args.output.exists(), "fresh build/output directories required")
    for key in ("HSA_OVERRIDE_GFX_VERSION", "CUDA_HOME", "CUDA_PATH", "CFLAGS",
                "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "LD_PRELOAD",
                "TVM_FFI_JIT_EXTRA_CFLAGS", "TVM_FFI_JIT_EXTRA_LDFLAGS"):
        require(key not in os.environ, "unreviewed compiler/environment override")
    plan_path = ROOT / "r2o-source-plan.json"
    require(plan_path.is_file() and not plan_path.is_symlink()
            and plan_path.stat().st_size <= 1024**2
            and sha(plan_path) == args.source_plan_sha256, "source plan identity mismatch")
    plan = json.loads(plan_path.read_text())
    require(plan["status"] == "PREPARED_SOURCE_NOT_BUILT" and
            plan["approval"] == "NOT_APPROVED" and
            plan["version"] == "0.1.5+r2o.rocm101.torch213", "invalid research source plan")
    for relative, digest in plan["source_files_sha256"].items():
        require(not relative.startswith("/") and "\\" not in relative
                and all(p not in ("", ".", "..") for p in relative.split("/")),
                "invalid prepared source path")
        path = ROOT / relative
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT)
                and sha(path) == digest, "prepared source identity changed")
    manifest_path = args.build_input_manifest
    require(manifest_path.is_file() and not manifest_path.is_symlink()
            and manifest_path.stat().st_size <= 16 * 1024**2
            and sha(manifest_path) == args.build_input_manifest_sha256,
            "build input manifest digest mismatch")
    manifest = json.loads(manifest_path.read_text())
    require(manifest["schema"] == 1 and manifest["approval"] == "NOT_APPROVED"
            and manifest["status"] == "NATIVE_BUILD_INPUT_IDENTITIES_RESEARCH_ONLY"
            and not manifest["unresolved"], "incomplete research build manifest")
    wheelhouse = args.wheelhouse.resolve(strict=True)
    require(wheelhouse.is_dir() and not args.wheelhouse.is_symlink(),
            "invalid offline wheelhouse")
    expected, filenames = {}, set()
    rows = manifest["artifacts"]
    require(0 < len(rows) <= 100, "build input count")
    for row in rows:
        name, version, file = row["name"], row["version"], row["file"]
        require(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name)
                and name not in expected and name not in ("vllm", "alu-attn", "torch-c-dlpack-ext")
                and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+!-]*\.whl", file)
                and file not in filenames and re.fullmatch(r"[0-9a-f]{64}", row["artifact_sha256"]),
                "invalid or duplicate build input")
        path = wheelhouse / file
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == row["size"]
                and sha(path) == row["artifact_sha256"], "offline wheel identity mismatch")
        expected[name] = version
        filenames.add(file)
    require({p.name for p in wheelhouse.iterdir()} == filenames,
            "unreviewed wheelhouse contents")
    observed = {}
    for dist in md.distributions():
        name = re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
        require(name not in observed, "duplicate installed build distribution")
        observed[name] = dist.version
    require(observed == expected, "installed build environment differs from exact manifest")
    require(expected["triton"] == "3.8.0+git669b31ac.rocm10.1.0",
            "native build requires metadata-compatible Triton")
    os.environ["ROCM_HOME"] = str(rocm)
    os.environ["ROCM_PATH"] = str(rocm)
    os.environ["ROCM_SDK_TARGET_FAMILY"] = "gfx1030"
    os.environ["TVM_FFI_DISABLE_TORCH_C_DLPACK"] = "1"  # build only
    os.environ["SOURCE_DATE_EPOCH"] = "1700000000"
    require(md.version("torch") == "2.13.0+rocm10.1.0" and
            md.version("apache-tvm-ffi") == "0.1.16" and
            md.version("setuptools") == "84.1.0" and md.version("wheel") == "0.48.0"
            and md.version("rocm") == "10.1.0", "unexpected build environment")
    import torch
    require(torch.__version__ == "2.13.0+rocm10.1.0" and torch.version.hip is not None
            and torch.version.cuda is None, "requires exact ROCm Torch")
    ffi = md.distribution("apache-tvm-ffi")
    installed = Path(ffi.locate_file("tvm_ffi/utils/_build_optional_torch_c_dlpack.py"))
    generator = ROOT / "upstream_generator.py"
    require(sha(installed) == sha(generator), "installed FFI generator differs")
    # Do not infer backend from GPU visibility; no GPU is needed to compile
    # the host-side DLPack addon against the reviewed ROCm headers/libraries.
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    require(all((torch_lib / name).is_file() for name in ("libtorch_hip.so", "libc10_hip.so")),
            "review exact Torch ROCm shared library layout")
    env = {**os.environ, "CXX": str(compiler),
           "TVM_FFI_JIT_EXTRA_LDFLAGS":
               "-Wl,--no-as-needed -ltorch_hip -lc10_hip -Wl,--as-needed"}
    build = ROOT / "native-build"
    build.mkdir()
    subprocess.run([sys.executable, "-I", str(generator), "--build-with-rocm",
                    "--build-dir", str(build), "--output-dir", str(PACKAGE),
                    "--libname", LIBRARY.name], env=env, cwd=ROOT, check=True,
                   timeout=900)
    require(LIBRARY.is_file() and not LIBRARY.is_symlink()
            and 64 <= LIBRARY.stat().st_size <= 32 * 1024**2, "missing native library")
    # Library is inspected again by the independent inert wheel verifier.
    proc = subprocess.run(["readelf", "-d", "--wide", str(LIBRARY)], check=True,
                          capture_output=True, text=True, timeout=20)
    needed = re.findall(r"Shared library: \[([^\]]+)\]", proc.stdout)
    require(needed and not any(re.match(
        r"lib(?:cuda|cudart|torch_cuda|c10_cuda|cublas|nvrtc|nccl)(?:[_.-]|$)", x, re.I)
        for x in needed), "unexpected CUDA linkage")
    require(any(re.match(r"lib(?:torch_hip|c10_hip|amdhip64)(?:[_.-]|$)", x)
                for x in needed), "no direct ROCm linkage; review generator/linker")
    identity = {"torch_version": torch.__version__, "hip_version": torch.version.hip,
                "cxx11abi": bool(torch.compiled_with_cxx11_abi()),
                "compiler_sha256": args.compiler_sha256,
                "source_plan_sha256": args.source_plan_sha256,
                "build_input_manifest_sha256": args.build_input_manifest_sha256,
                "generator_sha256": sha(generator), "library_sha256": sha(LIBRARY),
                "needed": sorted(set(needed)), "status": "RESEARCH_ONLY"}
    (PACKAGE / "_r2o_build.json").write_text(json.dumps(identity, sort_keys=True) + "\n")
    # The upstream file lock belongs to the build only, not the distribution.
    (PACKAGE / (LIBRARY.name + ".lock")).unlink(missing_ok=True)
    args.output.mkdir()
    os.chdir(ROOT)
    from setuptools import build_meta
    print(build_meta.build_wheel(str(args.output)))


if __name__ == "__main__":
    main()
'''


def prepare(sdist, ffi_wheel, licenses, output):
    """Stage exact licensed source and explicit derivative; execute nothing."""
    originals = source_files(sdist)
    generator = ffi_generator(ffi_wheel)
    require(set(licenses) == set(FFI_LICENSES) and all(
        len(raw) <= 1024**2 and stage1.git_blob(raw) == FFI_LICENSES[name]
        for name, raw in licenses.items()), "FFI license source mismatch")
    files = {name: originals[name] for name in (
        "LICENSE", "NOTICE", "README.md", "torch_c_dlpack_ext/__init__.py")}
    files.update(licenses)
    files["torch_c_dlpack_ext/core.py"] = derive_core(originals["torch_c_dlpack_ext/core.py"])
    files["upstream_generator.py"] = generator
    files["pyproject.toml"] = PROJECT.encode()
    files["setup.py"] = SETUP.encode()
    files["build_rocm.py"] = BUILD.encode()
    files["README.r2o.md"] = (
        "Research-only ROCm derivative of Apache TVM FFI torch-c-dlpack-ext 0.1.5.\n"
        "Modified loader, explicit ROCm build and local version by R2O. Original license "
        "and notices preserved; generator from Apache TVM FFI 0.1.16 with PyTorch/DLPack "
        "license notices included. Not an upstream release or production approval.\n"
        f"Extension source: {stage1.EXT_SOURCE_COMMIT}\nFFI generator: {FFI_COMMIT}\n"
    ).encode()
    output.mkdir(mode=0o700)
    for relative, raw in sorted(files.items()):
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(raw)
    plan = {"schema": 1, "status": "PREPARED_SOURCE_NOT_BUILT",
            "approval": "NOT_APPROVED", "distribution": stage1.EXT, "version": VERSION,
            "target": "CPython 3.12 Linux x86_64 ROCm 10.1", "torch": TORCH,
            "ffi": FFI, "ffi_wheel_sha256": FFI_SHA,
            "sdist_sha256": stage1.EXT_SOURCE_SHA,
            "extension_commit": stage1.EXT_SOURCE_COMMIT, "ffi_commit": FFI_COMMIT,
            "source_files_sha256": {name: hashlib.sha256(raw).hexdigest()
                                    for name, raw in sorted(files.items())},
            "native_compile_performed": False, "native_abi_qualified": False}
    with (output / "r2o-source-plan.json").open("x") as stream:
        json.dump(plan, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return {**plan, "source_plan_sha256": archives.sha(output / "r2o-source-plan.json")}


def hosted_prepare(catalog, work):
    """Acquire exact public sources and stage a private inert recipe."""
    sdist = work / "verified-extension-source.tar.gz"
    stage1.extension_source_review(catalog, work, retain=sdist)
    rows = [r for r in catalog.candidates("apache-tvm-ffi")
            if r["version"] == FFI and r["artifact_sha256"] == FFI_SHA]
    require(len(rows) == 1, "reviewed FFI wheel unavailable")
    ffi = setuptools_research.get_archive(rows[0], work)
    try:
        licenses = {}
        for name in FFI_LICENSES:
            url = "https://raw.githubusercontent.com/apache/tvm-ffi/" + FFI_COMMIT + "/" + name
            licenses[name] = catalog.request(url, {"raw.githubusercontent.com"}, 1024**2,
                                             "apache-tvm-ffi", "application/octet-stream")
        return prepare(sdist, ffi, licenses, work / "dlpack-source-recipe")
    finally:
        ffi.unlink(missing_ok=True)
        sdist.unlink(missing_ok=True)


def verify_candidate(path, work, plan=None, plan_sha=None, build_identity=None):
    """Independent inert validation of a built derivative, not authorization."""
    require(path.stat().st_size <= 64 * 1024**2, "native research wheel too large")
    details = inventory.inspect_wheel(path, stage1.EXT, VERSION)
    from packaging.specifiers import SpecifierSet
    require(path.name == "torch_c_dlpack_ext-" + VERSION + "-cp312-cp312-linux_x86_64.whl"
            and [str(closure.as_requirement(r)) for r in details["requires_dist"]] == ["torch==" + TORCH]
            and not details["provides_extra"] and SpecifierSet(details["requires_python"]) ==
            SpecifierSet(">=3.12,<3.13"), "unexpected native wheel dependency or tags")
    with zipfile.ZipFile(path) as z:
        _, files = lock.archive_inventory(z)
        wheel = [n for n in files if re.fullmatch(r"[^/]+\.dist-info/WHEEL", n)]
        require(len(wheel) == 1 and lock.header_message(z, files, wheel[0], 65536)
                .get_all("Root-Is-Purelib") == ["false"], "expected native binary wheel")
        lib = "torch_c_dlpack_ext/" + LIBRARY
        identity = "torch_c_dlpack_ext/_r2o_build.json"
        require(lib in files and identity in files and files[identity].file_size <= 65536
                and files[lib].file_size <= 32 * 1024**2, "native identity missing")
        manifest = json.loads(z.read(files[identity]), object_pairs_hook=lock.unique_object)
        require(isinstance(manifest, dict) and set(manifest) == {
            "torch_version", "hip_version", "cxx11abi", "compiler_sha256",
            "source_plan_sha256", "build_input_manifest_sha256", "generator_sha256",
            "library_sha256", "needed", "status"}, "native identity schema mismatch")
        require(all(isinstance(manifest[k], str) and lock.SHA.fullmatch(manifest[k])
                    for k in ("compiler_sha256", "source_plan_sha256",
                              "build_input_manifest_sha256", "generator_sha256",
                              "library_sha256")), "invalid native build digest")
        require(isinstance(manifest["hip_version"], str) and
                re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}(?:[A-Za-z0-9.+_-]{0,80})?",
                             manifest["hip_version"]),
                "unexpected native HIP version")
        if build_identity is not None:
            require(manifest["compiler_sha256"] == build_identity["compiler_sha256"] and
                    manifest["build_input_manifest_sha256"] == build_identity["manifest_sha256"]
                    and (build_identity.get("hip_version") is None or
                         manifest["hip_version"] == build_identity["hip_version"])
                    and (build_identity.get("cxx11abi") is None or
                         manifest["cxx11abi"] == build_identity["cxx11abi"]),
                    "native compiler or input manifest identity mismatch")
        with z.open(files[lib]) as stream:
            header = stream.read(64)
        import struct
        require(header[:7] == b"\x7fELF\x02\x01\x01" and len(header) >= 64
                and struct.unpack_from("<HHI", header, 16) == (3, 62, 1),
                "expected Linux x86_64 shared object")
        if plan is not None:
            require(plan_sha is not None and manifest["source_plan_sha256"] == plan_sha
                    and plan["status"] == "PREPARED_SOURCE_NOT_BUILT"
                    and plan["version"] == VERSION, "native source plan mismatch")
            for name in ("torch_c_dlpack_ext/__init__.py", "torch_c_dlpack_ext/core.py"):
                require(name in files and hashlib.sha256(z.read(files[name])).hexdigest() ==
                        plan["source_files_sha256"][name], "native loader source mismatch")
            require(manifest["generator_sha256"] == plan["source_files_sha256"]["upstream_generator.py"],
                    "native generator source mismatch")
            for name in ("LICENSE", "NOTICE", *FFI_LICENSES):
                expected = plan["source_files_sha256"][name]
                matches = [n for n in files if ".dist-info/licenses/" in n and
                           n.endswith("/" + name)]
                require(len(matches) == 1 and hashlib.sha256(z.read(files[matches[0]])).hexdigest()
                        == expected, "native wheel license identity mismatch")
        require(manifest["torch_version"] == TORCH and
                manifest["status"] == "RESEARCH_ONLY" and
                type(manifest["cxx11abi"]) is bool and
                hashlib.sha256(z.read(files[lib])).hexdigest() == manifest["library_sha256"],
                "native identity mismatch")
    native = stage1.native_links(path, work)
    require(isinstance(manifest["needed"], list) and manifest["needed"] == native["needed"],
            "native ELF dependency declaration differs")
    require(native["elf_count"] == 1 and not native["cuda_needed"] and any(re.match(
        r"lib(?:torch_hip|c10_hip|amdhip64)(?:[_.-]|$)", n) for n in native["needed"]),
        "ROCm linkage review blocked")
    return {"status": "NATIVE_WHEEL_RESEARCH_ONLY", "approval": "NOT_APPROVED",
            "name": stage1.EXT, "version": VERSION, "file": path.name,
            "artifact_sha256": archives.sha(path), "size": path.stat().st_size,
            "metadata": {k: details[k] for k in archives.FIELDS},
            "native_links": native, "source_plan_matched": plan is not None,
            "build_identity_matched": build_identity is not None,
            "compiler_sha256": manifest["compiler_sha256"],
            "build_input_manifest_sha256": manifest["build_input_manifest_sha256"],
            "hip_version": manifest["hip_version"], "cxx11abi": manifest["cxx11abi"],
            "library_sha256": manifest["library_sha256"], "native_abi_qualified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    for arg in ("sdist", "ffi-wheel", "ffi-source", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p = sub.add_parser("verify")
    p.add_argument("--wheel", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--build-input-manifest-sha256", required=True)
    p.add_argument("--compiler-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "prepare":
        licenses = {name: (args.ffi_source / name).read_bytes() for name in FFI_LICENSES}
        result = prepare(args.sdist, args.ffi_wheel, licenses, args.output)
    else:
        with tempfile.TemporaryDirectory(prefix="r2o-dlpack-verify-") as temp:
            require(args.plan.stat().st_size <= 1024**2 and archives.sha(args.plan) ==
                    args.plan_sha256, "source plan digest mismatch")
            plan = json.loads(args.plan.read_text(), object_pairs_hook=lock.unique_object)
            require(lock.SHA.fullmatch(args.build_input_manifest_sha256) and
                    lock.SHA.fullmatch(args.compiler_sha256), "invalid expected build digest")
            result = verify_candidate(args.wheel, Path(temp), plan, args.plan_sha256,
                                      {"compiler_sha256": args.compiler_sha256,
                                       "manifest_sha256": args.build_input_manifest_sha256})
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
