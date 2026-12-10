# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Identify and audit a newly built R2O candidate wheel before installation."""

import argparse
import base64
import csv
import hashlib
import io
import importlib.util
import json
import re
import os
import stat
import struct
import subprocess
import sysconfig
import zipfile
from email.parser import BytesParser
from pathlib import Path

from packaging.tags import cpython_tags, parse_tag
from packaging.utils import parse_wheel_filename
from packaging.version import Version

UPSTREAM_VERSION = "0.34.1.dev0"
R2O_CANDIDATE = "0.12.1.rc1"
PROFILE = "rocm101"
LICENSES = ("LICENSE", "NOTICE", "vllm/third_party/triton_kernels/LICENSE",
            "vllm/third_party/flash_linear_attention/LICENSE")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(value, length):
    require(re.fullmatch(f"[0-9a-f]{{{length}}}", value), "invalid full digest")
    return value


def wheel_version(revision):
    return f"{UPSTREAM_VERSION}+r2o.{R2O_CANDIDATE}.{PROFILE}.g{sha(revision, 40)[:12]}"


def stream_hash(stream):
    return hashlib.file_digest(stream, "sha256")


def verify_inputs(source, revision, tree, lock_file, lock):
    """Check the selected checkout and independently approved lock bytes."""
    revision, tree, lock = sha(revision, 40), sha(tree, 40), sha(lock, 64)
    require(lock_file.is_file() and not lock_file.is_symlink(), "expected regular lock")
    with lock_file.open("rb") as stream:
        require(stream_hash(stream).hexdigest() == lock, "source lock digest mismatch")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_NO_REPLACE_OBJECTS="1", GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_NO_LAZY_FETCH="1",
               GIT_OPTIONAL_LOCKS="0")

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(source), "-c", "core.fsmonitor=false", *args],
            env=env, text=True).strip()

    require(git("rev-parse", "--show-toplevel") == str(source.resolve()),
            "source must be the checkout root")
    require(git("rev-parse", "--verify", "HEAD^{commit}") == revision,
            "source commit mismatch")
    require(git("rev-parse", "--verify", "HEAD^{tree}") == tree,
            "source tree mismatch")
    require(not git("status", "--porcelain", "--untracked-files=no"),
            "tracked build source is dirty")


def member_inventory(z):
    """Reject ambiguous, encrypted or nonregular ZIP paths before reading."""
    seen, files, directories = set(), {}, set()
    for member in z.infolist():
        path = member.filename.removesuffix("/")
        require(member.orig_filename == member.filename
                and path and not path.startswith("/") and "\\" not in path
                and all(p not in ("", ".", "..") for p in path.split("/"))
                and not any(ord(ch) < 32 or ord(ch) == 127 for ch in path),
                "unsafe wheel member")
        require(path not in seen, "duplicate or conflicting wheel member")
        seen.add(path)
        mode = stat.S_IFMT(member.external_attr >> 16)
        require(mode in (0, stat.S_IFDIR if member.is_dir() else stat.S_IFREG)
                and not member.flag_bits & 1, "non-regular or encrypted wheel member")
        if member.is_dir():
            directories.add(path)
        else:
            files[path] = member
    for path in seen:
        require(not any(str(p) in files for p in Path(path).parents),
                "wheel member has a file ancestor")
    return files, directories


def message(z, files, path, maximum):
    require(path in files and files[path].file_size <= maximum,
            "missing or oversized " + path.rsplit("/", 1)[-1])
    result = BytesParser().parsebytes(z.read(files[path]))
    require(not result.defects, "invalid wheel metadata headers")
    return result


def audit(wheel, source, revision, tree, lock):
    revision, tree, lock = sha(revision, 40), sha(tree, 40), sha(lock, 64)
    expected = wheel_version(revision)
    name, version, build, tags = parse_wheel_filename(wheel.name)
    require(name == "vllm" and version == Version(expected) and not build,
            "unexpected wheel identity")
    platforms = {t.platform for t in tags}
    require(all(re.fullmatch(r"(?:linux|manylinux(?:1|2010|2014|_\d+_\d+))_x86_64", p)
                for p in platforms), "expected Linux x86_64 native wheel")
    supported = set(cpython_tags((3, 12), abis=["cp312"], platforms=sorted(platforms)))
    require(bool(tags & supported), "wheel does not target CPython 3.12")
    require(wheel.is_file() and not wheel.is_symlink(), "expected regular wheel")
    with wheel.open("rb") as stream, zipfile.ZipFile(stream) as z:
        files, directories = member_inventory(z)
        dist = "-".join(wheel.name.split("-")[:2]) + ".dist-info"
        top = {p.split("/", 1)[0] for p in files.keys() | directories}
        require({p for p in top if p.endswith(".dist-info")} == {dist},
                "dist-info identity mismatch")
        meta = message(z, files, f"{dist}/METADATA", 4 * 1024 * 1024)
        require(meta.get_all("Name") == ["vllm"] and meta.get_all("Version") == [expected],
                "METADATA identity mismatch")
        versions = meta.get_all("Metadata-Version", [])
        require(len(versions) == 1 and re.fullmatch(r"2\.\d+", versions[0]),
                "invalid METADATA version")
        require(meta.get_all("License-Expression") == ["Apache-2.0"]
                and set(LICENSES) <= set(meta.get_all("License-File", [])),
                "METADATA license declarations missing or changed")
        wheel_meta = message(z, files, f"{dist}/WHEEL", 64 * 1024)
        require(wheel_meta.get_all("Wheel-Version") == ["1.0"]
                and wheel_meta.get_all("Root-Is-Purelib") == ["false"]
                and wheel_meta.get_all("Build") is None,
                "invalid native WHEEL metadata")
        declared = set()
        for tag in wheel_meta.get_all("Tag", []):
            parsed = parse_tag(tag)
            require(not declared.intersection(parsed), "duplicate WHEEL tag")
            declared.update(parsed)
        require(declared == tags, "WHEEL tags do not match filename")
        native = "vllm/_rocm_C.abi3.so"
        require(native in files and files[native].file_size >= 64,
                "ROCm extension missing from wheel")
        with z.open(native) as item:
            header = item.read(64)
        require(header[:7] == b"\x7fELF\x02\x01\x01"
                and struct.unpack_from("<HHI", header, 16) == (3, 62, 1),
                "ROCm extension is not a Linux x86_64 ELF shared object")
        for relative in LICENSES:
            member = f"{dist}/licenses/{relative}"
            require(member in files and files[member].file_size <= 1024 * 1024
                    and z.read(member) == (source / relative).read_bytes(),
                    f"missing or changed distribution notice: {relative}")
        record = f"{dist}/RECORD"
        require(record in files and files[record].file_size <= 16 * 1024 * 1024,
                "missing or oversized RECORD")
        rows = list(csv.reader(io.StringIO(z.read(record).decode("utf-8"), newline="")))
        require(all(len(row) == 3 for row in rows), "invalid RECORD row")
        entries = {row[0]: row[1:] for row in rows}
        require(len(entries) == len(rows) and set(entries) == set(files), "RECORD inventory mismatch")
        require(entries[record] == ["", ""], "RECORD must not hash itself")
        for path, (digest, size) in entries.items():
            if path == record:
                continue
            require(size == str(files[path].file_size), "RECORD size mismatch: " + path)
            with z.open(path) as item:
                actual = base64.urlsafe_b64encode(stream_hash(item).digest()).rstrip(b"=").decode()
            require(digest == "sha256=" + actual, "RECORD digest mismatch: " + path)
        stream.seek(0)
        wheel_hash = stream_hash(stream).hexdigest()
    return {"schema": 1, "revision": revision, "tree": tree, "lock_sha256": lock,
            "version": expected, "r2o_candidate": R2O_CANDIDATE,
            "wheel": wheel.name, "wheel_sha256": wheel_hash,
            "profile": PROFILE, "tags": sorted(str(t) for t in tags),
            "native_format": "ELF64-x86_64-shared", "status": "WHEEL_AUDIT_PASS"}


def file_sha(path):
    require(path.is_file() and not path.is_symlink(), "expected regular artifact")
    with path.open("rb") as stream:
        return stream_hash(stream).hexdigest()


def loaded_member(wheel, module_path, site, expected):
    """Bind an imported file to the exact wheel member, without trusting its name."""
    require(module_path is not None, "imported module has no file")
    file = Path(module_path)
    require(file.is_file() and not file.is_symlink(), "imported file is not regular")
    relative = file.resolve().relative_to(site.resolve()).as_posix()
    require(re.fullmatch(expected, relative), "unexpected imported module path")
    digest = file_sha(file)
    with zipfile.ZipFile(wheel) as archive:
        with archive.open(relative) as stream:
            require(stream_hash(stream).hexdigest() == digest,
                    "installed module differs from audited wheel")
    return {"member": relative, "sha256": digest}


def native_contract(operators, alu=None):
    """Validate exported interfaces only; this does not execute GPU kernels."""
    graph = operators.rdna2_graph_output_abi()
    require(type(graph) is int and graph == 2, "RDNA2 graph-output ABI mismatch")
    names = ("wvSplitK", "gptq_gemm_rdna2", "gptq_gemm_rdna2_prefill",
             "gemma_rms_norm", "fused_add_gemma_rms_norm")
    for name in names:
        require(callable(getattr(operators, name, None)), "missing operator: " + name)
    result = {"graph_output_abi": graph, "operators": list(names)}
    if alu is not None:
        decode = getattr(alu, "DECODE_ABI_VERSION", None)
        integration = getattr(alu, "ATTENTION_INTEGRATION_ABI", None)
        require(type(decode) is int and decode == 3
                and type(integration) is int and integration == 1,
                "ALU decode/integration ABI mismatch")
        for name in ("fwd_varlen", "dec"):
            require(callable(getattr(alu, name, None)), "missing ALU operator: " + name)
        result["alu"] = {"decode_abi": decode, "attention_integration_abi": integration}
    return result


def runtime_audit(wheel, audit_file, lock_file, alu_wheel=None, alu_sha=None):
    """Run in the newly installed target venv, using previously approved artifacts."""
    from importlib.metadata import version as installed_version
    import torch
    import triton
    import vllm
    import vllm._rocm_C as native
    from vllm.triton_utils.force_first_config import _supported_triton

    audit_info = json.loads(audit_file.read_text())
    require(audit_info["status"] == "WHEEL_AUDIT_PASS"
            and audit_info["wheel"] == wheel.name
            and audit_info["wheel_sha256"] == file_sha(wheel), "candidate audit identity mismatch")
    require(audit_info["version"] == wheel_version(audit_info["revision"]),
            "candidate version identity mismatch")
    sha(audit_info["tree"], 40)
    require(file_sha(lock_file) == audit_info["lock_sha256"], "runtime lock digest mismatch")
    policy = json.loads(lock_file.read_text())
    locked = {row["name"]: row["version"] for row in policy["wheels"]}
    require(vllm.__version__ == installed_version("vllm") == audit_info["version"],
            "installed vLLM version mismatch")
    require(torch.version.hip and _supported_triton(), "ROCm/Triton runtime unavailable")
    for package in ("torch", "triton"):
        require(installed_version(package) == locked[package], "runtime package version mismatch")
    site = Path(sysconfig.get_paths()["platlib"])
    for module in (torch, triton):
        require(Path(module.__file__).resolve().is_relative_to(site.resolve()),
                "runtime imported outside selected venv")
    modules = {
        "vllm": loaded_member(wheel, vllm.__file__, site, r"vllm/__init__\.py"),
        "rocm_extension": loaded_member(wheel, native.__file__, site, r"vllm/_rocm_C\.abi3\.so"),
    }
    companion = None
    alu = None
    require(bool(alu_wheel) == bool(alu_sha), "ALU requires an approved wheel and digest")
    if alu_wheel:
        require(file_sha(alu_wheel) == sha(alu_sha, 64), "ALU wheel digest mismatch")
        name, version, _, _ = parse_wheel_filename(alu_wheel.name)
        require(name == "alu-attn" and Version(installed_version("alu-attn")) == version,
                "ALU installed distribution identity mismatch")
        import alu_attn
        from vllm.v1.attention.backends.alu_policy import load_native
        alu, reason = load_native()
        require(alu is not None, f"ALU native admission failed: {reason}")
        require(Version(alu_attn.__version__) == version, "ALU imported version mismatch")
        companion = {
            "wheel": alu_wheel.name, "sha256": alu_sha, "version": str(version),
            "package": loaded_member(alu_wheel, alu_attn.__file__, site, r"alu_attn/__init__\.py"),
            "extension": loaded_member(alu_wheel, alu.__file__, site,
                                       r"alu_attn/_C(?:\.[^/]+)?\.so"),
        }
    return {"schema": 1, "revision": audit_info["revision"], "tree": audit_info["tree"],
            "lock_sha256": audit_info["lock_sha256"], "wheel_sha256": audit_info["wheel_sha256"],
            "version": audit_info["version"], "torch": installed_version("torch"),
            "torch_reported": torch.__version__, "hip": torch.version.hip,
            "triton": installed_version("triton"), "triton_reported": triton.__version__,
            "torch_cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
            "python_soabi": sysconfig.get_config_var("SOABI"), "modules": modules,
            "abi": native_contract(torch.ops._rocm_C, alu), "companion": companion,
            "quickreduce": "NOT_RUN", "scope": "import_and_interface_only",
            "status": "NATIVE_ABI_PASS"}


def qr_interface(module, required):
    """Inspect only interface queries, not peer access or collectives."""
    for name in required:
        require(callable(getattr(module, name, None)), "missing QuickReduce API: " + name)
    abi, profile, capacity = module.qr_abi_version(), module.qr_profile(), module.qr_max_size()
    require(type(abi) is int and abi == 1 and profile == "gfx1030-fp16-fp-v1",
            "QuickReduce ABI/profile mismatch")
    require(type(capacity) is int and capacity == 327680, "QuickReduce capacity mismatch")
    return {"abi": abi, "profile": profile, "max_bytes": capacity}


def qr_audit(binary, expected_sha, runtime_report):
    """Import only a separately approved QR binary in the candidate runtime."""
    require(binary.name == "qr_gfx1030_vllm031.so", "unexpected QuickReduce module basename")
    require(file_sha(binary) == sha(expected_sha, 64), "QuickReduce binary digest mismatch")
    info = read_json(runtime_report)
    require(info["status"] == "NATIVE_ABI_PASS" and info["scope"] == "import_and_interface_only"
            and info["version"] == wheel_version(info["revision"]),
            "candidate runtime report identity mismatch")
    sha(info["tree"], 40)
    sha(info["lock_sha256"], 64)
    sha(info["wheel_sha256"], 64)
    with binary.open("rb") as stream:
        header = stream.read(64)
    require(len(header) == 64 and header[:7] == b"\x7fELF\x02\x01\x01"
            and struct.unpack_from("<HHI", header, 16) == (3, 62, 1),
            "QuickReduce extension is not a Linux x86_64 ELF shared object")
    os.environ["VLLM_ROCM_GFX1030_QUICK_REDUCE_SO"] = str(binary.resolve())
    from importlib.metadata import version
    import torch
    import vllm
    from vllm.distributed.device_communicators.quick_all_reduce import _load_gfx1030_external_qr
    from vllm.distributed.device_communicators.quick_reduce_policy import QR_REQUIRED_APIS

    require(torch.version.hip and version("vllm") == vllm.__version__ == info["version"]
            and version("torch") == info["torch"], "QuickReduce installed runtime mismatch")
    native = _load_gfx1030_external_qr()
    require(Path(native.__file__).resolve() == binary.resolve()
            and file_sha(binary) == expected_sha, "QuickReduce imported binary mismatch")
    return {"schema": 1, "revision": info["revision"], "tree": info["tree"],
            "lock_sha256": info["lock_sha256"], "wheel_sha256": info["wheel_sha256"],
            "binary": binary.name, "binary_sha256": expected_sha,
            **qr_interface(native, QR_REQUIRED_APIS),
            "scope": "import_and_interface_only", "status": "QR_ABI_PASS"}


def unique_json(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON field: " + key)
        result[key] = value
    return result


def read_json(path):
    require(path.is_file() and not path.is_symlink()
            and path.stat().st_size <= 16 * 1024 * 1024, "invalid JSON evidence file")
    return json.loads(path.read_text(), object_pairs_hook=unique_json)


def asset_name(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+!-]{0,254}", value),
            "invalid release asset basename")
    return value


def bundle_manifest(directory, revision, tree, lock, approved_names):
    """Build a deterministic inventory of explicitly reviewed release assets.

    This checks identity and byte consistency, not authorization, signatures,
    performance, source licenses or the truth of the qualification reports.
    """
    revision, tree, lock = sha(revision, 40), sha(tree, 40), sha(lock, 64)
    expected = wheel_version(revision)
    require(directory.is_dir() and not directory.is_symlink(), "expected regular asset directory")
    names = [asset_name(name) for name in approved_names]
    require(len(names) == len(set(names)) and bool(names), "duplicate or empty approved asset list")
    require(set(names) == {p.name for p in directory.iterdir()},
            "asset directory differs from approved inventory")
    files = {}
    for name in sorted(names):
        path = directory / name
        files[name] = {"name": name, "sha256": file_sha(path), "size": path.stat().st_size}
    required = {"r2o-install-lock.json", "wheel-audit.json", "native-abi.json"}
    require(required <= set(files), "missing required release evidence")
    require(files["r2o-install-lock.json"]["sha256"] == lock, "bundle lock digest mismatch")
    audit_info = read_json(directory / "wheel-audit.json")
    abi_info = read_json(directory / "native-abi.json")
    for info, status in ((audit_info, "WHEEL_AUDIT_PASS"), (abi_info, "NATIVE_ABI_PASS")):
        require(info["schema"] == 1 and info["status"] == status
                and info["revision"] == revision and info["tree"] == tree
                and info["lock_sha256"] == lock and info["version"] == expected,
                "bundle evidence identity mismatch")
    require(abi_info["scope"] == "import_and_interface_only"
            and type(abi_info["abi"]["graph_output_abi"]) is int
            and abi_info["abi"]["graph_output_abi"] == 2, "bundle native ABI evidence mismatch")
    wheel = asset_name(audit_info["wheel"])
    require(wheel in files and files[wheel]["sha256"] == audit_info["wheel_sha256"]
            == abi_info["wheel_sha256"], "bundle wheel digest mismatch")
    name, version, build, _ = parse_wheel_filename(wheel)
    require(name == "vllm" and version == Version(expected) and not build,
            "bundle candidate wheel identity mismatch")
    shared_objects = {name for name in files if name.endswith(".so")}
    if shared_objects:
        require(shared_objects == {"qr_gfx1030_vllm031.so"} and "quickreduce-abi.json" in files,
                "unqualified standalone native artifact")
        qr = read_json(directory / "quickreduce-abi.json")
        require(qr["schema"] == 1 and qr["status"] == "QR_ABI_PASS"
                and qr["scope"] == "import_and_interface_only"
                and qr["revision"] == revision and qr["tree"] == tree
                and qr["lock_sha256"] == lock and qr["wheel_sha256"] == audit_info["wheel_sha256"]
                and qr["binary"] == "qr_gfx1030_vllm031.so"
                and qr["binary_sha256"] == files[qr["binary"]]["sha256"]
                and type(qr["abi"]) is int and qr["abi"] == 1
                and qr["profile"] == "gfx1030-fp16-fp-v1"
                and type(qr["max_bytes"]) is int and qr["max_bytes"] == 327680,
                "QuickReduce evidence identity mismatch")
    # If other wheels are distributed, their bytes must be in the approved
    # dependency lock or the separately qualified companion record.
    spec = importlib.util.spec_from_file_location(
        "r2o_manifest_lock", Path(__file__).with_name("r2o_install_lock.py"))
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    lock_info = validator.read_lock(directory / "r2o-install-lock.json", lock)
    dependencies = {row["file"]: row["sha256"] for row in lock_info["wheels"]}
    require(len(dependencies) == len(lock_info["wheels"]), "duplicate lock wheel filename")
    companion = abi_info.get("companion")
    for filename in files:
        if not filename.endswith(".whl") or filename == wheel:
            continue
        package, version, _, _ = parse_wheel_filename(filename)
        require(package != "vllm", "additional vLLM wheel is not the reviewed candidate")
        if package == "alu-attn":
            require(isinstance(companion, dict)
                    and companion["wheel"] == filename
                    and companion["sha256"] == files[filename]["sha256"]
                    and Version(companion["version"]) == version
                    and abi_info["abi"].get("alu") == {
                        "decode_abi": 3, "attention_integration_abi": 1},
                    "unqualified companion wheel in release assets")
        else:
            require(dependencies.get(filename) == files[filename]["sha256"],
                    "additional wheel absent from approved dependency lock")
    return {"schema": 1, "revision": revision, "tree": tree,
            "lock_sha256": lock, "version": expected, "r2o_candidate": R2O_CANDIDATE,
            "profile": PROFILE, "assets": list(files.values())}


def verify_bundle(directory, manifest, manifest_sha, revision, tree, lock):
    require(file_sha(manifest) == sha(manifest_sha, 64), "release manifest digest mismatch")
    data = read_json(manifest)
    actual = bundle_manifest(directory, revision, tree, lock,
                             [row["name"] for row in data["assets"]])
    require(data == actual, "release asset manifest mismatch")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    version = sub.add_parser("version")
    version.add_argument("revision")
    check = sub.add_parser("audit")
    check.add_argument("--wheel", type=Path, required=True)
    check.add_argument("--source", type=Path, required=True)
    check.add_argument("--revision", required=True)
    check.add_argument("--tree", required=True)
    check.add_argument("--lock", type=Path, required=True)
    check.add_argument("--lock-sha256", required=True)
    check.add_argument("--output", type=Path, required=True)
    runtime = sub.add_parser("runtime")
    runtime.add_argument("--wheel", type=Path, required=True)
    runtime.add_argument("--audit", type=Path, required=True)
    runtime.add_argument("--lock", type=Path, required=True)
    runtime.add_argument("--alu-wheel", type=Path)
    runtime.add_argument("--alu-sha256")
    runtime.add_argument("--output", type=Path, required=True)
    qr = sub.add_parser("qr-audit")
    qr.add_argument("--binary", type=Path, required=True)
    qr.add_argument("--sha256", required=True)
    qr.add_argument("--runtime-report", type=Path, required=True)
    qr.add_argument("--output", type=Path, required=True)
    create = sub.add_parser("manifest-create")
    verify = sub.add_parser("manifest-verify")
    for command in (create, verify):
        command.add_argument("--assets", type=Path, required=True)
        command.add_argument("--revision", required=True)
        command.add_argument("--tree", required=True)
        command.add_argument("--lock-sha256", required=True)
    create.add_argument("--asset", action="append", required=True)
    create.add_argument("--output", type=Path, required=True)
    verify.add_argument("--manifest", type=Path, required=True)
    verify.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    try:
        if args.command == "version":
            print(wheel_version(args.revision))
        elif args.command == "manifest-verify":
            verify_bundle(args.assets, args.manifest, args.manifest_sha256,
                          args.revision, args.tree, args.lock_sha256)
            print("RELEASE_MANIFEST_PASS (identity and bytes only)")
        elif args.command == "manifest-create":
            require(not args.output.resolve().is_relative_to(args.assets.resolve()),
                    "manifest must be outside the asset directory")
            result = bundle_manifest(args.assets, args.revision, args.tree,
                                     args.lock_sha256, args.asset)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2, sort_keys=True)
                stream.write("\n")
            print(file_sha(args.output))
        else:
            if args.command == "audit":
                verify_inputs(args.source, args.revision, args.tree, args.lock, args.lock_sha256)
                result = audit(args.wheel, args.source, args.revision, args.tree, args.lock_sha256)
            elif args.command == "qr-audit":
                result = qr_audit(args.binary, args.sha256, args.runtime_report)
            else:
                result = runtime_audit(args.wheel, args.audit, args.lock,
                                       args.alu_wheel, args.alu_sha256)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2)
                stream.write("\n")
            print(result["status"])
    except (ValueError, OSError, zipfile.BadZipFile, KeyError, TypeError,
            ImportError, RuntimeError, AttributeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"R2O candidate wheel rejected: {exc}\n")


if __name__ == "__main__":
    main()
