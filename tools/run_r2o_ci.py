# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run a named R2O qualification profile without installing dependencies."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2o_ci_policy import (  # noqa: E402
    ARCHES, MODEL_PROFILES, PEER_PROFILES, PROFILES,
    inventory, require, validate_junit, validate_subtest_audit, validate_workflows,
)

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clean_env():
    env = dict(os.environ)
    for key in tuple(env):
        if (key.startswith(("VLLM_", "ALU_", "R2O_TEST_", "PYTEST_", "AWS_", "S3_",
                            "NCCL_", "RCCL_"))
                or key in ("PYTHONPATH", "PYTHONHOME", "LD_PRELOAD", "HF_TOKEN",
                           "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")):
            env.pop(key)
    env.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
               VLLM_SERVER_DEV_MODE="0", VLLM_SKIP_P2P_CHECK="0",
               VLLM_HOST_IP="127.0.0.1", VLLM_DP_MASTER_IP="127.0.0.1",
               VLLM_NIXL_SIDE_CHANNEL_HOST="127.0.0.1",
               RAY_ADDRESS="local", RAY_USAGE_STATS_ENABLED="0")
    return env


def run_python(code, cwd, env, *args):
    result = subprocess.run([sys.executable, "-I", "-B", "-c", code, *args],
                            cwd=cwd, env=env, capture_output=True, text=True, timeout=120)
    require(result.returncode == 0, "runtime preflight failed: " + result.stderr[-4000:])
    return json.loads(result.stdout.splitlines()[-1])


def architecture_model_tp(tp, devices):
    # The reviewed 0.5B fixture has 14 attention heads and two KV heads.
    # Larger TP groups need a separately reviewed model and serving test.
    tp = 1 if tp is None else tp
    require(tp in (1, 2) and devices == tp,
            "architecture-model requires exactly TP1 or TP2 visible devices")
    return tp


def runtime_preflight(args, stage, env, revision):
    require(sys.prefix != sys.base_prefix, "runtime profile requires a qualified venv")
    record = Path(args.runtime_record or Path(sys.prefix) / "r2o-install").resolve()
    require((record / "INSTALL_COMPLETE").is_file()
            and (record / "source-commit.txt").read_text().strip() == revision,
            "runtime install/build record must match this exact source revision")
    if args.profile in ARCHES:
        require(args.arch in ARCHES[args.profile], "unsupported expected architecture")
        require(not any(key.startswith("HSA_OVERRIDE_GFX_VERSION") for key in env),
                "baseline hardware qualification must not spoof architecture")
    paths = ["vllm/r2o_env.py", "vllm/envs.py", "vllm/platforms/rocm_arch.py",
             "vllm/triton_utils/force_first_config.py",
             "vllm/distributed/device_communicators/quick_reduce_policy.py",
             "vllm/entrypoints/serve/middleware/r2o_auth.py"]
    code = """
import importlib.util, json, pathlib, sys, torch
package = pathlib.Path(importlib.util.find_spec("vllm").origin).parent
assert package.is_relative_to(pathlib.Path(sys.prefix).resolve()), package
assert torch.version.hip, "requires a ROCm runtime"
print(json.dumps({"package": str(package), "torch": torch.__version__,
                  "hip": torch.version.hip,
                  "devices": [torch.cuda.get_device_properties(i).gcnArchName.split(":")[0]
                              for i in range(torch.cuda.device_count())]}))
"""
    info = run_python(code, stage, env)
    for name in paths:
        installed = Path(info["package"]) / name.removeprefix("vllm/")
        require(installed.is_file() and digest(installed) == digest(ROOT / name),
                f"installed Python source differs from reviewed revision: {name}")
    info["record"] = str(record)
    info["source_commit"] = revision
    info["runtime_record_sha256"] = digest(record / "source-commit.txt")
    if args.profile in ARCHES:
        devices = info["devices"]
        require(args.devices is not None and len(devices) == args.devices
                and bool(devices) and all(d == args.arch for d in devices),
                f"visible GPU architecture/count mismatch: {devices}")
        if args.profile in {"gfx1030-core", *PEER_PROFILES}:
            require(len(devices) >= 2, "profile requires at least two visible devices")
        if args.profile in PEER_PROFILES:
            require(args.peer_qualified, "physical peer/atomic qualification must be acknowledged")
            require(args.tp in (2, 4) and len(devices) == args.tp,
                    "peer profile requires exactly the requested TP2/TP4 group")
        if args.profile in PEER_PROFILES:
            info["tp"] = args.tp
        if args.profile == "cdna-qr":
            require(args.tp == 2, "built-in QR test matrix currently targets TP2")
        if args.profile == "architecture-model":
            tp = architecture_model_tp(args.tp, len(devices))
            env["R2O_TEST_MODEL_TP"] = str(tp)
            info["tp"] = tp
        if args.profile == "gfx1030-alu":
            env["R2O_TEST_ALU"] = "1"
        if args.profile == "gfx1030-triton":
            env.update(R2O_TEST_TRITON_SELECTION="1", VLLM_TRITON_FORCE_FIRST_CONFIG="1",
                       VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS="1")
        if args.profile in {"gfx1030-qr", "experimental-legacy-ar"}:
            env.update(R2O_TEST_COLLECTIVES="1", R2O_TEST_TP=str(args.tp))
        if args.profile == "gfx1030-qr":
            require(args.qr_module and args.qr_sha256, "approved QR module and SHA-256 required")
            module = Path(args.qr_module).resolve(strict=True)
            require(module.is_file() and digest(module) == args.qr_sha256.lower(),
                    "QR module hash mismatch")
            env["VLLM_ROCM_GFX1030_QUICK_REDUCE_SO"] = str(module)
            info["qr_sha256"] = digest(module)
        if args.profile in MODEL_PROFILES:
            require(args.model_dir, "reviewed local model snapshot required")
            model = Path(args.model_dir).resolve(strict=True)
            require((model / "config.json").is_file() and any(model.glob("*.safetensors")),
                    "local model config/weights missing")
            env["R2O_TEST_MODEL_DIR"] = str(model)
            info["model_dir"] = str(model)
            info["model_config_sha256"] = digest(model / "config.json")
    return info


def stage_tests(stage, revision):
    # Archive committed test sources only, not the vllm package. Python's
    # module search path and spawned workers cannot shadow the installed wheel.
    with subprocess.Popen(["git", "-C", str(ROOT), "archive", revision,
                           "tests", "pyproject.toml"], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
            archive.extractall(stage, filter="data")
        require(proc.wait() == 0, "test archive failed")


def run_suite(profile, suite, cwd, report, env):
    name, files, expression = suite
    xml = report / (name + ".xml")
    audit_path = report / (name + ".subtests.json")
    require(not xml.exists() and not xml.is_symlink()
            and not audit_path.exists() and not audit_path.is_symlink(),
            "suite report paths must be new")
    driver = Path(__file__).resolve().with_name("r2o_ci_pytest_driver.py")
    cmd = [sys.executable, "-I", "-B", str(driver),
           str(cwd), str(audit_path), "-c", str(cwd / "pyproject.toml"), "-q", "-ra",
           "-o", "addopts=", "-o", "junit_family=xunit2", "-o", "xfail_strict=true",
           "-p", "no:cacheprovider",
           "--junitxml", str(xml)]
    # Only the real model fixture and upstream CDNA suite use root conftest.
    if profile not in ("architecture-model", "cdna-qr"):
        cmd.append("--noconftest")
    if expression:
        cmd.extend(["-k", expression])
    cmd.extend(files)
    print(f"=== {profile}/{name} ===", flush=True)
    started = time.monotonic()
    rc = subprocess.run(cmd, cwd=cwd, env=env, timeout=1800).returncode
    require(rc == 0, f"{profile}/{name}: pytest exit status {rc}")
    audit = validate_subtest_audit(audit_path)
    return {"suite": name, "files": files, "selection": expression,
            "seconds": round(time.monotonic() - started, 2),
            "passed_subtests": audit["passed_subtests"],
            **validate_junit(xml, profile, name, audit)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="offline")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--revision")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--runtime-record")
    parser.add_argument("--arch")
    parser.add_argument("--devices", type=int)
    parser.add_argument("--tp", type=int)
    parser.add_argument("--peer-qualified", action="store_true")
    parser.add_argument("--model-dir")
    parser.add_argument("--qr-module")
    parser.add_argument("--qr-sha256")
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(PROFILES, indent=2))
        return 0
    declared = inventory(ROOT)
    workflows = validate_workflows(ROOT)
    if args.check:
        print(json.dumps({"regression_files": declared, "active_workflows": workflows}, indent=2))
        return 0
    require(sys.platform.startswith("linux") and os.geteuid() != 0,
            "run qualification as an ordinary Linux user")
    require(sys.version_info >= (3, 12), "Python 3.12 or newer required")
    require(args.revision and re.fullmatch("[0-9a-f]{40}", args.revision)
            and git("rev-parse", "HEAD") == args.revision,
            "explicit full reviewed commit SHA must match HEAD")
    require(not git("status", "--porcelain", "--untracked-files=normal"), "checkout is dirty")
    require(args.report is not None, "new report directory required")
    report = args.report.resolve()
    require(not report.is_relative_to(ROOT), "report must be outside source checkout")
    os.umask(0o077)
    report.mkdir(mode=0o700, parents=False, exist_ok=False)
    summary = {"profile": args.profile, "revision": args.revision,
               "tree": git("rev-parse", "HEAD^{tree}"), "python": sys.version,
               "status": "FAIL", "suites": []}
    env = clean_env()
    try:
        with tempfile.TemporaryDirectory(prefix="r2o-ci-") as temporary:
            stage = Path(temporary)
            cwd = ROOT
            if args.profile != "offline":
                stage_tests(stage, args.revision)
                cwd = stage
                rpc = stage / "rpc"
                rpc.mkdir(mode=0o700)
                env["VLLM_RPC_BASE_PATH"] = str(rpc)
                env["RAY_TMPDIR"] = str(stage / "ray")
                summary["runtime"] = runtime_preflight(args, stage, env, args.revision)
            else:
                for executable in ("git", "bash", "c++", "cmake", "openssl"):
                    require(shutil.which(executable), f"required CPU tool absent: {executable}")
            for suite in PROFILES[args.profile]:
                summary["suites"].append(run_suite(args.profile, suite, cwd, report, env))
            require(git("rev-parse", "HEAD") == args.revision
                    and not git("status", "--porcelain", "--untracked-files=normal"),
                    "source changed during tests")
            summary["status"] = "PASS"
        return 0
    except Exception as exc:
        summary["error"] = str(exc)
        print(f"R2O CI: {exc}", file=sys.stderr)
        return 1
    finally:
        (report / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"R2O CI: {exc}", file=sys.stderr)
        sys.exit(1)
