# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the actual managed launcher against a GPU-free vLLM executable probe."""

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ARCH_ENV = ("HSA_OVERRIDE_GFX_VERSION", "PYTORCH_ROCM_ARCH")
TUNING_ENV = (
    "VLLM_ROCM_GFX1030_CUSTOM_AR",
    "VLLM_ROCM_GFX1030_QUICK_REDUCE",
    "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION",
    "VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16",
    "VLLM_ROCM_GFX1030_QUICK_REDUCE_SO",
    "VLLM_ROCM_GFX1030_WVSPLITK",
    "VLLM_ROCM_GFX1030_WIDE_UA",
    "VLLM_ROCM_GFX1030_SPLITKV",
    "VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS",
    "VLLM_ROCM_USE_SKINNY_GEMM",
    "VLLM_TRITON_FORCE_FIRST_CONFIG",
    "VLLM_ROCM_GFX1030_GPTQ_GRAPH",
    "VLLM_CACHE_ROOT",
    "TORCHINDUCTOR_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "PYTORCH_TUNABLEOP_ENABLED",
    "PYTORCH_TUNABLEOP_EXPLICIT_LOAD",
    "PYTORCH_TUNABLEOP_FILENAME",
    "PYTORCH_ALLOC_CONF",
    "HSA_DISABLE_CACHE",
    "NCCL_P2P_DISABLE",
)


@pytest.fixture
def launch_probe(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture = tmp_path / "launch.json"

    def executable(name, source, interpreter="/bin/bash"):
        path = bin_dir / name
        path.write_text(f"#!{interpreter}\n{source}\n")
        path.chmod(0o755)
        return path

    # The supervisor and Python sysconfig run for real, only vLLM is mocked.
    (bin_dir / "python").symlink_to(sys.executable)
    vllm = executable(
        "vllm",
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "capture = Path(os.environ['R2O_LAUNCH_CAPTURE'])\n"
        f"keys = {(*ARCH_ENV, *TUNING_ENV, 'ALU_DISABLE', 'ALU_FORCE')!r}\n"
        "payload = {'argv': sys.argv[1:], 'env': {k: os.environ.get(k) "
        "for k in keys}}\n"
        "pending = capture.with_suffix('.tmp')\n"
        "pending.write_text(json.dumps(payload))\n"
        "pending.replace(capture)",
        sys.executable,
    )
    if os.getuid() == 0:
        pytest.skip("R2O launch regression must run as an unprivileged user")
    for key in (*ARCH_ENV, *TUNING_ENV, "NOYARN", "MTP", "R2O_MAMBA",
                "R2O_LM_ONLY", "R2O_COMPILE_CONFIG", "R2O_CACHE_ROOT",
                "R2O_HOST", "R2O_ALLOW_REMOTE", "R2O_TRUST_REMOTE_CODE",
                "VLLM_API_KEY", "R2O_API_KEY_FILE", "R2O_TLS_CERT", "R2O_TLS_KEY",
                "R2O_STOP_GRACE", "R2O_STOP_WAIT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("VENV", str(tmp_path))
    monkeypatch.setenv("R2O_LAUNCH_CAPTURE", str(capture))
    monkeypatch.setenv("MODEL", "/model")
    monkeypatch.setenv("LOG", str(tmp_path / "serve.log"))
    monkeypatch.setenv("ALU_DISABLE", "1")
    monkeypatch.setenv("ALU_FORCE", "1")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        monkeypatch.setenv("PORT", str(probe.getsockname()[1]))

    def launch(script, *args):
        subprocess.run(
            ["bash", str(script), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        return json.loads(capture.read_text())

    # AF_UNIX paths are limited to 107 bytes; pytest paths may be long.
    with tempfile.TemporaryDirectory(prefix="r2o-probe-") as state:
        monkeypatch.setenv("R2O_STATE_DIR", state)
        yield launch, vllm


@pytest.mark.parametrize(
    ("hsa_override", "build_arch"),
    [(None, None), ("", ""), ("9.0.6", "gfx90a"), ("10.3.0", "gfx1030")],
)
def test_serve_preserves_operator_architecture_environment(
    launch_probe, monkeypatch, hsa_override, build_arch
):
    """Unrelated GPUs must not inherit a launcher-created gfx1030 identity."""
    launch, _ = launch_probe
    for key, value in zip(ARCH_ENV, (hsa_override, build_arch)):
        if value is not None:
            monkeypatch.setenv(key, value)
    result = launch(ROOT / "serve.sh")
    expected = dict(zip(ARCH_ENV, (hsa_override, build_arch)), ALU_DISABLE="1", ALU_FORCE="1")
    assert {key: result["env"][key] for key in expected} == expected
    assert result["argv"][:2] == ["serve", "/model"]


def test_retired_container_cannot_build_an_unqualified_image():
    """The historical recipe must not download or build a stale image."""
    source = (ROOT / "docker-r2o/Dockerfile").read_text()
    assert re.findall(r"(?m)^FROM\s+(.+)$", source) == ["scratch"]
    assert 'RUN ["/R2O_DOCKER_RETIRED_SEE_README"]' in source
    for script in ("build.sh", "quickreduce_build.sh"):
        result = subprocess.run(
            ["bash", str(ROOT / "docker-r2o" / script)],
            capture_output=True, text=True, timeout=5,
        )
        assert result.returncode != 0
        assert "retired" in result.stderr.lower()
    entrypoint = ROOT / "docker-r2o/entrypoint.sh"
    for args in ([], ["/model"], ["/model", "--host", "0.0.0.0"]):
        result = subprocess.run(
            ["bash", str(entrypoint), *args],
            capture_output=True, text=True, timeout=5,
        )
        assert result.returncode == 2
        assert "retired" in result.stderr.lower()
    assert not re.search(r"\b(?:HSA_OVERRIDE_GFX_VERSION|PYTORCH_ROCM_ARCH)\s*=", entrypoint.read_text())

def test_serve_keeps_tuned_compute_defaults_and_safe_collective_defaults(launch_probe):
    launch, _ = launch_probe
    result = launch(ROOT / "serve.sh")
    env = result["env"]
    for key in (
        "VLLM_ROCM_GFX1030_WVSPLITK", "VLLM_ROCM_GFX1030_WIDE_UA",
        "VLLM_ROCM_GFX1030_SPLITKV", "VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS",
        "VLLM_ROCM_USE_SKINNY_GEMM", "VLLM_TRITON_FORCE_FIRST_CONFIG",
    ):
        assert env[key] == "1"
    assert env["VLLM_ROCM_GFX1030_CUSTOM_AR"] == "0"
    assert env["VLLM_ROCM_GFX1030_QUICK_REDUCE"] == "0"
    assert env["VLLM_ROCM_QUICK_REDUCE_QUANTIZATION"] == "NONE"
    assert env["VLLM_ROCM_GFX1030_QUICK_REDUCE_SO"] is None
    assert env["VLLM_ROCM_GFX1030_GPTQ_GRAPH"] is None


@pytest.mark.parametrize("value", ["0", "false", "OFF", "", "yes"])
def test_serve_does_not_overwrite_explicit_optimization_values(launch_probe, monkeypatch, value):
    launch, _ = launch_probe
    settings = dict.fromkeys(TUNING_ENV[:2], value)
    settings.update({
        "VLLM_ROCM_GFX1030_WVSPLITK": value,
        "VLLM_ROCM_GFX1030_WIDE_UA": value,
        "VLLM_ROCM_GFX1030_SPLITKV": value,
        "VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS": value,
        "VLLM_ROCM_USE_SKINNY_GEMM": value,
        "VLLM_TRITON_FORCE_FIRST_CONFIG": value,
        "VLLM_ROCM_GFX1030_GPTQ_GRAPH": value,
        "VLLM_ROCM_GFX1030_QUICK_REDUCE_SO": "/trusted/custom/qr.so",
        "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": "FP",
        "VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16": value,
        "VLLM_CACHE_ROOT": "/cache/a space",
        "TORCHINDUCTOR_CACHE_DIR": "/cache/inductor",
        "TRITON_CACHE_DIR": "/cache/triton",
        "PYTORCH_TUNABLEOP_ENABLED": "1",
        "PYTORCH_TUNABLEOP_EXPLICIT_LOAD": "1",
        "PYTORCH_TUNABLEOP_FILENAME": "/tuning/explicit.csv",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "HSA_DISABLE_CACHE": "1",
        "NCCL_P2P_DISABLE": "1",
    })
    for key, val in settings.items():
        monkeypatch.setenv(key, val)
    result = launch(ROOT / "serve.sh")
    assert {key: result["env"][key] for key in settings} == settings


@pytest.mark.parametrize("raw,plain", [("True", True), (" YES ", True), ("false", False), ("", False)])
def test_noyarn_boolean_controls_argument(launch_probe, monkeypatch, raw, plain):
    launch, _ = launch_probe
    monkeypatch.setenv("NOYARN", raw)
    argv = launch(ROOT / "serve.sh")["argv"]
    assert ("--hf-overrides" not in argv) is plain
    assert argv[argv.index("--max-model-len") + 1] == ("262144" if plain else "524288")


def test_invalid_noyarn_is_rejected_before_launch(launch_probe, monkeypatch):
    launch, _ = launch_probe
    monkeypatch.setenv("NOYARN", "2")
    with pytest.raises(subprocess.CalledProcessError, match="returned non-zero") as exc:
        launch(ROOT / "serve.sh")
    assert "NOYARN" in exc.value.stderr


def test_serve_security_defaults_and_reference_arguments(launch_probe):
    launch, _ = launch_probe
    argv = launch(ROOT / "serve.sh")["argv"]
    expected = {
        "--host": "127.0.0.1", "--dtype": "float16",
        "--kv-cache-dtype": "float16", "--tensor-parallel-size": "4",
        "--block-size": "1024", "--gpu-memory-utilization": "0.92",
        "--max-num-seqs": "2", "--max-num-batched-tokens": "8192",
        "--mamba-cache-mode": "align", "--prefix-match-unit": "64",
        "--prefix-cache-retention-interval": "1024", "--api-server-count": "1",
    }
    for flag, value in expected.items():
        assert argv[argv.index(flag) + 1] == value
    for flag in ("--enable-prefix-caching", "--enable-chunked-prefill",
                 "--enable-mamba-shared-prefix-checkpoint", "--disable-fastapi-docs"):
        assert flag in argv
    assert "--trust-remote-code" not in argv
    assert "--r2o-strict-auth" not in argv
    config = json.loads(argv[argv.index("--compilation-config") + 1])
    assert config == {"mode": 3, "cudagraph_mode": "FULL_DECODE_ONLY",
                      "cudagraph_capture_sizes": list(range(1, 10))}


def test_serve_explicit_model_code_trust_and_mtp(launch_probe, monkeypatch):
    launch, _ = launch_probe
    monkeypatch.setenv("R2O_TRUST_REMOTE_CODE", " yes ")
    monkeypatch.setenv("MTP", "2")
    argv = launch(ROOT / "serve.sh")["argv"]
    assert "--trust-remote-code" in argv
    assert json.loads(argv[argv.index("--speculative-config") + 1]) == {
        "method": "mtp", "disable_eagle_block_drop": True, "num_speculative_tokens": 2,
    }
