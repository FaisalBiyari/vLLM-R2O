# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the launch scripts with external Python/vLLM services replaced by probes."""

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ARCH_ENV = ("HSA_OVERRIDE_GFX_VERSION", "PYTORCH_ROCM_ARCH")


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

    executable("python", 'if [ "$1" = -c ]; then echo "$R2O_TEST_SITE"; fi')
    executable("sleep", "exit 0")
    executable("pgrep", "exit 1")
    executable(
        "tail",
        "import os, time\n"
        "from pathlib import Path\n"
        "capture = Path(os.environ['R2O_LAUNCH_CAPTURE'])\n"
        "deadline = time.monotonic() + 10\n"
        "while not capture.exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.01)\n"
        "raise SystemExit(0 if capture.exists() else 1)",
        sys.executable,
    )
    vllm = executable(
        "vllm",
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "capture = Path(os.environ['R2O_LAUNCH_CAPTURE'])\n"
        f"keys = {(*ARCH_ENV, 'ALU_DISABLE', 'ALU_FORCE')!r}\n"
        "payload = {'argv': sys.argv[1:], 'env': {k: os.environ.get(k) "
        "for k in keys}}\n"
        "pending = capture.with_suffix('.tmp')\n"
        "pending.write_text(json.dumps(payload))\n"
        "pending.replace(capture)",
        sys.executable,
    )
    for key in ARCH_ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("VENV", str(tmp_path))
    monkeypatch.setenv("R2O_TEST_SITE", str(tmp_path / "site"))
    monkeypatch.setenv("R2O_LAUNCH_CAPTURE", str(capture))
    monkeypatch.setenv("MODEL", "/model")
    monkeypatch.setenv("LOG", str(tmp_path / "serve.log"))
    monkeypatch.setenv("ALU_DISABLE", "1")
    monkeypatch.setenv("ALU_FORCE", "1")

    def launch(script, *args):
        subprocess.run(
            ["bash", str(script), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        return json.loads(capture.read_text())

    return launch, vllm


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
    assert result["env"] == dict(
        zip(ARCH_ENV, (hsa_override, build_arch)), ALU_DISABLE="1", ALU_FORCE="1"
    )
    assert result["argv"][:2] == ["serve", "/model"]


@pytest.mark.parametrize(
    ("backend", "hsa_override"),
    [(None, None), ("ALU_ATTN", ""), ("TRITON_ATTN", "9.0.6")],
)
def test_container_entrypoint_allows_automatic_or_explicit_backend(
    launch_probe, tmp_path, monkeypatch, backend, hsa_override
):
    """Automatic platform selection must remain possible on non-gfx1030 GPUs."""
    launch, vllm = launch_probe
    if hsa_override is not None:
        monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", hsa_override)
    entrypoint = tmp_path / "entrypoint.sh"
    # Replace only the external executable path; run the entrypoint's real logic.
    entrypoint.write_text(
        (ROOT / "docker-r2o/entrypoint.sh")
        .read_text()
        .replace("/opt/venv/bin/vllm", shlex.quote(str(vllm)))
    )
    explicit = [] if backend is None else ["--attention-backend", backend]
    result = launch(entrypoint, "/model", *explicit)
    assert result["argv"].count("--attention-backend") == (backend is not None)
    if explicit:
        assert result["argv"][-2:] == explicit
    assert result["env"]["HSA_OVERRIDE_GFX_VERSION"] == hsa_override


def test_container_image_keeps_build_architecture_out_of_runtime_defaults():
    """The image config must not create an HSA override on any build or host."""
    source = (ROOT / "docker-r2o/Dockerfile").read_text()
    assert not re.search(r"\bHSA_OVERRIDE_GFX_VERSION\s*=", source)
    stages = re.split(r"(?m)^FROM\s", source)
    assert "PYTORCH_ROCM_ARCH=gfx1030" in stages[-2]
    assert not re.search(r"\bPYTORCH_ROCM_ARCH\s*=", stages[-1])
