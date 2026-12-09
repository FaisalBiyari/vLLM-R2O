# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm architecture discovery without initializing HIP in a parent process."""

import json
import os
import re
import subprocess
import sys
from functools import lru_cache

import torch

_VISIBILITY_VARS = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)
_OVERRIDE_PREFIX = "HSA_OVERRIDE_GFX_VERSION"
_runtime_arches: tuple[str, ...] = ()


def canonical_gcn_arch(value: str) -> str:
    """Return the architecture token, or an empty string for invalid reports."""
    arch = value.split(":", 1)[0]
    return arch if re.fullmatch(r"gfx[0-9]{2,3}[0-9a-f]", arch) else ""


def _amdsmi_arches(visible: str | None) -> tuple[str, ...] | None:
    """Resolve HIP ordinals only when AMD SMI supplies enough identity data."""
    try:
        import amdsmi

        amdsmi.amdsmi_init()
        try:
            handles = amdsmi.amdsmi_get_processor_handles()
            arches = tuple(
                canonical_gcn_arch(
                    amdsmi.amdsmi_get_gpu_asic_info(handle).get(
                        "target_graphics_version", ""
                    )
                )
                for handle in handles
            )
            if not all(arches):
                return None
            if visible is None:
                ordinals = list(range(len(handles)))
            elif visible == "":
                return ()
            else:
                tokens = visible.split(",")
                if any(not token.strip().isdecimal() for token in tokens):
                    return None
                ordinals = [int(token) for token in tokens]
                if len(set(ordinals)) != len(ordinals) or any(
                    ordinal >= len(handles) for ordinal in ordinals
                ):
                    return None
            # Enumeration order cannot affect an identical architecture report.
            if len(set(arches)) <= 1:
                return tuple(arches[0] for _ in ordinals)
            by_hip_id = {
                amdsmi.amdsmi_get_gpu_enumeration_info(handle)["hip_id"]: arch
                for handle, arch in zip(handles, arches)
            }
            if len(by_hip_id) != len(handles):
                return None
            return tuple(by_hip_id[ordinal] for ordinal in ordinals)
        finally:
            amdsmi.amdsmi_shut_down()
    except Exception:
        return None


@lru_cache(maxsize=16)
def _stateless_arches(
    visibility: tuple[str | None, ...], overrides: tuple[tuple[str, str], ...]
) -> tuple[str, ...]:
    cuda_visible, hip_visible, rocr_visible, gpu_ordinal = visibility
    visible = hip_visible if hip_visible is not None else cuda_visible
    if not overrides and rocr_visible is None and gpu_ordinal is None:
        arches = _amdsmi_arches(visible)
        if arches is not None:
            return arches

    # AMD SMI reports physical hardware, not HSA's effective ISA. A separate
    # interpreter also resolves UUID/ROCR masks without poisoning later forks.
    probe_env = os.environ.copy()
    for name, value in zip(_VISIBILITY_VARS, visibility):
        if value is None:
            probe_env.pop(name, None)
        else:
            probe_env[name] = value
    for name in tuple(probe_env):
        if name.startswith(_OVERRIDE_PREFIX):
            del probe_env[name]
    probe_env.update(overrides)
    code = """import json, torch
arches = []
if torch.version.hip:
    torch.cuda.init()
    for i in range(torch.cuda.device_count()):
        try:
            arches.append(torch.cuda.get_device_properties(i).gcnArchName)
        except Exception:
            arches.append("")
print(json.dumps(arches))
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=probe_env,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        values = json.loads(result.stdout)
        if not isinstance(values, list) or any(
            not isinstance(value, str) for value in values
        ):
            return ()
        return tuple(canonical_gcn_arch(value) for value in values)
    except (OSError, subprocess.SubprocessError, ValueError):
        return ()


def refresh_gcn_arches() -> tuple[str, ...]:
    """Refresh device metadata after binding a worker, without initializing HIP.

    The homogeneous fast path keeps architecture decisions constant during
    graph compilation, including compilation shared by homogeneous ranks.
    """
    global _runtime_arches
    _stateless_arches.cache_clear()
    _runtime_arches = ()
    if torch.cuda.is_initialized():
        _runtime_arches = tuple(
            _runtime_gcn_arch(i) for i in range(torch.cuda.device_count())
        )
    return _runtime_arches


def _runtime_gcn_arch(device: int) -> str:
    try:
        return canonical_gcn_arch(torch.cuda.get_device_properties(device).gcnArchName)
    except Exception:
        return ""


def get_gcn_arch(device: int | str | torch.device | None = None) -> str:
    """Get the effective architecture of a visible ROCm device.

    Args:
        device: Visible ordinal or CUDA device. None uses the current device
            after HIP initialization, and visible device zero beforehand.

    Returns:
        The exact architecture token, or an empty string when unavailable.
        Build targets and override text are never used as hardware evidence.

    """
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise ValueError("ROCm architecture requires a CUDA device")
        device = device.index
    if device is not None and device < 0:
        raise ValueError("ROCm device ordinal must be nonnegative")
    if torch.cuda.is_initialized():
        arches = _runtime_arches
        if device is None and arches and all(arch == arches[0] for arch in arches):
            return arches[0]
        index = torch.cuda.current_device() if device is None else device
        if arches:
            return arches[index] if index < len(arches) else ""
        return _runtime_gcn_arch(index)
    visibility = tuple(os.environ.get(name) for name in _VISIBILITY_VARS)
    overrides = tuple(
        sorted(
            (name, value)
            for name, value in os.environ.items()
            if name.startswith(_OVERRIDE_PREFIX)
        )
    )
    arches = _stateless_arches(visibility, overrides)
    index = 0 if device is None else device
    return arches[index] if index < len(arches) else ""
