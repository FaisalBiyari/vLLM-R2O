# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""R2O ALU attention admission. No native import at module import time."""

import os
from importlib import import_module
from typing import NamedTuple

import torch

# Intersection with the companion's advertised capability is checked at
# admission. Do not let a newer wheel silently expand this integration.
SUPPORTED_GQA = (1, 2, 3, 4, 6, 8)
SUPPORTED_HEAD_DIMS = (16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 512)
SUPPORTED_DTYPES = (torch.float16, torch.float32)
SUPPORTED_CACHE_DTYPES = ("auto", "float16", "float32")
KERNEL_PAGE_SIZES = tuple(2**i for i in range(4, 17))
DECODE_ABI = 3
INTEGRATION_ABI = 1


class AluLayerConfig(NamedTuple):
    """Layer-local facts unavailable in the generic selector configuration."""

    num_heads: int
    num_kv_heads: int
    head_size_v: int
    cache_dtype: torch.dtype
    has_alibi: bool = False
    use_alibi_sqrt: bool = False
    chunk_lookback: int = -1
    query_pre_quantized: bool = False


def _enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def disabled_reason() -> str | None:
    for name in ("ALU_DISABLE", "ALU_DISABLE_BACKEND", "ALU_PLATFORM_COMPAT_ONLY"):
        if _enabled(name):
            return f"{name} disables ALU attention"
    return None


def layer_reason(
    layer: AluLayerConfig | None, head_size: int, dtype: torch.dtype
) -> str | None:
    if layer is None:
        return "ALU requires rank-local layer geometry and cache dtype"
    if layer.num_heads <= 0 or layer.num_kv_heads <= 0:
        return "ALU requires positive query and KV head counts"
    if (
        layer.num_heads > 65535
        or layer.num_kv_heads > 65535
        or layer.num_heads % layer.num_kv_heads
        or layer.num_heads // layer.num_kv_heads not in SUPPORTED_GQA
    ):
        return "ALU rank-local GQA ratio or head count not supported"
    if layer.head_size_v != head_size:
        return "ALU requires equal K and V head dimensions"
    if layer.cache_dtype != dtype:
        return "ALU requires equal query and KV cache dtypes"
    if layer.has_alibi or layer.use_alibi_sqrt:
        return "ALU integration does not support ALiBi"
    if layer.chunk_lookback != -1:
        return "ALU integration does not support chunk lookback"
    if layer.query_pre_quantized:
        return "ALU integration does not support prequantized queries"
    return None


def load_native():
    """Return (native module, rejection reason), never launch a GPU kernel.

    Only expected availability/ABI failures are converted to ineligibility.
    No exception from an actual attention invocation is caught here.
    """
    reason = disabled_reason()
    if reason:
        return None, reason
    if not torch.version.hip:
        return None, "ALU requires ROCm PyTorch"
    try:
        native = getattr(import_module("alu_attn"), "_C")
        capability = import_module("alu_attn.concurrency")
        if getattr(native, "DECODE_ABI_VERSION", None) != DECODE_ABI:
            return None, f"ALU requires decode ABI {DECODE_ABI}"
        if getattr(native, "ATTENTION_INTEGRATION_ABI", None) != INTEGRATION_ABI:
            return None, f"ALU requires attention integration ABI {INTEGRATION_ABI}"
        for name in ("fwd_varlen", "dec"):
            if not callable(getattr(native, name, None)):
                return None, f"ALU native symbol {name} missing"
        # Require the wheel to describe every supported specialization.
        # A wheel with additional capabilities does not expand host support.
        if not set(SUPPORTED_GQA).issubset(capability.SUPPORTED_GQA):
            return None, "ALU companion GQA specializations do not match R2O"
        if not set(SUPPORTED_HEAD_DIMS).issubset(capability.SUPPORTED_HEAD_DIMS):
            return None, "ALU companion head dimensions do not match R2O"
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        return None, f"ALU companion unavailable: {type(exc).__name__}: {exc}"
    return native, None


def device_reason(device: torch.device) -> str | None:
    if not torch.version.hip or device.type != "cuda":
        return "ALU requires a ROCm GPU"
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]
    if arch != "gfx1030":
        return f"ALU requires runtime-reported gfx1030, got {arch}"
    return None
