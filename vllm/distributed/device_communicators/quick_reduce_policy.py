# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dependency-free agreement rules for the R2O QuickReduce protocol."""

from dataclasses import dataclass

QR_ABI_VERSION = 1
GFX1030_PROFILE = "gfx1030-fp16-fp-v1"
ROCM_PROFILE = "rocm-fp16-bf16-v1"
GFX1030_MAX_BYTES = 327680
QR_REQUIRED_APIS = (
    "qr_abi_version",
    "qr_profile",
    "qr_device_identity",
    "qr_peer_access",
    "init_custom_qr",
    "qr_get_handle",
    "qr_open_handles",
    "qr_all_reduce",
    "qr_max_size",
    "qr_quiesce",
    "qr_close_peers",
    "qr_destroy",
)


@dataclass(frozen=True)
class QuickReduceConfig:
    regime: str
    cast_bf16: bool
    max_bytes: int
    min_bytes: int | None = None
    quantization_min_bytes: int | None = None

    def rejection(self, profile: str, world_size: int) -> str | None:
        if self.regime not in ("FP", "INT8", "INT6", "INT4", "INT3"):
            return "QuickReduce is disabled or its quantization regime is invalid"
        if self.regime == "INT3" and world_size != 2:
            return "INT3 requires two ranks"
        if type(self.max_bytes) is not int or not 0 < self.max_bytes <= 2**31:
            return "invalid QuickReduce byte capacity"
        if self.max_bytes % 16:
            return "QuickReduce byte capacity must be aligned to 16 bytes"
        if self.min_bytes is not None and (
            type(self.min_bytes) is not int or not 0 <= self.min_bytes <= self.max_bytes
        ):
            return "invalid QuickReduce minimum byte size"
        if self.quantization_min_bytes is not None and (
            type(self.quantization_min_bytes) is not int
            or self.quantization_min_bytes < 0
        ):
            return "invalid QuickReduce quantization threshold"
        if type(self.cast_bf16) is not bool:
            return "invalid QuickReduce BF16 cast setting"
        if profile == GFX1030_PROFILE and (
            self.regime != "FP" or self.cast_bf16 or self.max_bytes > GFX1030_MAX_BYTES
        ):
            return "gfx1030 requires uncompressed FP16 within 327680 bytes"
        return None


@dataclass(frozen=True)
class QuickReduceProposal:
    rank: int
    enabled: bool
    arch: str = ""
    host_id: str = ""
    device_id: str = ""
    profile: str = ""
    abi: int = 0
    module_digest: str = ""
    config: QuickReduceConfig | None = None
    reason: str = ""


def startup_rejection(proposals: list[QuickReduceProposal]) -> str | None:
    """Return the same fallback reason on every rank, before IPC allocation."""
    world_size = len(proposals)
    if world_size not in (2, 4, 8):
        return "QuickReduce requires 2, 4, or 8 ranks"
    if any(not isinstance(p, QuickReduceProposal) for p in proposals):
        raise RuntimeError("malformed QuickReduce startup agreement")
    if [p.rank for p in proposals] != list(range(world_size)):
        raise RuntimeError("invalid rank order in QuickReduce startup agreement")
    for p in proposals:
        if not p.enabled or p.reason:
            return f"rank {p.rank}: {p.reason or 'QuickReduce disabled'}"
    first = proposals[0]
    if first.profile not in (GFX1030_PROFILE, ROCM_PROFILE):
        return "unknown QuickReduce native profile"
    expected_archs = (
        ("gfx1030",) if first.profile == GFX1030_PROFILE else ("gfx942", "gfx950")
    )
    if first.arch not in expected_archs:
        return "unsupported runtime-reported QuickReduce architecture"
    if first.profile == GFX1030_PROFILE and world_size not in (2, 4):
        return "gfx1030 QuickReduce is qualified for TP2/TP4 routing only"
    if first.abi != QR_ABI_VERSION or type(first.abi) is not int:
        return "incompatible R2O QuickReduce ABI"
    if not first.host_id or not first.module_digest or first.config is None:
        return "missing QuickReduce host, binary, or configuration evidence"
    agreed = ("arch", "host_id", "profile", "abi", "module_digest", "config")
    for field in agreed:
        if any(getattr(p, field) != getattr(first, field) for p in proposals):
            return f"ranks disagree on QuickReduce {field}"
    identities = [p.device_id for p in proposals]
    if any(not identity for identity in identities):
        return "missing native GPU identity"
    if len(set(identities)) != world_size:
        return "QuickReduce requires distinct physical GPUs"
    return first.config.rejection(first.profile, world_size)


def topology_rejection(
    profile: str, reports: list[tuple[bool, bool, str]]
) -> str | None:
    """Require directed peer atomics and the profile's XGMI topology."""
    for rank, (peer_atomics, full_xgmi, reason) in enumerate(reports):
        if reason or not peer_atomics:
            return f"rank {rank}: {reason or 'directed peer atomics unavailable'}"
        if (profile == GFX1030_PROFILE or len(reports) > 2) and not full_xgmi:
            return f"rank {rank}: a complete one-hop XGMI clique is required"
    return None


def fallback_transport(reports: list[tuple[bool, bool]]) -> str:
    """Agree on one RCCL transport before any collective is submitted."""
    if reports and all(pynccl for pynccl, _ in reports):
        return "pynccl"
    if reports and all(device_group for _, device_group in reports):
        return "torch"
    raise RuntimeError("ranks have no common RCCL fallback transport")
