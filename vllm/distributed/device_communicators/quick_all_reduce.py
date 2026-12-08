# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import importlib
import importlib.machinery
import importlib.util
import os
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed.device_communicators.quick_reduce_policy import (
    GFX1030_MAX_BYTES,
    GFX1030_PROFILE,
    QR_ABI_VERSION,
    QR_REQUIRED_APIS,
    ROCM_PROFILE,
    QuickReduceConfig,
    QuickReduceProposal,
    startup_rejection,
    topology_rejection,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)
KB = 1024
MB = 1024 * KB


def _binary_digest(path: str | Path) -> str:
    with open(path, "rb") as binary:
        digest = hashlib.file_digest(binary, "sha256").hexdigest()
    return f"{digest}:{torch.__version__}:{torch.version.hip}"


def _check_native_api(module: Any, profile: str) -> None:
    missing = [
        name for name in QR_REQUIRED_APIS if not callable(getattr(module, name, None))
    ]
    if missing:
        raise RuntimeError(f"QuickReduce native APIs missing: {missing}")
    abi = module.qr_abi_version()
    if type(abi) is not int or abi != QR_ABI_VERSION:
        raise RuntimeError("incompatible R2O QuickReduce native ABI")
    if module.qr_profile() != profile:
        raise RuntimeError("incompatible R2O QuickReduce native profile")


def _load_gfx1030_external_qr():
    path = os.getenv("VLLM_ROCM_GFX1030_QUICK_REDUCE_SO")
    if not path:
        raise RuntimeError("VLLM_ROCM_GFX1030_QUICK_REDUCE_SO is not configured")
    binary = Path(path).expanduser().resolve(strict=True)
    # Extension filenames may contain a CPython/ABI suffix after the module name.
    module_name = binary.name.split(".", 1)[0]
    if not module_name.isidentifier() or not binary.is_file():
        raise RuntimeError("invalid gfx1030 QuickReduce extension filename")
    spec = importlib.util.spec_from_file_location(module_name, binary)
    if spec is None or not isinstance(
        spec.loader, importlib.machinery.ExtensionFileLoader
    ):
        raise RuntimeError(f"cannot load gfx1030 QuickReduce module: {binary}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _check_native_api(module, GFX1030_PROFILE)
    return module


def _full_xgmi_clique(device_ids: list[str]) -> bool:
    # Resolve topology by the native PCI identities, not AMD SMI list indices
    # or rank-local HIP_VISIBLE_DEVICES ordinals.
    import amdsmi

    amdsmi.amdsmi_init()
    try:
        handles = [
            amdsmi.amdsmi_get_processor_handle_from_bdf(identity)
            for identity in device_ids
        ]
        for source, handle in enumerate(handles):
            for target, peer in enumerate(handles):
                if source == target:
                    continue
                link = amdsmi.amdsmi_topo_get_link_type(handle, peer)
                if link["hops"] != 1 or link["type"] != 2:
                    return False
        return True
    finally:
        amdsmi.amdsmi_shut_down()


class QuickReduceRegime(Enum):
    FP = 0
    INT8 = 1
    INT6 = 2
    INT4 = 3
    INT3 = 4
    NONE = 5


class QuickAllReduce:
    """One group-agreed, eager-only native QuickReduce communicator.

    All ranks must construct and explicitly close this object in the same
    order, including ranks that locally disable the optional accelerator.
    Tensor dtype and element count follow the normal all-reduce contract.
    """

    _SUPPORTED_WORLD_SIZES = [2, 4, 8]
    _SUPPORTED_DTYPES = [torch.float16, torch.bfloat16]
    _QR_MIN_SIZE = {
        (torch.float16, 2): [1 * MB, 2 * MB, 2 * MB, 1 * MB, 1 * MB],
        (torch.float16, 4): [1 * MB, 16 * MB, 4 * MB, 2 * MB, 2 * MB],
        (torch.float16, 8): [16 * MB, 4 * MB, 4 * MB, 2 * MB, 2 * MB],
        (torch.bfloat16, 2): [2 * MB, 8 * MB, 8 * MB, 8 * MB, 8 * MB],
        (torch.bfloat16, 4): [8 * MB, 64 * MB, 64 * MB, 16 * MB, 16 * MB],
        (torch.bfloat16, 8): [16 * MB, 2048 * MB, 2048 * MB, 2048 * MB, 2048 * MB],
    }

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        *,
        enabled: bool = True,
    ) -> None:
        self.disabled = True
        self._ptr = 0
        self._failed = False
        self._capture_depth = 0
        self._flydsl_int4 = None
        self._gfx1030_experimental = False
        self._qr_ops: Any = None
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.arch = ""
        self.disabled_reason = "not initialized"
        if dist.get_backend(group) != dist.Backend.GLOO:
            raise ValueError("QuickReduce requires a registered Gloo control group")
        if self.world_size == 1:
            return

        proposal = self._local_proposal(device, enabled)
        proposals = self._exchange("eligibility", proposal)
        reason = startup_rejection(proposals)
        if reason:
            self._disable(reason)
            return
        self._peer_ids = [p.device_id for p in proposals]
        report = self._local_topology(proposal.profile)
        reason = topology_rejection(
            proposal.profile, self._exchange("topology", report)
        )
        if reason:
            self._disable(reason)
            return
        self.fully_connected = all(item[1] for item in self._topology_reports)
        self.init_quick_all_reduce()

    def _local_proposal(self, device, enabled: bool) -> QuickReduceProposal:
        try:
            if not current_platform.is_rocm():
                raise RuntimeError("ROCm is unavailable")
            self.device = torch.device(
                f"cuda:{device}" if isinstance(device, int) else device
            )
            if self.device.type != "cuda":
                raise RuntimeError("QuickReduce requires a HIP device")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            self.arch = torch.cuda.get_device_properties(self.device).gcnArchName.split(
                ":", 1
            )[0]
            self._gfx1030_experimental = self.arch == "gfx1030"
            if not enabled or envs.VLLM_BATCH_INVARIANT:
                raise RuntimeError("QuickReduce disabled by group configuration")
            if self._gfx1030_experimental:
                for name in (
                    "ALU_DISABLE",
                    "ALU_PLATFORM_COMPAT_ONLY",
                    "ALU_DISABLE_QUICK_REDUCE",
                ):
                    if os.getenv(name, "0").strip().lower() not in (
                        "",
                        "0",
                        "false",
                        "no",
                        "off",
                    ):
                        raise RuntimeError(f"{name} disables QuickReduce")
                if os.getenv("VLLM_ROCM_GFX1030_QUICK_REDUCE", "0") != "1":
                    raise RuntimeError("gfx1030 QuickReduce was not explicitly enabled")
                self._qr_ops = _load_gfx1030_external_qr()
                profile = GFX1030_PROFILE
                binary = self._qr_ops.__file__
            elif self.arch in ("gfx942", "gfx950"):
                self._qr_ops = importlib.import_module("vllm._custom_ops")
                profile = ROCM_PROFILE
                _check_native_api(self._qr_ops, profile)
                binary = importlib.import_module("vllm._C").__file__
            else:
                raise RuntimeError(f"unsupported QuickReduce architecture: {self.arch}")
            config = self._read_config()
            native_capacity = self._qr_ops.qr_max_size()
            if (
                type(native_capacity) is not int
                or native_capacity <= 0
                or config.max_bytes > native_capacity
            ):
                raise RuntimeError("QuickReduce capacity exceeds native byte limit")
            reason = config.rejection(profile, self.world_size)
            if reason:
                raise RuntimeError(reason)
            model = get_current_vllm_config_or_none()
            if model is not None and model.model_config is not None:
                supported = (
                    [torch.float16]
                    if self._gfx1030_experimental
                    else self._SUPPORTED_DTYPES
                )
                if model.model_config.dtype not in supported:
                    raise RuntimeError("model dtype is unsupported by QuickReduce")
            self.qr_quant_level = QuickReduceRegime[config.regime]
            self.use_fp16_kernels = config.cast_bf16
            self.qr_max_size = config.max_bytes
            self.qr_min_size = config.min_bytes
            self.qr_quantization_min_size = config.quantization_min_bytes
            return QuickReduceProposal(
                rank=self.rank,
                enabled=True,
                arch=self.arch,
                host_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                device_id=self._qr_ops.qr_device_identity(self.device.index).lower(),
                profile=profile,
                abi=self._qr_ops.qr_abi_version(),
                module_digest=_binary_digest(binary),
                config=config,
            )
        except Exception as exc:
            return QuickReduceProposal(
                rank=self.rank,
                enabled=False,
                arch=self.arch,
                reason=f"{type(exc).__name__}: {exc}",
            )

    def _read_config(self) -> QuickReduceConfig:
        regime = envs.VLLM_ROCM_QUICK_REDUCE_QUANTIZATION
        if self._gfx1030_experimental:
            # This profile has its own measured boundary and never narrows BF16.
            return QuickReduceConfig(regime, False, GFX1030_MAX_BYTES, 0)
        max_mb = envs.VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB
        max_bytes = self._qr_ops.qr_max_size() if max_mb is None else max_mb * MB
        return QuickReduceConfig(
            regime,
            envs.VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16,
            max_bytes,
            self._get_qr_min_size(max_bytes),
            self._get_qr_quantization_min_size(),
        )

    def _local_topology(self, profile: str) -> tuple[bool, bool, str]:
        try:
            atomics = all(
                self._qr_ops.qr_peer_access(self.device.index, peer)
                for rank, peer in enumerate(self._peer_ids)
                if rank != self.rank
            )
            if not atomics:
                return False, False, "HIP peer access or native atomics unavailable"
            needs_xgmi = profile == GFX1030_PROFILE or self.world_size > 2
            xgmi = _full_xgmi_clique(self._peer_ids) if needs_xgmi else False
            return True, xgmi, ""
        except Exception as exc:
            return False, False, f"topology probe failed: {exc}"

    def _exchange(self, phase: str, value: Any) -> list[Any]:
        received = [None] * self.world_size
        try:
            dist.all_gather_object(received, (phase, value), group=self.group)
            if any(
                not isinstance(item, tuple) or len(item) != 2 or item[0] != phase
                for item in received
            ):
                raise RuntimeError(f"QuickReduce phase disagreement: {phase}")
        except Exception:
            self._failed = True
            raise
        values = [item[1] for item in received]
        if phase == "topology":
            self._topology_reports = values
        return values

    def _disable(self, reason: str) -> None:
        self.disabled_reason = reason
        self.disabled = True
        logger.info("QuickReduce disabled for this group: %s; using RCCL.", reason)

    def init_quick_all_reduce(self) -> None:
        """Allocate/export locally, then agree before any IPC imports."""
        handle = None
        error = ""
        try:
            with torch.cuda.device(self.device):
                self._ptr = self._qr_ops.init_custom_qr(
                    self.rank, self.world_size, self.qr_max_size
                )
                if not self._ptr:
                    raise RuntimeError("native QuickReduce returned a null handle")
                handle = self._qr_ops.qr_get_handle(self._ptr)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        staged = self._exchange("allocate/export", (error, handle))
        if any(item[0] for item in staged):
            self._release()
            self._disable("at least one rank could not allocate/export IPC buffers")
            return
        error = ""
        try:
            with torch.cuda.device(self.device):
                self._qr_ops.qr_open_handles(
                    self._ptr, [item[1] for item in staged], self._peer_ids
                )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        if any(self._exchange("import", error)):
            self._release()
            self._disable("at least one rank could not import qualified IPC buffers")
            return
        # FlyDSL has a separate unversioned startup/collective contract. It must
        # be qualified independently before joining this agreed native route.
        self.disabled_reason = ""
        self.disabled = False

    @staticmethod
    def _get_qr_min_size(qr_max_size: int | None) -> int | None:
        value = envs.VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB
        if value is None:
            return None
        if value < 0:
            raise ValueError("QuickReduce minimum must be non-negative")
        value *= MB
        if qr_max_size is not None and value > qr_max_size:
            raise ValueError("minimum exceeds effective QuickReduce max size")
        return value

    @staticmethod
    def _get_qr_quantization_min_size() -> int | None:
        value = envs.VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB
        if value is not None and value < 0:
            raise ValueError("QuickReduce quantization threshold must be non-negative")
        return None if value is None else value * KB

    def _rocm_arch_available(self) -> bool:
        return current_platform.is_rocm() and self.arch in (
            "gfx1030",
            "gfx942",
            "gfx950",
        )

    @property
    def is_capturing(self) -> bool:
        return self._capture_depth > 0

    @contextmanager
    def capture(self):
        """Route both graph warmup and capture through the agreed RCCL path."""
        self._capture_depth += 1
        try:
            yield
        finally:
            self._capture_depth -= 1

    def should_quick_allreduce(self, inp: torch.Tensor) -> bool:
        if self._failed:
            raise RuntimeError("QuickReduce communicator failed; restart the workers")
        if self.disabled or self.is_capturing:
            return False
        if inp.device != self.device or inp.layout != torch.strided:
            raise ValueError("QuickReduce requires a dense tensor on its bound device")
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                return False
        if inp.dtype not in self._SUPPORTED_DTYPES:
            return False
        if self._gfx1030_experimental and inp.dtype != torch.float16:
            return False
        size = inp.numel() * inp.element_size()
        if size == 0 or size % 16:
            return False
        dtype = torch.float16 if self.use_fp16_kernels else inp.dtype
        minimum = self.qr_min_size
        if minimum is None:
            minimum = self._QR_MIN_SIZE[(dtype, self.world_size)][
                self.qr_quant_level.value
            ]
        # Local strides and pointer alignment must not select a different
        # collective on one rank. Normalize them after agreeing on this route.
        return minimum <= size <= self.qr_max_size

    def quick_all_reduce(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.should_quick_allreduce(inp):
            raise RuntimeError("input is not eligible for eager QuickReduce")
        try:
            if out is not None and (
                out.shape != inp.shape
                or out.dtype != inp.dtype
                or out.device != inp.device
                or out.layout != torch.strided
            ):
                raise ValueError(
                    "QuickReduce output must match input shape/dtype/device"
                )
            if out is not None and torch._C._overlaps(inp, out):
                raise ValueError("QuickReduce input/output storage must not overlap")
            normalized = inp.contiguous()
            if normalized.data_ptr() % 16:
                normalized = normalized.clone()
            result = (
                out
                if (
                    out is not None and out.is_contiguous() and out.data_ptr() % 16 == 0
                )
                else torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
            )
            with torch.cuda.device(self.device):
                self._qr_ops.qr_all_reduce(
                    self._ptr,
                    normalized,
                    result,
                    self._get_qr_quant_level(inp),
                    self.use_fp16_kernels,
                )
            if out is not None and out is not result:
                out.copy_(result)
                return out
            return result
        except Exception:
            self._failed = True
            raise

    def _use_flydsl_int4(self, inp: torch.Tensor) -> bool:
        return False

    def uses_flydsl_int4(self, inp: torch.Tensor) -> bool:
        return False

    def _get_qr_quant_level(self, inp: torch.Tensor) -> int:
        minimum = self.qr_quantization_min_size
        if minimum is not None and inp.numel() * inp.element_size() < minimum:
            return QuickReduceRegime.FP.value
        return self.qr_quant_level.value

    def _release(self) -> None:
        # Every rank participates, including ranks whose allocation failed.
        for phase, operation in (
            ("quiesce", "qr_quiesce"),
            ("close imports", "qr_close_peers"),
            ("release exporter", "qr_destroy"),
        ):
            error = ""
            try:
                if self._ptr:
                    with torch.cuda.device(self.device):
                        getattr(self._qr_ops, operation)(self._ptr)
                    if operation == "qr_destroy":
                        self._ptr = 0
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            if any(self._exchange(phase, error)):
                self._failed = True
                raise RuntimeError(f"QuickReduce {phase} failed; workers must exit")
        self.disabled = True

    def close(self) -> None:
        if self._failed:
            # A failed peer may still be using exported storage. Process exit
            # owns the remaining resources; a destructor cannot prove quiescence.
            raise RuntimeError("failed QuickReduce communicator requires worker exit")
        if not self.disabled:
            self._release()

    def __del__(self):
        # Never perform a collective or release a peer's live exporter here.
        pass
