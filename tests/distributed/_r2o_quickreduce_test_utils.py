# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""External CUDA/native services for exercising real QuickAllReduce objects."""

import contextlib
import importlib
import sys
import types
from dataclasses import dataclass, replace

import pytest
import torch
import torch.distributed as dist


class CpuBackedCudaTensor(torch.Tensor):
    """Real CPU tensor storage with mocked external GPU placement metadata."""

    device_index = 0

    @property
    def device(self):
        return torch.device("cuda", type(self).device_index)


def cuda_tensor(tensor):
    return tensor.as_subclass(CpuBackedCudaTensor)


@dataclass
class _DeviceProperties:
    gcnArchName: str


class NativeQuickReduceService:
    def __init__(self, binary_path, rank, profile):
        self.__file__ = str(binary_path)
        self.rank = rank
        self.profile = profile
        self.abi = 1
        self.failure = ""
        self.peer_atomics = True
        self.calls = []
        self.live = set()
        self.next_handle = 100 + rank

    def _call(self, operation, *args):
        self.calls.append((operation, *args))
        if self.failure == operation:
            raise RuntimeError(f"injected native {operation} failure")

    def qr_abi_version(self):
        return self.abi

    def qr_profile(self):
        return self.profile

    def qr_device_identity(self, device):
        self._call("identity", device)
        return f"0000:{device + 1:02x}:00.0"

    def qr_peer_access(self, device, peer):
        self._call("peer", device, peer)
        return self.peer_atomics

    def qr_max_size(self):
        return 64 * 1024 * 1024

    def init_custom_qr(self, rank, world, capacity):
        self._call("allocate", rank, world, capacity)
        handle = self.next_handle
        self.next_handle += 2
        self.live.add(handle)
        return handle

    def qr_get_handle(self, handle):
        self._call("export", handle)
        return torch.full((64,), self.rank, dtype=torch.uint8)

    def qr_open_handles(self, handle, handles, identities):
        self._call("import", handle, len(handles), tuple(identities))

    def qr_all_reduce(self, handle, inp, out, codec, cast):
        self._call("reduce", handle, inp, out, codec, cast)
        out.copy_(inp * 2)

    def qr_quiesce(self, handle):
        self._call("quiesce", handle)

    def qr_close_peers(self, handle):
        self._call("close_peers", handle)

    def qr_destroy(self, handle):
        self._call("destroy", handle)
        self.live.remove(handle)


class QuickReduceRuntime:
    """Mock hardware, native functions and optionally a two-rank control group."""

    def __init__(self, monkeypatch, binary_path, *, rank=0, real_group=None):
        from vllm.distributed.device_communicators import quick_all_reduce as qr

        self.qr = qr
        self.rank = rank
        self.group = real_group if real_group is not None else object()
        self.capturing = False
        self.arch = "gfx942"
        self.xgmi = True
        self.peer_change = None
        self.communicators = []
        self.native = NativeQuickReduceService(binary_path, rank, qr.ROCM_PROFILE)
        self.monkeypatch = monkeypatch
        monkeypatch.setattr(qr.current_platform, "is_rocm", lambda: True)
        monkeypatch.setattr(
            torch.cuda, "device", lambda device: contextlib.nullcontext()
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: rank)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda device: _DeviceProperties(self.arch),
        )
        monkeypatch.setattr(
            torch.cuda,
            "is_current_stream_capturing",
            lambda: self.capturing,
        )
        monkeypatch.setattr(CpuBackedCudaTensor, "device_index", rank)
        real_empty = torch.empty

        def empty(*args, device=None, **kwargs):
            if device is not None and torch.device(device).type == "cuda":
                return cuda_tensor(real_empty(*args, device="cpu", **kwargs))
            return real_empty(*args, device=device, **kwargs)

        monkeypatch.setattr(torch, "empty", empty)
        real_import = importlib.import_module

        def import_module(name, package=None):
            if name in ("vllm._custom_ops", "vllm._C"):
                return self.native
            return real_import(name, package)

        monkeypatch.setattr(importlib, "import_module", import_module)

        def external_module():
            qr._check_native_api(self.native, qr.GFX1030_PROFILE)
            return self.native

        monkeypatch.setattr(qr, "_load_gfx1030_external_qr", external_module)
        amdsmi = types.ModuleType("amdsmi")
        amdsmi.amdsmi_init = lambda: None
        amdsmi.amdsmi_shut_down = lambda: None
        amdsmi.amdsmi_get_processor_handle_from_bdf = lambda identity: identity
        amdsmi.amdsmi_topo_get_link_type = lambda a, b: {
            "hops": 1,
            "type": 2 if self.xgmi else 1,
        }
        monkeypatch.setitem(sys.modules, "amdsmi", amdsmi)
        for name in (
            "ALU_DISABLE",
            "ALU_PLATFORM_COMPAT_ONLY",
            "ALU_DISABLE_QUICK_REDUCE",
        ):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("VLLM_ROCM_GFX1030_QUICK_REDUCE", "1")
        if real_group is None:
            monkeypatch.setattr(dist, "get_rank", lambda group=None: rank)
            monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
            monkeypatch.setattr(
                dist, "get_backend", lambda group=None: dist.Backend.GLOO
            )

            def gather(received, item, group=None):
                phase, value = item
                for peer in range(2):
                    peer_value = value
                    if phase == "eligibility":
                        peer_value = replace(
                            value,
                            rank=peer,
                            device_id=f"0000:{peer + 1:02x}:00.0",
                        )
                    if self.peer_change is not None:
                        peer_value = self.peer_change(phase, peer, peer_value)
                    received[peer] = (phase, peer_value)

            monkeypatch.setattr(dist, "all_gather_object", gather)

    def configure(
        self,
        *,
        min_size_mb=None,
        quantization_min_size=None,
        quant_level="INT4",
        cast_bf16=False,
        max_size_mb=16,
    ):
        settings = {
            "VLLM_BATCH_INVARIANT": False,
            "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": quant_level,
            "VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16": cast_bf16,
            "VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB": max_size_mb,
            "VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB": min_size_mb,
            "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB": (
                None if quantization_min_size is None else quantization_min_size // 1024
            ),
        }
        for name, value in settings.items():
            self.monkeypatch.setattr(self.qr.envs, name, value)

    def make(self, *, enabled=True, **settings):
        self.configure(**settings)
        communicator = self.qr.QuickAllReduce(self.group, self.rank, enabled=enabled)
        self.communicators.append(communicator)
        return communicator

    def close(self):
        for communicator in self.communicators:
            if not communicator._failed:
                communicator.close()


@pytest.fixture
def quickreduce_runtime(monkeypatch, tmp_path):
    binary_path = tmp_path / "native.so"
    binary_path.write_bytes(b"test QuickReduce ABI")
    runtime = QuickReduceRuntime(monkeypatch, binary_path)
    yield runtime
    runtime.close()
