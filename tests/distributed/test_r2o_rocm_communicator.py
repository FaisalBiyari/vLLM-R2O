# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the real ROCm dispatcher with native device services replaced."""

import contextlib
import ctypes
import sys

import pytest
import torch
import torch.distributed as dist

from ._r2o_quickreduce_test_utils import cuda_tensor
from ._r2o_quickreduce_test_utils import (
    quickreduce_runtime as quickreduce_runtime,
)


@pytest.fixture
def rocm_communicator(monkeypatch, quickreduce_runtime):
    from vllm.distributed import parallel_state
    from vllm.distributed.device_communicators import cuda_communicator, pynccl

    runtime = quickreduce_runtime
    runtime.configure(min_size_mb=0, quant_level="FP")
    events = []
    created = []

    class Group:
        def rank(self):
            return 0

        def size(self):
            return 2

    class Stream:
        cuda_stream = 0

        def synchronize(self):
            pass

    class Library:
        failure = ""

        def __init__(self, path):
            if self.failure == "load":
                raise OSError("RCCL unavailable")

        def ncclGetRawVersion(self):
            return 22900

        def ncclGetVersion(self):
            raise RuntimeError("injected failure in redundant native version query")

        def ncclGetUniqueId(self):
            return pynccl.ncclUniqueId()

        def ncclCommInitRank(self, world, unique_id, rank):
            return pynccl.ncclComm_t(1)

        def ncclAllReduce(self, source, target, count, dtype, op, comm, stream):
            events.append("pynccl")
            if self.failure == "reduce":
                raise RuntimeError("injected RCCL execution failure")
            dtype = {6: torch.float16, 7: torch.float32, 9: torch.bfloat16}[int(dtype)]
            nbytes = count * torch.empty((), dtype=dtype).element_size()
            src = (ctypes.c_ubyte * nbytes).from_address(source.value)
            dst = (ctypes.c_ubyte * nbytes).from_address(target.value)
            torch.frombuffer(dst, dtype=dtype).copy_(
                torch.frombuffer(src, dtype=dtype) * 2
            )

        def ncclCommAbort(self, comm):
            events.append("abort")

    device_group = Group()
    cpu_group = Group()
    qr_gather = dist.all_gather_object

    def gather(output, value, group=None):
        if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str):
            qr_gather(output, value, group)
        else:
            output[:] = [value, value]

    def torch_reduce(tensor, group):
        assert group is device_group
        events.append("torch")
        tensor.mul_(2)

    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(dist, "all_reduce", torch_reduce)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        dist,
        "get_backend",
        lambda group: dist.Backend.NCCL if group is device_group else dist.Backend.GLOO,
    )
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: [0, 1])
    monkeypatch.setattr(dist, "broadcast", lambda *args, **kwargs: None)
    monkeypatch.setattr(pynccl, "NCCLLibrary", Library)
    monkeypatch.setattr(pynccl, "current_stream", Stream)
    monkeypatch.setattr(
        torch.accelerator,
        "device_index",
        lambda device: contextlib.nullcontext(),
    )
    monkeypatch.setattr(parallel_state, "_ENABLE_CUSTOM_ALL_REDUCE", True)
    monkeypatch.setattr(
        cuda_communicator.rocm_aiter_ops,
        "is_custom_all_reduce_enabled",
        lambda: True,
    )
    monkeypatch.setattr(cuda_communicator, "is_symmetric_memory_enabled", lambda: False)
    for name in (
        "VLLM_ALLREDUCE_USE_SYMM_MEM",
        "VLLM_ALLREDUCE_USE_FLASHINFER",
        "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC",
        "VLLM_DISABLE_PYNCCL",
    ):
        monkeypatch.setattr(cuda_communicator.envs, name, False)

    def build(*, native_eligible=True, library_failure=""):
        runtime.native.abi = 1 if native_eligible else 0
        Library.failure = library_failure
        with pynccl.defer_comm_warmup_on_rocm():
            communicator = cuda_communicator.CudaCommunicator(
                cpu_group,
                torch.device("cuda:0"),
                device_group,
                unique_name="tp:regression",
                global_ranks=[0, 1],
                global_world_size=2,
            )
        created.append(communicator)
        return communicator, events, Library

    yield build
    for communicator in created:
        if communicator._r2o_failed:
            with pytest.raises(RuntimeError, match="requires worker exit"):
                communicator.destroy()
        else:
            communicator.destroy()


def test_rocm_constructor_withholds_legacy_ipc_and_uses_qualified_native(
    rocm_communicator,
):
    communicator, events, _ = rocm_communicator()
    assert communicator.ca_comm is None
    assert communicator.aiter_ar_comm is None
    assert communicator.fi_ar_comm is None
    assert communicator.qr_comm is not None and not communicator.qr_comm.disabled
    inp = cuda_tensor(torch.arange(16, dtype=torch.float16))
    out = communicator.all_reduce(inp)
    torch.testing.assert_close(out, inp * 2, atol=0, rtol=0)
    assert "pynccl" not in events and "torch" not in events


def test_fused_aiter_cannot_create_an_unqualified_second_communicator(
    rocm_communicator,
):
    from vllm._aiter_ops import _get_or_create_aiter_qr_rmsnorm_comm

    communicator, events, _ = rocm_communicator()
    assert _get_or_create_aiter_qr_rmsnorm_comm(communicator) is None
    assert not hasattr(communicator, "_aiter_qr_rmsnorm_comm")
    inp = cuda_tensor(torch.ones(16, dtype=torch.float16))
    torch.testing.assert_close(communicator.all_reduce(inp), inp * 2, atol=0, rtol=0)
    assert events == []


def test_native_error_cannot_submit_rccl_as_a_second_collective(
    rocm_communicator,
    quickreduce_runtime,
):
    communicator, events, _ = rocm_communicator()
    quickreduce_runtime.native.failure = "reduce"
    inp = cuda_tensor(torch.ones(16, dtype=torch.float16))
    with pytest.raises(RuntimeError, match="injected native reduce failure"):
        communicator.all_reduce(inp)
    with pytest.raises(RuntimeError, match="restart the worker group"):
        communicator.all_reduce(inp)
    assert "pynccl" not in events and "torch" not in events


def test_unsupported_tensor_uses_agreed_pynccl_and_preserves_input(rocm_communicator):
    communicator, events, _ = rocm_communicator()
    inp = cuda_tensor(torch.arange(16, dtype=torch.float32))
    original = inp.clone()
    out = communicator.all_reduce(inp)
    torch.testing.assert_close(out, inp * 2, atol=0, rtol=0)
    torch.testing.assert_close(inp, original, atol=0, rtol=0)
    assert events == ["pynccl"]


def test_unavailable_pynccl_library_uses_agreed_torch_rccl(rocm_communicator):
    communicator, events, _ = rocm_communicator(
        native_eligible=False,
        library_failure="load",
    )
    inp = cuda_tensor(torch.arange(16, dtype=torch.float16))
    out = communicator.all_reduce(inp)
    torch.testing.assert_close(out, inp * 2, atol=0, rtol=0)
    assert events == ["torch"]


def test_rccl_execution_error_propagates_without_a_second_transport(rocm_communicator):
    communicator, events, library = rocm_communicator(native_eligible=False)
    library.failure = "reduce"
    inp = cuda_tensor(torch.ones(16, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="injected RCCL execution failure"):
        communicator.all_reduce(inp)
    with pytest.raises(RuntimeError, match="restart the worker group"):
        communicator.all_reduce(inp)
    assert events == ["pynccl"]


def test_pynccl_none_result_during_public_teardown_is_fatal(rocm_communicator):
    """Order teardown after the router's availability check, before dispatch."""
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    communicator, events, _ = rocm_communicator(native_eligible=False)
    inp = cuda_tensor(torch.ones(16, dtype=torch.float32))
    code = PyNcclCommunicator.all_reduce.__code__
    previous_profile = sys.getprofile()

    def teardown_at_entry(frame, event, arg):
        if event == "call" and frame.f_code is code:
            communicator.pynccl_comm.destroy()

    try:
        sys.setprofile(teardown_at_entry)
        with pytest.raises(RuntimeError, match="returned no output"):
            communicator.all_reduce(inp)
    finally:
        sys.setprofile(previous_profile)
    with pytest.raises(RuntimeError, match="restart the worker group"):
        communicator.all_reduce(inp)
    assert events == ["abort"]


@pytest.mark.parametrize("layout", ["offset", "strided"])
def test_torch_rccl_normalizes_once_without_mutating_input(rocm_communicator, layout):
    communicator, events, _ = rocm_communicator(
        native_eligible=False, library_failure="load")
    raw = torch.arange(17, dtype=torch.float32)
    inp = cuda_tensor(raw[1:] if layout == "offset" else raw[:16].view(4, 4).t())
    original = inp.clone()
    out = communicator.all_reduce(inp)
    assert out.is_contiguous()
    assert out.data_ptr() != inp.data_ptr()
    torch.testing.assert_close(out, original * 2, atol=0, rtol=0)
    torch.testing.assert_close(inp, original, atol=0, rtol=0)
    assert events == ["torch"]
