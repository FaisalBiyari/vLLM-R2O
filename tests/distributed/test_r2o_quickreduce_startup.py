# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real constructors and Gloo rendezvous with external HIP services mocked."""

import multiprocessing as mp
import queue
import time
import traceback
from dataclasses import replace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from vllm.distributed.device_communicators import quick_all_reduce as qr

from ._r2o_quickreduce_test_utils import (
    QuickReduceRuntime,
    cuda_tensor,
)
from ._r2o_quickreduce_test_utils import (
    quickreduce_runtime as quickreduce_runtime,
)

_EXTERNAL_LOADER = qr._load_gfx1030_external_qr


def _operations(runtime):
    return [call[0] for call in runtime.native.calls]


def test_missing_optional_binary_becomes_shared_fallback(
    monkeypatch,
    quickreduce_runtime,
    tmp_path,
):
    runtime = quickreduce_runtime
    runtime.arch = "gfx1030"
    monkeypatch.setattr(qr, "_load_gfx1030_external_qr", _EXTERNAL_LOADER)
    monkeypatch.setenv(
        "VLLM_ROCM_GFX1030_QUICK_REDUCE_SO",
        str(tmp_path / "missing.so"),
    )
    communicator = runtime.make(quant_level="FP")
    assert communicator.disabled
    assert "FileNotFoundError" in communicator.disabled_reason
    assert "allocate" not in _operations(runtime)


@pytest.mark.parametrize(
    "flag",
    [
        "ALU_DISABLE",
        "ALU_PLATFORM_COMPAT_ONLY",
        "ALU_DISABLE_QUICK_REDUCE",
    ],
)
def test_disable_flags_win_over_force_before_native_loading(
    monkeypatch,
    quickreduce_runtime,
    flag,
):
    runtime = quickreduce_runtime
    runtime.arch = "gfx1030"
    monkeypatch.setenv("ALU_FORCE", "1")
    monkeypatch.setenv(flag, "1")
    communicator = runtime.make(quant_level="FP")
    assert communicator.disabled
    assert flag in communicator.disabled_reason
    assert not runtime.native.calls


@pytest.mark.parametrize("api", qr.QR_REQUIRED_APIS)
def test_missing_native_api_rejects_before_allocation(quickreduce_runtime, api):
    runtime = quickreduce_runtime
    setattr(runtime.native, api, None)
    communicator = runtime.make()
    assert communicator.disabled
    assert "APIs missing" in communicator.disabled_reason
    assert "allocate" not in _operations(runtime)


@pytest.mark.parametrize("abi", [0, 2, True])
def test_incompatible_native_abi_rejects_before_allocation(quickreduce_runtime, abi):
    runtime = quickreduce_runtime
    runtime.native.abi = abi
    communicator = runtime.make()
    assert communicator.disabled
    assert "ABI" in communicator.disabled_reason
    assert "allocate" not in _operations(runtime)


def test_probe_uses_bound_visible_device(monkeypatch, tmp_path):
    binary = tmp_path / "native.so"
    binary.write_bytes(b"native test")
    runtime = QuickReduceRuntime(monkeypatch, binary, rank=1)
    try:
        communicator = runtime.make()
        assert not communicator.disabled
        assert ("identity", 1) in runtime.native.calls
        assert ("identity", 0) not in runtime.native.calls
    finally:
        runtime.close()


def test_peer_disable_prevents_local_native_initialization(quickreduce_runtime):
    runtime = quickreduce_runtime

    def peer_change(phase, rank, value):
        if phase == "eligibility" and rank == 1:
            return replace(value, enabled=False, reason="explicit disable")
        return value

    runtime.peer_change = peer_change
    communicator = runtime.make()
    assert communicator.disabled
    assert communicator.disabled_reason == "rank 1: explicit disable"
    assert "allocate" not in _operations(runtime)


@pytest.mark.parametrize("failure", ["allocate", "export", "import"])
def test_partial_initialization_releases_local_resources(quickreduce_runtime, failure):
    runtime = quickreduce_runtime
    runtime.native.failure = failure
    communicator = runtime.make()
    assert communicator.disabled
    assert not runtime.native.live
    operations = _operations(runtime)
    if failure == "allocate":
        assert "import" not in operations
        assert "destroy" not in operations
    else:
        assert operations[-3:] == ["quiesce", "close_peers", "destroy"]


def test_failed_peer_allocation_releases_successful_rank(quickreduce_runtime):
    runtime = quickreduce_runtime

    def peer_change(phase, rank, value):
        if phase == "allocate/export" and rank == 1:
            return "peer allocation failed", None
        return value

    runtime.peer_change = peer_change
    communicator = runtime.make()
    assert communicator.disabled
    assert not runtime.native.live
    assert "import" not in _operations(runtime)
    assert _operations(runtime)[-3:] == ["quiesce", "close_peers", "destroy"]


def test_teardown_stops_before_exporter_release_if_peer_close_fails(
    quickreduce_runtime,
):
    runtime = quickreduce_runtime
    communicator = runtime.make()
    runtime.native.failure = "close_peers"
    with pytest.raises(RuntimeError, match="close imports failed"):
        communicator.close()
    assert runtime.native.live
    assert "destroy" not in _operations(runtime)
    with pytest.raises(RuntimeError, match="requires worker exit"):
        communicator.close()


def test_close_is_idempotent_after_group_release(quickreduce_runtime):
    runtime = quickreduce_runtime
    communicator = runtime.make()
    communicator.close()
    communicator.close()
    assert _operations(runtime).count("destroy") == 1
    assert not runtime.native.live


@pytest.mark.parametrize("layout", ["contiguous", "strided", "misaligned"])
def test_rank_local_layout_is_normalized_without_selecting_another_collective(
    quickreduce_runtime,
    layout,
):
    runtime = quickreduce_runtime
    communicator = runtime.make(min_size_mb=0, quant_level="FP")
    if layout == "strided":
        inp = cuda_tensor(torch.arange(32, dtype=torch.float16)[::2])
    elif layout == "misaligned":
        inp = cuda_tensor(torch.arange(17, dtype=torch.float16)[1:])
    else:
        inp = cuda_tensor(torch.arange(16, dtype=torch.float16))
    assert communicator.should_quick_allreduce(inp)
    out = communicator.quick_all_reduce(inp)
    torch.testing.assert_close(out, inp * 2, atol=0, rtol=0)
    native_input = next(call[2] for call in runtime.native.calls if call[0] == "reduce")
    assert native_input.is_contiguous()
    assert native_input.data_ptr() % 16 == 0


def test_native_execution_error_is_not_retried_or_converted_to_fallback(
    quickreduce_runtime,
):
    runtime = quickreduce_runtime
    communicator = runtime.make(min_size_mb=0)
    runtime.native.failure = "reduce"
    inp = cuda_tensor(torch.ones(16, dtype=torch.float16))
    with pytest.raises(RuntimeError, match="injected native reduce failure"):
        communicator.quick_all_reduce(inp)
    with pytest.raises(RuntimeError, match="restart the workers"):
        communicator.quick_all_reduce(inp)
    assert _operations(runtime).count("reduce") == 1


def test_capture_declines_quickreduce_before_native_entry(quickreduce_runtime):
    runtime = quickreduce_runtime
    communicator = runtime.make(min_size_mb=0)
    inp = cuda_tensor(torch.ones(16, dtype=torch.float16))
    assert communicator.should_quick_allreduce(inp)
    runtime.capturing = True
    assert not communicator.should_quick_allreduce(inp)
    with pytest.raises(RuntimeError, match="eager QuickReduce"):
        communicator.quick_all_reduce(inp)
    assert "reduce" not in _operations(runtime)


def test_outer_capture_context_covers_warmup_and_restores_eager_after_exception(
    quickreduce_runtime,
):
    runtime = quickreduce_runtime
    communicator = runtime.make(min_size_mb=0)
    inp = cuda_tensor(torch.ones(16, dtype=torch.float16))
    assert communicator.should_quick_allreduce(inp)
    with (
        pytest.raises(ValueError, match="capture setup aborted"),
        communicator.capture(),
    ):
        assert communicator.is_capturing
        assert not communicator.should_quick_allreduce(inp)
        with communicator.capture():
            assert not communicator.should_quick_allreduce(inp)
        assert communicator.is_capturing
        raise ValueError("capture setup aborted")
    assert not communicator.is_capturing
    assert communicator.should_quick_allreduce(inp)
    out = communicator.quick_all_reduce(inp)
    torch.testing.assert_close(out, inp * 2, atol=0, rtol=0)


def test_aliased_output_is_rejected_before_native_entry(quickreduce_runtime):
    runtime = quickreduce_runtime
    communicator = runtime.make(min_size_mb=0)
    inp = cuda_tensor(torch.ones(16, dtype=torch.float16))
    with pytest.raises(ValueError, match="must not overlap"):
        communicator.quick_all_reduce(inp, out=inp)
    assert "reduce" not in _operations(runtime)


@pytest.mark.parametrize(
    "local_disabled,library_failure,peer",
    [
        (False, False, (False, None)),
        (False, False, (True, 22901)),
        (True, False, (True, 22900)),
        (False, True, (True, 22900)),
    ],
)
def test_rccl_bootstrap_waits_for_common_library_availability(
    monkeypatch,
    local_disabled,
    library_failure,
    peer,
):
    from vllm.distributed.device_communicators import pynccl

    events = []

    class Library:
        def __init__(self, path):
            if library_failure:
                raise OSError("RCCL shared library unavailable")

        def ncclGetRawVersion(self):
            return 22900

        def ncclGetUniqueId(self):
            return pynccl.ncclUniqueId()

        def ncclGetVersion(self):
            return "2.29.0"

        def ncclCommInitRank(self, *args):
            events.append("bootstrap")
            raise AssertionError("a peer cannot enter RCCL initialization")

    def gather(output, readiness, group=None):
        events.append("agreement")
        output[:] = [readiness, peer]

    monkeypatch.setattr(pynccl, "NCCLLibrary", Library)
    monkeypatch.setattr(pynccl.envs, "VLLM_DISABLE_PYNCCL", local_disabled)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda group: dist.Backend.GLOO)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    communicator = pynccl.PyNcclCommunicator(
        object(),
        torch.device("cuda:0"),
        group_wide_init=True,
    )
    assert not communicator.available
    assert communicator.disabled
    assert events == ["agreement"]


_GLOO_CASES = (
    "ready",
    "rank_disabled",
    "abi",
    "configuration",
    "device_identity",
    "peer_atomics",
    "topology",
    "allocate",
    "export",
    "import",
)


def _exercise_startup_cases(rank, binary, group):
    for case in _GLOO_CASES:
        with pytest.MonkeyPatch.context() as monkeypatch:
            runtime = QuickReduceRuntime(
                monkeypatch,
                binary,
                rank=rank,
                real_group=group,
            )
            runtime.arch = "gfx1030"
            runtime.native.profile = qr.GFX1030_PROFILE
            if rank == 1:
                if case == "abi":
                    runtime.native.abi = 0
                elif case == "device_identity":
                    runtime.native.qr_device_identity = lambda device: "0000:01:00.0"
                elif case == "peer_atomics":
                    runtime.native.peer_atomics = False
                elif case == "topology":
                    runtime.xgmi = False
                elif case in ("allocate", "export", "import"):
                    runtime.native.failure = case
            communicator = runtime.make(
                quant_level="INT4" if case == "configuration" and rank == 1 else "FP",
                enabled=not (case == "rank_disabled" and rank == 1),
            )
            verdicts = [None, None]
            dist.all_gather_object(
                verdicts,
                (communicator.disabled, communicator.disabled_reason),
            )
            assert verdicts[0] == verdicts[1], (case, verdicts)
            assert communicator.disabled is (case != "ready"), (case, verdicts)
            runtime.close()
            assert not runtime.native.live, (case, runtime.native.calls)


def _gloo_startup_worker(rank, rendezvous, binary, results):
    try:
        dist.init_process_group(
            "gloo",
            init_method=f"file://{rendezvous}",
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=15),
        )
        _exercise_startup_cases(rank, binary, dist.group.WORLD)
        results.put((rank, None))
    except BaseException:
        results.put((rank, traceback.format_exc()))
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_asymmetric_startup_and_cleanup_with_two_real_gloo_ranks(tmp_path):
    """One rank's local decision must never leave its peer in another phase."""
    binary = tmp_path / "native.so"
    binary.write_bytes(b"same native binary on both ranks")
    context = mp.get_context("spawn")
    results = context.Queue()
    workers = [
        context.Process(
            target=_gloo_startup_worker,
            args=(rank, str(tmp_path / "gloo-store"), str(binary), results),
        )
        for rank in range(2)
    ]
    for worker in workers:
        worker.start()
    try:
        deadline = time.monotonic() + 60
        for worker in workers:
            worker.join(timeout=max(0, deadline - time.monotonic()))
        assert all(not worker.is_alive() for worker in workers), (
            "Gloo startup deadlocked"
        )
        messages = []
        for _ in workers:
            try:
                messages.append(results.get(timeout=5))
            except queue.Empty:
                pytest.fail(
                    f"Gloo worker produced no result: {[w.exitcode for w in workers]}"
                )
        assert all(error is None for _, error in messages), messages
        assert sorted(rank for rank, _ in messages) == [0, 1]
        assert all(worker.exitcode == 0 for worker in workers)
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
        for worker in workers:
            worker.join(timeout=5)
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=5)
        results.close()


def _pipe_encode(value):
    # Native handles are tiny CPU byte tensors. Convert their payload to plain
    # values so the test transport does not use PyTorch shared-memory services.
    if isinstance(value, torch.Tensor):
        return {"test_byte_tensor": value.tolist()}
    if isinstance(value, tuple):
        return tuple(_pipe_encode(item) for item in value)
    if isinstance(value, list):
        return [_pipe_encode(item) for item in value]
    return value


def _pipe_decode(value):
    if isinstance(value, dict) and set(value) == {"test_byte_tensor"}:
        return torch.tensor(value["test_byte_tensor"], dtype=torch.uint8)
    if isinstance(value, tuple):
        return tuple(_pipe_decode(item) for item in value)
    if isinstance(value, list):
        return [_pipe_decode(item) for item in value]
    return value


def _pipe_startup_worker(rank, binary, send, receive):
    def gather(output, value, group=None):
        send.send(("gather", _pipe_encode(value)))
        if not receive.poll(15):
            raise TimeoutError("control-plane peer did not reach the same phase")
        output[:] = _pipe_decode(receive.recv())

    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(dist, "get_rank", lambda group=None: rank)
            monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
            monkeypatch.setattr(
                dist, "get_backend", lambda group=None: dist.Backend.GLOO
            )
            monkeypatch.setattr(dist, "all_gather_object", gather)
            _exercise_startup_cases(rank, binary, object())
        send.send(("done", None))
    except BaseException:
        send.send(("done", traceback.format_exc()))
        raise
    finally:
        send.close()
        receive.close()


def test_asymmetric_startup_with_two_processes_and_pipe_transport(tmp_path):
    """Exercise independent rank state with a mocked control transport."""
    binary = tmp_path / "native.so"
    binary.write_bytes(b"same native binary on both ranks")
    context = mp.get_context("spawn")
    pipes = []
    workers = []
    for rank in range(2):
        parent_receive, child_send = context.Pipe(duplex=False)
        child_receive, parent_send = context.Pipe(duplex=False)
        worker = context.Process(
            target=_pipe_startup_worker,
            args=(rank, str(binary), child_send, child_receive),
        )
        worker.start()
        child_send.close()
        child_receive.close()
        workers.append(worker)
        pipes.append((parent_receive, parent_send))
    try:
        deadline = time.monotonic() + 60
        while True:
            messages = []
            for receive, _ in pipes:
                assert receive.poll(max(0, deadline - time.monotonic())), (
                    "rank did not reach the control-plane rendezvous"
                )
                messages.append(receive.recv())
            if any(kind == "done" for kind, _ in messages):
                assert messages == [("done", None), ("done", None)], messages
                break
            values = [value for _, value in messages]
            for _, send in pipes:
                send.send(values)
        for worker in workers:
            worker.join(timeout=5)
        assert [worker.exitcode for worker in workers] == [0, 0]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
        for worker in workers:
            worker.join(timeout=5)
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=5)
        for receive, send in pipes:
            receive.close()
            send.close()

@pytest.mark.parametrize("raw", ["0", "false", "no", "OFF", ""])
def test_gfx1030_explicit_false_never_loads_native(monkeypatch, quickreduce_runtime, raw):
    runtime = quickreduce_runtime
    runtime.arch = "gfx1030"
    monkeypatch.setenv("VLLM_ROCM_GFX1030_QUICK_REDUCE", raw)
    monkeypatch.setenv("ALU_FORCE_QUICK_REDUCE", "1")
    communicator = runtime.make(quant_level="FP")
    assert communicator.disabled
    assert "not explicitly enabled" in communicator.disabled_reason
    assert not runtime.native.calls


@pytest.mark.parametrize("regime", ["NONE", "INT4"])
def test_gfx1030_disallowed_regime_never_loads_native(monkeypatch, quickreduce_runtime, regime):
    runtime = quickreduce_runtime
    runtime.arch = "gfx1030"
    monkeypatch.setenv("VLLM_ROCM_GFX1030_QUICK_REDUCE", " true ")
    communicator = runtime.make(quant_level=regime)
    assert communicator.disabled
    assert "uncompressed FP16" in communicator.disabled_reason
    assert not runtime.native.calls
