# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qualification for independent GPTQ output ownership on gfx1030."""
import gc
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch

import vllm._custom_ops  # noqa: F401 -- load native operators


@pytest.fixture(scope="module")
def device():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx1030":
        pytest.skip("requires gfx1030")
    assert torch.ops._rocm_C.rdna2_graph_output_abi() == 2
    return torch.device("cuda:0")


@pytest.fixture(params=["gptq_gemm_rdna2", "gptq_gemm_rdna2_prefill"])
def gemm(device, request):
    return getattr(torch.ops._rocm_C, request.param)


def _inputs(device, m=2, n=64, k=128, value=1):
    x = torch.full((m, k), value, device=device, dtype=torch.float16)
    q = torch.full((k // 8, n), 0x33333333, device=device, dtype=torch.int32)
    z = torch.full((2, n // 8), 0x11111111, device=device, dtype=torch.int32)
    scales = torch.ones((2, n), device=device, dtype=torch.float16)
    idx = torch.empty(0, device=device, dtype=torch.int32)
    return x, q, z, scales, idx


def _check(out, expected):
    torch.testing.assert_close(
        out, torch.full_like(out, expected), rtol=0, atol=0
    )


@pytest.mark.parametrize("second_shape", [(2, 64), (3, 128), (1, 32)])
def test_live_outputs_do_not_alias(device, gemm, second_shape):
    first = gemm(*_inputs(device), False)
    m, n = second_shape
    second = gemm(*_inputs(device, m=m, n=n, value=2), False)
    torch.cuda.synchronize(device)
    assert first.data_ptr() != second.data_ptr()
    _check(first, 128)
    _check(second, 256)
    second.add_(1)
    _check(first, 128)


def test_concurrent_streams_and_host_threads(device, gemm):
    # Each thread owns its inputs, output and HIP stream. No cross-stream
    # input hazards or implicit reliance on the current/default stream.
    ready = Barrier(2, timeout=30)

    def run(value):
        with torch.cuda.device(device):
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream):
                inputs = _inputs(device, m=32, value=value)
                ready.wait()
                out = gemm(*inputs, False)
            stream.synchronize()
            return out

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(run, (1, 2)))
    assert first.data_ptr() != second.data_ptr()
    _check(first, 128)
    _check(second, 256)


def test_two_devices_keep_independent_outputs(device, gemm):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs")
    second_device = torch.device("cuda:1")
    if torch.cuda.get_device_properties(1).gcnArchName.split(":")[0] != "gfx1030":
        pytest.skip("requires two gfx1030 GPUs")
    with torch.cuda.device(device):
        first = gemm(*_inputs(device), False)
    # Deliberately leave cuda:0 current while dispatching cuda:1 tensors.
    with torch.cuda.device(device):
        second = gemm(*_inputs(second_device, value=2), False)
    torch.cuda.synchronize(device)
    torch.cuda.synchronize(second_device)
    assert first.device == device
    assert second.device == second_device
    _check(first, 128)
    _check(second, 256)


def _capture(gemm, inputs, pool=None):
    device = inputs[0].device
    # Warm up on a side stream before capture, then join it.
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        warm = gemm(*inputs, False)
    torch.cuda.current_stream(device).wait_stream(stream)
    del warm
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool, stream=stream):
        out = gemm(*inputs, False)
    return graph, out


def test_graph_two_live_outputs(device, gemm):
    inputs = _inputs(device)
    x = inputs[0]
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        warm = gemm(*inputs, False)
    torch.cuda.current_stream(device).wait_stream(stream)
    del warm
    with torch.cuda.graph(graph, stream=stream):
        first = gemm(*inputs, False)
        second = gemm(x * 2, *inputs[1:], False)
    for value in (1, 3, 2):
        x.fill_(value)
        graph.replay()
        torch.cuda.synchronize(device)
        assert first.data_ptr() != second.data_ptr()
        _check(first, 128 * value)
        _check(second, 256 * value)


@pytest.mark.parametrize("shared_pool", [False, True])
def test_graph_replay_after_mixed_eager_work(device, gemm, shared_pool):
    # Match the historical full-decode / eager-prefill alternation. Graphs
    # sharing a pool are replayed serially in their capture order.
    inputs_a = _inputs(device, m=2)
    inputs_b = _inputs(device, m=5)
    pool = torch.cuda.graph_pool_handle() if shared_pool else None
    graph_a, out_a = _capture(gemm, inputs_a, pool)
    graph_b, out_b = _capture(gemm, inputs_b, pool)
    for value in (1, 2, 3, 1):
        inputs_a[0].fill_(value)
        graph_a.replay()
        torch.cuda.synchronize(device)
        _check(out_a, 128 * value)
        # Eager allocations both smaller than and much larger than capture.
        small = gemm(*_inputs(device, m=1, value=4), False)
        large = gemm(*_inputs(device, m=2048, n=128, value=2), False)
        torch.cuda.synchronize(device)
        _check(small, 512)
        _check(large, 256)
        _check(out_a, 128 * value)
        inputs_b[0].fill_(value + 1)
        graph_b.replay()
        torch.cuda.synchronize(device)
        _check(out_b, 128 * (value + 1))


def test_concurrent_replay_separate_pools(device, gemm):
    inputs_a = _inputs(device, m=5, value=1)
    inputs_b = _inputs(device, m=5, value=2)
    graph_a, out_a = _capture(gemm, inputs_a)
    graph_b, out_b = _capture(gemm, inputs_b)
    streams = [torch.cuda.Stream(device=device) for _ in range(2)]
    for value in (1, 2, 3):
        inputs_a[0].fill_(value)
        inputs_b[0].fill_(value + 1)
        for stream, graph in zip(streams, (graph_a, graph_b)):
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                graph.replay()
        torch.cuda.synchronize(device)
        assert out_a.data_ptr() != out_b.data_ptr()
        _check(out_a, 128 * value)
        _check(out_b, 128 * (value + 1))


def test_repeated_eager_allocations_are_released(device, gemm):
    # Warm up before measuring. memory_allocated measures live tensors, not
    # normal allocator reservations; the old immortal slots would grow it.
    warm = gemm(*_inputs(device), False)
    del warm
    torch.cuda.synchronize(device)
    gc.collect()
    baseline = torch.cuda.memory_allocated(device)
    for m in (128, 256, 512, 1024, 2048, 3072, 4096):
        out = gemm(*_inputs(device, m=m, n=512), False)
        torch.cuda.synchronize(device)
        _check(out, 128)
        del out
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated(device) <= baseline + 1024 * 1024


def test_graph_pool_released_and_recaptured(device, gemm):
    inputs = _inputs(device, m=256, n=1024)
    warm = gemm(*inputs, False)
    del warm
    torch.cuda.synchronize(device)
    gc.collect()
    baseline = torch.cuda.memory_allocated(device)
    for value in (1, 2, 3):
        graph, out = _capture(gemm, inputs)
        inputs[0].fill_(value)
        graph.replay()
        torch.cuda.synchronize(device)
        _check(out, 128 * value)
        del graph, out
        gc.collect()
        torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated(device) <= baseline + 1024 * 1024


def test_capture_exception_does_not_poison_later_calls(device, gemm):
    inputs = _inputs(device)
    warm = gemm(*inputs, False)
    del warm
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(ValueError, match="intentional capture abort"):
        with torch.cuda.graph(graph):
            out = gemm(*inputs, False)
            raise ValueError("intentional capture abort")
    del graph, out
    torch.cuda.synchronize(device)
    _check(gemm(*inputs, False), 128)
    graph, out = _capture(gemm, inputs)
    inputs[0].fill_(2)
    graph.replay()
    torch.cuda.synchronize(device)
    _check(out, 256)


def test_legacy_hooks_cannot_change_output_ownership(device, gemm):
    ops = torch.ops._rocm_C
    ops.rdna2_set_graph_capturing(True)
    try:
        first = gemm(*_inputs(device), False)
        ops.rdna2_freeze_capture_persist()
        second = gemm(*_inputs(device, value=2), False)
        torch.cuda.synchronize(device)
        assert first.data_ptr() != second.data_ptr()
        _check(first, 128)
        _check(second, 256)
    finally:
        ops.rdna2_set_graph_capturing(False)


@pytest.mark.parametrize(
    "mode,encoder,enforce_eager,opt_in,expected",
    [
        ("NONE", False, False, False, True),
        ("NONE", True, False, False, False),
        ("FULL", False, False, False, False),
        ("FULL_DECODE_ONLY", False, False, False, False),
        ("PIECEWISE", False, False, False, False),
        ("FULL_AND_PIECEWISE", False, False, False, False),
        ("FULL", False, True, False, True),
        ("FULL", False, False, True, True),
        (None, False, False, False, False),
    ],
)
def test_managed_graph_policy(mode, encoder, enforce_eager, opt_in, expected):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.model_executor.kernels.linear.mixed_precision.rdna2_w4a16 import (
        _native_graph_policy,
    )

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=enforce_eager),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode[mode] if mode is not None else None,
            cudagraph_mm_encoder=encoder,
        ),
    )
    allowed, reason = _native_graph_policy(cfg, opt_in)
    assert allowed is expected
    assert (reason is None) is expected


def test_managed_graph_policy_without_config():
    from vllm.model_executor.kernels.linear.mixed_precision.rdna2_w4a16 import (
        _native_graph_policy,
    )

    assert _native_graph_policy(None, False)[0] is False
    assert _native_graph_policy(None, True) == (True, None)
