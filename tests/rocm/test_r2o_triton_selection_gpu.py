# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in, real gfx1030 qualification of Correction 8.

Set R2O_TEST_TRITON_SELECTION=1 and VLLM_TRITON_FORCE_FIRST_CONFIG=1
before launching pytest in the pinned AMD Triton environment.
"""

import os

import pytest
import torch


@pytest.fixture(scope="module")
def device():
    if os.environ.get("R2O_TEST_TRITON_SELECTION") != "1":
        pytest.skip("set R2O_TEST_TRITON_SELECTION=1 to qualify Correction 8")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.fail("requested qualification requires ROCm GPU")
    dev = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_properties(dev).gcnArchName.split(":")[0] != "gfx1030":
        pytest.fail("requested qualification requires gfx1030")
    from vllm import envs
    from vllm.triton_utils.force_first_config import _supported_triton

    assert _supported_triton(), "qualification requires pinned AMD Triton"
    assert envs.VLLM_TRITON_FORCE_FIRST_CONFIG, "set first-config before imports"
    assert not envs.VLLM_BATCH_INVARIANT
    return dev


def _selectors():
    from importlib import import_module

    from vllm.triton_utils.force_first_config import _GDN_WINNERS, _Selector

    selectors = []
    for mod, name in _GDN_WINNERS:
        module = import_module("vllm.third_party.flash_linear_attention.ops." + mod)
        # The outer wrapper is Triton Heuristics; the annotated Autotuner is
        # its underlying fn. Ensure the real optimized route is installed.
        kernel = getattr(module, name)
        selector = getattr(kernel.fn.run, "__self__", None)
        assert isinstance(selector, _Selector), (mod, name)
        selectors.append(selector)
    return selectors


def _reference(q, k, v, g, beta, h0, lengths):
    q, k, v, g, beta = [t.cpu().double()[0] for t in (q, k, v, g, beta)]
    states, outputs = [], []
    offset = 0
    for i, length in enumerate(lengths):
        h = h0[i].cpu().double().clone()
        for t in range(offset, offset + length):
            h = h * g[t].exp()[:, None, None]
            delta = (v[t] - torch.einsum("hvk,hk->hv", h, k[t])) * beta[t, :, None]
            h = h + delta[:, :, None] * k[t, :, None, :]
            outputs.append(torch.einsum("hvk,hk->hv", h, q[t]) * q.shape[-1] ** -0.5)
        states.append(h)
        offset += length
    return torch.stack(outputs).unsqueeze(0), torch.stack(states)


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
@torch.inference_mode()
def test_all_six_real_kernels_match_stock_and_recurrence(device, monkeypatch, static, dtype, packed):
    from vllm import envs
    from vllm.third_party.flash_linear_attention.ops.chunk import chunk_gated_delta_rule

    selectors = _selectors()
    lengths = [31, 65] if packed else [96]
    rng = torch.Generator().manual_seed(82)
    shape = (1, sum(lengths), 4, 128)
    q, k = [
        torch.nn.functional.normalize(torch.randn(shape, generator=rng), dim=-1).to(dtype).to(device)
        for _ in range(2)
    ]
    v = (torch.randn(shape, generator=rng) * 0.1).to(dtype).to(device)
    g = (-torch.rand(shape[:-1], generator=rng) * 0.1).to(device)
    beta = torch.rand(shape[:-1], generator=rng).to(dtype).to(device)
    h0 = (torch.randn((len(lengths), 4, 128, 128), generator=rng) * 0.01).to(device)
    cu = (torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32).to(device)
          if packed else None)
    reference = _reference(q, k, v, g, beta, h0, lengths)

    def invoke():
        return chunk_gated_delta_rule(
            q, k, v, g, beta, initial_state=h0.clone(),
            output_final_state=True, cu_seqlens=cu,
        )

    # Keep the external ALU path out of the qualification.
    monkeypatch.setattr(envs, "VLLM_ROCM_GFX1030_GDN_PREFILL_ALU", False)
    monkeypatch.setattr(envs, "VLLM_TRITON_FORCE_FIRST_CONFIG", False)
    stock = invoke()
    for selector in selectors:
        selector.cache.clear()
    monkeypatch.setattr(envs, "VLLM_TRITON_FORCE_FIRST_CONFIG", True)
    monkeypatch.setattr(envs, "VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS", static)
    actual = invoke()
    torch.cuda.synchronize(device)
    for selector in selectors:
        assert selector.cache, f"optimized route not exercised: {selector.identity}"
        print(selector.identity, selector.tuner.best_config)
    for got, baseline, ref in zip(actual, stock, reference):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, baseline, atol=0.005, rtol=0.02)
        torch.testing.assert_close(got.cpu().double(), ref, atol=0.01, rtol=0.03)


@torch.inference_mode()
def test_warm_cumsum_graph_replay(device, monkeypatch):
    from vllm import envs
    from vllm.third_party.flash_linear_attention.ops.cumsum import chunk_local_cumsum_scalar_kernel

    selector = _selectors()[0]
    selector.cache.clear()
    monkeypatch.setattr(envs, "VLLM_TRITON_FORCE_FIRST_CONFIG", True)
    monkeypatch.setattr(envs, "VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS", True)
    x = torch.arange(128, dtype=torch.float32, device=device).reshape(1, 64, 2)
    out = torch.empty_like(x)

    def invoke():
        chunk_local_cumsum_scalar_kernel[(1, 2)](
            x, out, None, None, T=64, B=1, H=2, BT=64,
            HEAD_FIRST=False, REVERSE=False,
        )

    # Warm the same tensor identities and exact specialization on a side
    # stream, then capture only the single real launch.
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        invoke()
    torch.cuda.current_stream(device).wait_stream(stream)
    assert selector.cache
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        invoke()
    for _ in range(3):
        x.add_(1)
        graph.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out, x.cumsum(1), atol=0.001, rtol=0)
