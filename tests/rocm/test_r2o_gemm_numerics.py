# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Differential native gfx1030 GEMM / RMSNorm qualification.

References are calculated from unshuffled CPU inputs in FP64 (GEMM) or
FP32 (normalization). Native operators must actually execute; missing
symbols on a matching GPU fail rather than skip.
"""

import math

import pytest
import torch

import vllm._custom_ops as ops


@pytest.fixture(scope="module")
def device():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1030":
        pytest.skip("requires gfx1030")
    return torch.device("cuda:0")


@pytest.fixture(params=["gptq_gemm_rdna2", "gptq_gemm_rdna2_prefill"])
def gemm(device, request):
    assert torch.ops._rocm_C.rdna2_graph_output_abi() == 2
    return getattr(torch.ops._rocm_C, request.param)


def _pack_int4(values, axis):
    """Pack natural-order 4-bit integers, independent of the native shuffle."""
    values = values.movedim(axis, -1).contiguous().long()
    groups = values.reshape(*values.shape[:-1], -1, 8)
    shifts = torch.arange(0, 32, 4, dtype=torch.int64)
    return (groups << shifts).sum(-1).to(torch.int32).movedim(-1, axis).contiguous()


def _native_gptq(gemm, device, a, q, z, scales, v2):
    packed = _pack_int4(q, 0).to(device)
    ops.gptq_shuffle(packed, 4)
    return gemm(
        a.to(device), packed, _pack_int4(z, 1).to(device),
        scales.to(device), torch.empty(0, dtype=torch.int32, device=device), v2,
    )


def _reference_gptq(a, q, z, scales, group_size, v2):
    # The kernel uses FP16 dequantized weights as dot operands. Compute
    # their exact real dequantization, round once, then accumulate in FP64.
    group = torch.arange(a.shape[-1]) // group_size
    weight = (
        (q.double() - z[group].double() - (0 if v2 else 1))
        * scales[group].double()
    ).half()
    return (a.double() @ weight.double()).half()


@pytest.mark.parametrize("v2", [False, True])
@pytest.mark.parametrize("shape", [
    (1, 32, 8, 32),
    (3, 96, 24, 96),
    (7, 288, 72, 32),
    (15, 512, 136, 128),
    (23, 1024, 256, 64),
    (25, 4160, 512, 32),
    (33, 4352, 264, 128),
    (127, 1024, 520, 64),
])
def test_gptq_differential(device, gemm, shape, v2):
    m, k, n, gs = shape
    rng = torch.Generator().manual_seed(23 + m)
    a = (torch.randn((m, k), generator=rng) * 0.3).half()
    q = torch.randint(0, 16, (k, n), generator=rng)
    z = torch.randint(0, 16, (k // gs, n), generator=rng)
    scales = (torch.rand((k // gs, n), generator=rng) * 0.05 + 0.001).half()
    # Per-column/group zeros and weights vary; all 8 nibble positions are
    # exercised by the natural-order pack + production shuffle.
    expected = _reference_gptq(a, q, z, scales, gs, v2)
    for _ in range(2):
        actual = _native_gptq(gemm, device, a, q, z, scales, v2).cpu()
        assert actual.dtype == torch.float16
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.003)


@pytest.mark.parametrize("v2", [False, True])
def test_gptq_high_nibble_scale_cancellation(device, gemm, v2):
    # Normal FP16 scale whose /16 value is not representable in FP16.
    # q == zero: every dequantized weight must be exactly zero.
    scale = 2**-14 + 2**-24
    a = torch.eye(32, dtype=torch.float16)
    q = torch.full((32, 8), 2, dtype=torch.int32)
    z = torch.full((1, 8), 2 if v2 else 1, dtype=torch.int32)
    scales = torch.full((1, 8), scale, dtype=torch.float16)
    actual = _native_gptq(gemm, device, a, q, z, scales, v2).cpu()
    torch.testing.assert_close(actual, torch.zeros_like(actual), atol=0, rtol=0)


def test_gptq_split_k_intermediate_overflow(device, gemm):
    # Individual split-K partials exceed 65504 but their exact sum is small.
    # FP16 partial accumulation produces inf/NaN before cancellation.
    k, n = 4096, 16
    a = torch.full((2, k), 4096, dtype=torch.float16)
    a[:, k // 2:] = -4096
    a[1, -1] = -4080
    q = torch.full((k, n), 3, dtype=torch.int32)
    z = torch.ones((k // 128, n), dtype=torch.int32)
    scales = torch.ones((k // 128, n), dtype=torch.float16)
    expected = _reference_gptq(a, q, z, scales, 128, False)
    assert expected[0, 0] == 0 and expected[1, 0] == 16
    for _ in range(3):
        actual = _native_gptq(gemm, device, a, q, z, scales, False).cpu()
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(2, 128, 64), (5, 1000, 129),
                                  (12, 4096, 256), (23, 2048, 128),
                                  (25, 4352, 256)])
@pytest.mark.parametrize("biased", [False, True])
def test_wave32_skinny_gemm_differential(device, dtype, shape, biased):
    m, k, n = shape
    rng = torch.Generator().manual_seed(81 + m)
    a = torch.randn((m, k), generator=rng).to(dtype)
    w = (torch.randn((n, k), generator=rng) / math.sqrt(k)).to(dtype)
    bias = torch.randn(n, generator=rng).to(dtype) if biased else None
    ref = a.double() @ w.double().T
    if bias is not None:
        ref += bias.double()
    ref = ref.to(dtype)
    actual = ops.wvSplitK(
        w.to(device), a.to(device),
        torch.cuda.get_device_properties(device).multi_processor_count,
        None if bias is None else bias.to(device),
    ).cpu()
    assert torch.isfinite(actual).all()
    tol = 0.012 if dtype == torch.bfloat16 else 0.003
    torch.testing.assert_close(actual, ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("shape", [(1, 31), (3, 256), (7, 257), (23, 4096)])
@pytest.mark.parametrize("magnitude", [0.001, 1.0, 1000.0])
def test_gemma_norm_differential(device, fused, shape, magnitude):
    rng = torch.Generator().manual_seed(77 + shape[1])
    x = (torch.randn(shape, generator=rng) * magnitude).half()
    residual = (torch.randn(shape, generator=rng) * magnitude).half()
    w = torch.randn(shape[1], generator=rng).half()
    eps = 1e-6
    summed = x.float() + residual.float() if fused else x.float()
    ref = (summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + eps)
           * (1.0 + w.float())).half()
    x_gpu, r_gpu, w_gpu = x.to(device), residual.to(device), w.to(device)
    if fused:
        torch.ops._rocm_C.fused_add_gemma_rms_norm(x_gpu, r_gpu, w_gpu, eps)
        actual = x_gpu.cpu()
        torch.testing.assert_close(r_gpu.cpu(), summed.half(), atol=0, rtol=0)
    else:
        out = torch.empty_like(x_gpu)
        torch.ops._rocm_C.gemma_rms_norm(out, x_gpu, w_gpu, eps)
        actual = out.cpu()
        torch.testing.assert_close(x_gpu.cpu(), x, atol=0, rtol=0)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, ref, atol=0.002, rtol=0.001)


def test_gemma_residual_rounding_and_overflow(device):
    # Residual storage may round or overflow, but normalization uses the
    # FP32 sum exactly as the upstream IR native implementation does.
    x = torch.tensor([[1.0, 32768.0, 65504.0, -65504.0]], dtype=torch.float16)
    r = torch.tensor([[0.0007, 1.0, 65504.0, -65504.0]], dtype=torch.float16)
    w = torch.zeros(4, dtype=torch.float16)
    summed = x.float() + r.float()
    ref = (summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-6)).half()
    x_gpu, r_gpu = x.to(device), r.to(device)
    torch.ops._rocm_C.fused_add_gemma_rms_norm(x_gpu, r_gpu, w.to(device), 1e-6)
    assert torch.isfinite(x_gpu).all()
    torch.testing.assert_close(x_gpu.cpu(), ref, atol=0.001, rtol=0.001)
    torch.testing.assert_close(r_gpu.cpu(), summed.half(), atol=0, rtol=0)
