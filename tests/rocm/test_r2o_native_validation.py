# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""R2O native boundary regression tests.

Run on a gfx1030 host with the R2O ROCm extension built and installed:
    python -m pytest -q tests/rocm/test_r2o_native_validation.py
These tests deliberately call the raw native operators, bypassing dispatch
eligibility checks, so malformed tensors must be rejected at the C++ boundary.
"""
import os
import subprocess
import sys

import pytest
import torch

import vllm._custom_ops  # noqa: F401 -- registers the native extensions


@pytest.fixture(scope="module")
def device():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("R2O native tests require ROCm")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx1030":
        pytest.skip("R2O native tests require gfx1030")
    return torch.device("cuda:0")


@pytest.fixture(params=["gptq_gemm_rdna2", "gptq_gemm_rdna2_prefill"])
def gemm(device, request):
    # Missing ops on a supported host are a qualification failure, not a skip.
    return getattr(torch.ops._rocm_C, request.param)


def _gptq_inputs(device, m=2, k=128, n=64, groups=2):
    a = torch.ones((m, k), dtype=torch.float16, device=device)
    q = torch.full((k // 8, n), 0x33333333, dtype=torch.int32, device=device)
    z = torch.full((groups, n // 8), 0x11111111, dtype=torch.int32, device=device)
    s = torch.ones((groups, n), dtype=torch.float16, device=device)
    idx = torch.empty(0, dtype=torch.int32, device=device)
    return a, q, z, s, idx


@pytest.mark.parametrize(
    "case,match",
    [
        ("zero_groups", "group count"),
        ("bad_groups", "group count"),
        ("small_group", "group_size"),
        ("unaligned_group", "group_size"),
        ("k_tail", "K must"),
        ("n_tail", "N must"),
        ("weight_rows", "inconsistent"),
        ("zeros_width", "inconsistent"),
        ("scales_width", "inconsistent"),
        ("scales_rows", "inconsistent"),
        ("zeros_rank", "must be 2D"),
        ("weight_dtype", "int32"),
        ("zeros_dtype", "int32"),
        ("scales_dtype", "fp16"),
        ("activation_dtype", "fp16"),
        ("weight_stride", "contiguous"),
        ("zeros_stride", "contiguous"),
        ("scales_stride", "contiguous"),
        ("weight_alignment", "16-byte aligned"),
        ("act_order", "nonempty g_idx"),
        ("cpu_weight", "CUDA/HIP"),
    ],
)
def test_gptq_invalid_inputs(device, gemm, case, match):
    a, q, z, s, idx = _gptq_inputs(device)
    if case == "zero_groups":
        z, s = z[:0], s[:0]
    elif case == "bad_groups":
        a, q, z, s, idx = _gptq_inputs(device, groups=3)
    elif case == "small_group":
        a, q, z, s, idx = _gptq_inputs(device, groups=8)
    elif case == "unaligned_group":
        a, q, z, s, idx = _gptq_inputs(device, k=96, groups=2)
    elif case == "k_tail":
        a, q, z, s, idx = _gptq_inputs(device, k=136)
    elif case == "n_tail":
        a, q, z, s, idx = _gptq_inputs(device, n=60)
    elif case == "weight_rows":
        q = q[:-1]
    elif case == "zeros_width":
        z = z[:, :-1].contiguous()
    elif case == "scales_width":
        s = s[:, :-1].contiguous()
    elif case == "scales_rows":
        s = s[:-1]
    elif case == "zeros_rank":
        z = z.flatten()
    elif case == "weight_dtype":
        q = q.to(torch.float32)
    elif case == "zeros_dtype":
        z = z.to(torch.float32)
    elif case == "scales_dtype":
        s = s.float()
    elif case == "activation_dtype":
        a = a.float()
    elif case == "weight_stride":
        q = q.t().contiguous().t()
    elif case == "zeros_stride":
        z = z.t().contiguous().t()
    elif case == "scales_stride":
        s = s.t().contiguous().t()
    elif case == "weight_alignment":
        q = torch.empty(q.numel() + 1, dtype=q.dtype, device=device)[1:].view(q.shape)
    elif case == "act_order":
        idx = torch.full((128,), 9999, dtype=torch.int32, device=device)
    elif case == "cpu_weight":
        q = q.cpu()
    with pytest.raises(RuntimeError, match=match):
        gemm(a, q, z, s, idx, False)


def test_gptq_cross_device(device, gemm):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs")
    a, q, z, s, idx = _gptq_inputs(device)
    with pytest.raises(RuntimeError, match="same device"):
        gemm(a, q.to("cuda:1"), z, s, idx, False)


@pytest.mark.parametrize("layout", ["contiguous", "transposed", "offset"])
def test_gptq_valid_and_strided(device, gemm, layout):
    a, q, z, s, idx = _gptq_inputs(device)
    if layout == "transposed":
        a = a.t().contiguous().t()
    elif layout == "offset":
        a = torch.ones(a.numel() + 1, dtype=a.dtype, device=device)[1:].view(a.shape)
    # GPTQv1: stored zero 1 means actual zero 2, packed weight 3 -> weight 1.
    out = gemm(a, q, z, s, idx, False)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out, torch.full_like(out, 128), rtol=0, atol=0)


def test_gptq_empty_rows(device, gemm):
    a, q, z, s, idx = _gptq_inputs(device, m=0)
    assert gemm(a, q, z, s, idx, False).shape == (0, 64)


@pytest.mark.parametrize(
    "override,value,match",
    [
        ("FORCE_SPLIT_K", "3", "split_k must divide K"),
        ("FORCE_SPLIT_K", "256", "split_k must divide K"),
        ("FORCE_SPLIT_K", "bad", "invalid integer override"),
        ("FORCE_SPLIT_K", "999999999999999999999999", "invalid integer override"),
        ("FORCE_CONFIG", "2", "unsupported forced config ID"),
        ("FORCE_CONFIG", "1oops", "invalid integer override"),
    ],
)
def test_prefill_rejects_unsafe_debug_override(device, override, value, match):
    # Debug overrides are cached per process by the native launcher.
    code = """
import sys
import torch
import vllm._custom_ops
a = torch.ones((2, 128), device="cuda", dtype=torch.float16)
q = torch.zeros((16, 64), device="cuda", dtype=torch.int32)
z = torch.zeros((2, 8), device="cuda", dtype=torch.int32)
s = torch.ones((2, 64), device="cuda", dtype=torch.float16)
idx = torch.empty(0, device="cuda", dtype=torch.int32)
try:
    torch.ops._rocm_C.gptq_gemm_rdna2_prefill(a, q, z, s, idx, False)
except RuntimeError as exc:
    if sys.argv[1] not in str(exc):
        raise
else:
    raise AssertionError("unsafe prefill override was accepted")
"""
    env = os.environ.copy()
    env.pop("VLLM_RDNA2_PREFILL_FORCE_CONFIG", None)
    env.pop("VLLM_RDNA2_PREFILL_FORCE_SPLIT_K", None)
    env[f"VLLM_RDNA2_PREFILL_{override}"] = value
    proc = subprocess.run(
        [sys.executable, "-c", code, match], env=env, capture_output=True,
        text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("case,match", [
    ("alias", "memory location|overlap"),
    ("weight_alias", "memory location|overlap"),
    ("epsilon_nan", "epsilon"),
    ("epsilon_negative", "epsilon"),
    ("zero_hidden", "dimensions"),
    ("bad_shape", "shape"),
    ("bad_dtype", "fp16"),
])
def test_gemma_invalid_inputs(device, fused, case, match):
    x = torch.ones((2, 64), dtype=torch.float16, device=device)
    other = torch.empty_like(x)
    w = torch.zeros(64, dtype=x.dtype, device=device)
    eps = 1e-6
    if case == "alias":
        other = x
    elif case == "weight_alias":
        w = other[0]
    elif case == "epsilon_nan":
        eps = float("nan")
    elif case == "epsilon_negative":
        eps = -1.0
    elif case == "zero_hidden":
        x, other, w = x[:, :0], other[:, :0], w[:0]
    elif case == "bad_shape":
        other = other[:1]
    elif case == "bad_dtype":
        w = w.float()
    with pytest.raises(RuntimeError, match=match):
        if fused:
            torch.ops._rocm_C.fused_add_gemma_rms_norm(x, other, w, eps)
        else:
            torch.ops._rocm_C.gemma_rms_norm(other, x, w, eps)


@pytest.mark.parametrize("fused", [False, True])
def test_gemma_valid_and_empty(device, fused):
    for m in (0, 2):
        x = torch.ones((m, 64), dtype=torch.float16, device=device)
        other = torch.ones_like(x)
        w = torch.zeros(64, dtype=x.dtype, device=device)
        if fused:
            torch.ops._rocm_C.fused_add_gemma_rms_norm(x, other, w, 1e-6)
            result = x
            torch.testing.assert_close(other, torch.full_like(other, 2))
        else:
            torch.ops._rocm_C.gemma_rms_norm(other, x, w, 1e-6)
            result = other
        torch.cuda.synchronize(device)
        torch.testing.assert_close(result, torch.ones_like(result))


@pytest.mark.parametrize("case,match", [
    ("mismatched_k", "matching 2D"),
    ("zero_cu", "CU count"),
    ("too_many_rows", "outside 1..25"),
    ("unaligned", "unaligned"),
    ("bad_stride", "layout"),
    ("truncated_padding", "backing storage"),
    ("bad_bias", "bias"),
])
def test_wvsplitk_invalid_inputs(device, case, match):
    a = torch.ones((64, 128), dtype=torch.float16, device=device)
    b = torch.ones((2, 128), dtype=a.dtype, device=device)
    bias, cu = None, 4
    if case == "mismatched_k":
        b = b[:, :64].contiguous()
    elif case == "zero_cu":
        cu = 0
    elif case == "too_many_rows":
        b = torch.ones((26, 128), dtype=a.dtype, device=device)
    elif case == "unaligned":
        b = torch.ones(257, dtype=a.dtype, device=device)[1:].view(2, 128)
    elif case == "bad_stride":
        b = b.t().contiguous().t()
    elif case == "truncated_padding":
        b = torch.ones(264, dtype=a.dtype, device=device).as_strided((2, 128), (136, 1))
    elif case == "bad_bias":
        bias = torch.ones(8, dtype=a.dtype, device=device)
    with pytest.raises(RuntimeError, match=match):
        torch.ops._rocm_C.wvSplitK(a, b, bias, cu)


@pytest.mark.parametrize("rows", [2, 5, 12, 23, 25])
def test_wvsplitk_valid(device, rows):
    a = torch.ones((64, 128), dtype=torch.float16, device=device)
    b = torch.ones((rows, 128), dtype=a.dtype, device=device)
    out = torch.ops._rocm_C.wvSplitK(a, b, None, 4)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out, torch.full((rows, 64), 128, dtype=a.dtype, device=device))

@pytest.mark.parametrize("fused", [False, True])
def test_gemma_cross_device(device, fused):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs")
    x = torch.ones((2, 64), dtype=torch.float16, device=device)
    other = torch.empty_like(x)
    w = torch.zeros(64, dtype=x.dtype, device="cuda:1")
    with pytest.raises(RuntimeError, match="same device"):
        if fused:
            torch.ops._rocm_C.fused_add_gemma_rms_norm(x, other, w, 1e-6)
        else:
            torch.ops._rocm_C.gemma_rms_norm(other, x, w, 1e-6)


def test_wvsplitk_cross_device(device):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs")
    a = torch.ones((64, 128), dtype=torch.float16, device=device)
    b = torch.ones((2, 128), dtype=a.dtype, device="cuda:1")
    with pytest.raises(RuntimeError, match="same CUDA/HIP device"):
        torch.ops._rocm_C.wvSplitK(a, b, None, 4)


@pytest.mark.parametrize("case,match", [
    ("mismatched_k", "matching 2D"),
    ("zero_k", "invalid shape"),
    ("k_tail", "invalid shape"),
    ("m_tail", "invalid shape"),
    ("batch", "invalid shape"),
    ("tile", "invalid shape"),
    ("large_k", "invalid shape"),
    ("weight_alignment", "unaligned"),
    ("activation_alignment", "unaligned"),
    ("noncontiguous", "unaligned"),
    ("dtype", "matching fp16/bf16"),
    ("cpu", "same CUDA/HIP device"),
])
def test_llmm1_raw_boundary(device, case, match):
    a = torch.ones((64, 128), dtype=torch.float16, device=device)
    b = torch.ones((1, 128), dtype=a.dtype, device=device)
    tile = 4
    if case == "mismatched_k":
        b = b[:, :64].contiguous()
    elif case == "zero_k":
        a, b = a[:, :0], b[:, :0]
    elif case == "k_tail":
        a, b = a[:, :127].contiguous(), b[:, :127].contiguous()
    elif case == "m_tail":
        a = a[:63]
    elif case == "batch":
        b = b.expand(2, 128).contiguous()
    elif case == "tile":
        tile = 3
    elif case == "large_k":
        a = torch.ones((64, 8200), dtype=a.dtype, device=device)
        b = torch.ones((1, 8200), dtype=a.dtype, device=device)
    elif case == "weight_alignment":
        a = torch.ones(a.numel()+1, dtype=a.dtype, device=device)[1:].view_as(a)
    elif case == "activation_alignment":
        b = torch.ones(b.numel()+1, dtype=b.dtype, device=device)[1:].view_as(b)
    elif case == "noncontiguous":
        a = a.t().contiguous().t()
    elif case == "dtype":
        b = b.float()
    elif case == "cpu":
        a = a.cpu()
    with pytest.raises(RuntimeError, match=match):
        torch.ops._rocm_C.LLMM1(a, b, tile)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("k,tile", [(8, 2), (128, 16), (8192, 4)])
def test_llmm1_raw_boundary_known_answer(device, dtype, k, tile):
    a = torch.ones((32, k), dtype=dtype, device=device)
    b = torch.ones((1, k), dtype=dtype, device=device)
    out = torch.ops._rocm_C.LLMM1(a, b, tile)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out, torch.full_like(out, k), atol=0, rtol=0)


def test_wvsplitkrc_raw_rejects_rdna2_before_launch(device):
    a = torch.ones((16, 1024), dtype=torch.float16, device=device)
    b = torch.ones((32, 1024), dtype=a.dtype, device=device)
    with pytest.raises(RuntimeError, match="only gfx950"):
        torch.ops._rocm_C.wvSplitKrc(a, b, None, 4)
