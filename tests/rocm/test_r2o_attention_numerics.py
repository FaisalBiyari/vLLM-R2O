# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1030 attention references; enable companion tests with R2O_TEST_ALU=1."""

import math
import os
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def device():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1030":
        pytest.skip("requires gfx1030")
    return torch.device("cuda:0")


def _batch(lengths, q_lengths, hkv, gqa, dim, dtype, page):
    rng = torch.Generator().manual_seed(2026)
    counts = [(length + page - 1) // page for length in lengths]
    pages = sum(counts)
    ids = torch.randperm(pages, generator=rng)
    table = torch.zeros((len(lengths), max(counts)), dtype=torch.int32)
    # NaN tail padding makes accidentally consumed unwritten KV observable.
    kc = torch.full((pages, page, hkv, dim), float("nan"), dtype=dtype)
    vc = torch.full_like(kc, float("nan"))
    qs, ks, vs = [], [], []
    offset = 0
    for i, (length, q_len, count) in enumerate(zip(lengths, q_lengths, counts)):
        q = torch.randn((q_len, hkv * gqa, dim), generator=rng).to(dtype)
        k = torch.randn((length, hkv, dim), generator=rng).to(dtype)
        v = torch.randn((length, hkv, dim), generator=rng).to(dtype)
        seq_ids = ids[offset:offset + count]
        table[i, :count] = seq_ids.int()
        for j, idx in enumerate(seq_ids):
            valid = min(page, length - j * page)
            kc[idx, :valid] = k[j * page:j * page + valid]
            vc[idx, :valid] = v[j * page:j * page + valid]
        qs.append(q)
        ks.append(k)
        vs.append(v)
        offset += count
    cu = torch.tensor([0] + q_lengths, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    return torch.cat(qs), ks, vs, kc, vc, table, cu


def _reference(q, ks, vs, q_lengths, gqa, scale, softcap=0.0, window=None):
    # Independent dense FP64, right-aligned causal mask for cached prefill.
    outputs = []
    offset = 0
    for k, v, q_len in zip(ks, vs, q_lengths):
        if q_len == 0:
            continue
        q_i = q[offset:offset + q_len].double().transpose(0, 1)
        kk = k.double().repeat_interleave(gqa, dim=1).transpose(0, 1)
        vv = v.double().repeat_interleave(gqa, dim=1).transpose(0, 1)
        logits = (q_i @ kk.transpose(-1, -2)) * scale
        if softcap:
            logits = softcap * torch.tanh(logits / softcap)
        pos = torch.arange(len(k) - q_len, len(k))[:, None]
        key_pos = torch.arange(len(k))[None, :]
        mask = key_pos <= pos
        if window is not None:
            mask &= key_pos >= pos - window + 1
        logits.masked_fill_(~mask, -torch.inf)
        outputs.append((logits.softmax(-1) @ vv).transpose(0, 1).to(q.dtype))
        offset += q_len
    return torch.cat(outputs)


def _check(actual, expected, dtype):
    actual = actual.cpu()
    assert torch.isfinite(actual).all()
    tol = 0.015 if dtype == torch.bfloat16 else 0.003
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("splits", [1, 2, 8, 16])
@pytest.mark.parametrize("lengths,q_lengths", [
    ([1, 17, 65], [1, 1, 1]),
    ([31, 16, 129], [1, 0, 1]),
    ([16385, 513], [1, 1]),
])
def test_splitkv_dense_reference(device, dtype, splits, lengths, q_lengths):
    from vllm.v1.attention.ops.chunked_prefill_paged_decode import (
        paged_attention_2d_splitkv_decode,
    )

    page, dim, hkv, gqa = 16, 256, 1, 4
    q, ks, vs, kc, vc, table, cu = _batch(lengths, q_lengths, hkv, gqa, dim, dtype, page)
    scale = dim ** -0.5
    ref = _reference(q, ks, vs, q_lengths, gqa, scale)
    # Explicit standard stride layout (not interleaved V).
    x = 8
    key = kc.reshape(-1, page, hkv, dim // x, x).permute(0, 2, 3, 1, 4).contiguous()
    value = vc.permute(0, 2, 3, 1).contiguous()
    out = torch.full_like(q, float("nan")).to(device)
    actual = paged_attention_2d_splitkv_decode(
        q.to(device), key.to(device), value.to(device), table.to(device),
        torch.tensor(lengths, dtype=torch.int32, device=device),
        scale, output=out, actual_max_splits=splits, max_seq_len=max(lengths),
        query_start_loc=cu.to(device), filter_by_query_len=True,
    )
    _check(actual, ref, dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("gqa", [3, 6, 8])
@pytest.mark.parametrize("window", [None, 127])
def test_wide_unified_attention_dense_reference(device, monkeypatch, dtype, gqa, window):
    from vllm.v1.attention.ops import triton_unified_attention as ua

    lengths, q_lengths = [557, 37], [513, 19]
    dim, hkv, page = 256, 1, 16
    q, ks, vs, kc, vc, table, cu = _batch(lengths, q_lengths, hkv, gqa, dim, dtype, page)
    scale = dim ** -0.5
    ref = _reference(q, ks, vs, q_lengths, gqa, scale, window=window)
    q, kc, vc, table, cu = (t.to(device) for t in (q, kc, vc, table, cu))
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device=device)
    for enabled in (False, True):
        monkeypatch.setattr(ua.envs, "VLLM_ROCM_GFX1030_WIDE_UA", enabled)
        out = torch.full_like(q, float("nan"))
        ua.unified_attention(
            q, kc, vc, out, cu, max(q_lengths), seq_lens, max(lengths),
            scale, True, (-1, -1) if window is None else (window - 1, 0),
            table, 0.0, None, None, None,
        )
        _check(out, ref, dtype)


@pytest.fixture
def alu_backend(device):
    if os.environ.get("R2O_TEST_ALU") != "1":
        pytest.skip("set R2O_TEST_ALU=1 to qualify the ALU companion")
    # Once explicitly requested, missing companion or symbols are failures.
    from vllm.v1.attention.backends import alu_attn

    return alu_attn


@pytest.mark.parametrize("route,lengths,q_lengths", [
    ("FRESH", [37, 65], [37, 65]),
    ("SPP", [113], [33]),
    ("DEC", [513, 129], [1, 5]),
    ("DEC", [16385], [1]),
])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_alu_backend_dense_reference(device, alu_backend, monkeypatch,
                                     route, lengths, q_lengths, dtype):
    if route == "SPP" and dtype != torch.float16:
        pytest.skip("SPP is deliberately FP16-only")
    hkv, gqa, dim, page = 1, 4, 128, 16
    scale = dim ** -0.5
    q, ks, vs, kc, vc, table, cu = _batch(lengths, q_lengths, hkv, gqa, dim, dtype, page)
    ref = _reference(q, ks, vs, q_lengths, gqa, scale)
    impl = alu_backend.AluAttentionImpl(
        num_heads=hkv * gqa, head_size=dim, scale=scale, num_kv_heads=hkv,
        alibi_slopes=None, sliding_window=None, kv_cache_dtype="auto",
    )
    native = impl._native
    calls = []
    for name in ("fwd_varlen", "dec"):
        original = getattr(native, name)

        def spy(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(native, name, spy)
    meta = SimpleNamespace(
        use_cascade=False, causal=True, query_start_loc=cu.to(device),
        seq_lens=torch.tensor(lengths, dtype=torch.int32, device=device),
        block_table=table.to(device), num_actual_tokens=q.shape[0],
        max_query_len=max(q_lengths), max_seq_len=max(lengths),
        alu_all_fresh_prefill=route == "FRESH",
        alu_single_prefill=route == "SPP",
        alu_single_q_len=q_lengths[0], alu_single_seq_len=lengths[0],
    )
    cache = torch.cat((kc, vc), dim=-1).to(device).transpose(1, 2)
    q = q.to(device)
    out = torch.full_like(q, float("nan"))
    key = torch.cat(ks).to(device) if route == "FRESH" else None
    value = torch.cat(vs).to(device) if route == "FRESH" else None
    impl.forward(SimpleNamespace(), q, key, value, cache, meta, out)
    assert calls == ["dec" if route == "DEC" else "fwd_varlen"]
    _check(out, ref, dtype)


@pytest.mark.parametrize("window,softcap", [(None, 0.0), (17, 3.0)])
def test_alu_paged_shared_cache_and_padding(device, alu_backend, window, softcap):
    # KV-shared draft layers have no current K/V tensors. A fresh candidate
    # without dense K/V must use the already updated paged cache.
    lengths, q_lengths = [37, 65], [37, 65]
    hkv, gqa, dim, page = 1, 4, 128, 16
    dtype = torch.float16
    scale = dim ** -0.5
    q, ks, vs, kc, vc, table, cu = _batch(
        lengths, q_lengths, hkv, gqa, dim, dtype, page
    )
    ref = _reference(q, ks, vs, q_lengths, gqa, scale, softcap=softcap, window=window)
    q = torch.cat((q, torch.zeros(2, hkv*gqa, dim, dtype=dtype))).to(device)
    cache = torch.cat((kc, vc), dim=-1).to(device).transpose(1, 2)
    meta = SimpleNamespace(
        use_cascade=False, causal=True, query_start_loc=cu.to(device),
        seq_lens=torch.tensor(lengths, dtype=torch.int32, device=device),
        block_table=table.to(device), num_actual_tokens=sum(q_lengths),
        max_query_len=max(q_lengths), max_seq_len=max(lengths),
        alu_all_fresh_prefill=True, alu_single_prefill=False,
    )
    impl = alu_backend.AluAttentionImpl(
        num_heads=hkv*gqa, head_size=dim, scale=scale, num_kv_heads=hkv,
        alibi_slopes=None, sliding_window=window, kv_cache_dtype="auto",
        logits_soft_cap=softcap,
    )
    out = torch.full_like(q, float("nan"))
    impl.forward(SimpleNamespace(), q, None, None, cache, meta, out)
    _check(out[:sum(q_lengths)], ref, dtype)
    assert torch.count_nonzero(out[sum(q_lengths):]).item() == 0


def test_alu_capture_uses_live_paged_metadata(device, alu_backend, monkeypatch):
    lengths, q_lengths = [37, 65], [1, 1]
    hkv, gqa, dim, page = 1, 4, 128, 16
    dtype = torch.float16
    scale = dim ** -0.5
    q, ks, vs, kc, vc, table, cu = _batch(
        lengths, q_lengths, hkv, gqa, dim, dtype, page
    )
    cache = torch.cat((kc, vc), dim=-1).to(device).transpose(1, 2)
    q = q.to(device)
    meta = SimpleNamespace(
        use_cascade=False, causal=True, query_start_loc=cu.to(device),
        seq_lens=torch.tensor(lengths, dtype=torch.int32, device=device),
        block_table=table.to(device), num_actual_tokens=q.shape[0],
        max_query_len=1, max_seq_len=max(lengths),
        alu_all_fresh_prefill=False, alu_single_prefill=False,
    )
    impl = alu_backend.AluAttentionImpl(
        num_heads=hkv*gqa, head_size=dim, scale=scale, num_kv_heads=hkv,
        alibi_slopes=None, sliding_window=None, kv_cache_dtype="auto",
    )
    out = torch.empty_like(q)
    k = torch.zeros((q.shape[0], hkv, dim), dtype=dtype, device=device)
    v = torch.zeros_like(k)
    native = impl._native

    def reject_dense(*args, **kwargs):
        pytest.fail("a captured or replayed graph must not use the dense route")

    monkeypatch.setattr(native, "fwd_varlen", reject_dense)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        impl.forward(SimpleNamespace(), q, k, v, cache, meta, out)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    # Deliberately stale candidate flag; capture must ignore it.
    meta.alu_all_fresh_prefill = True
    with torch.cuda.graph(graph, stream=stream):
        impl.forward(SimpleNamespace(), q, k, v, cache, meta, out)
    for new_lengths in (lengths, [17, 33], [31, 64]):
        meta.seq_lens.copy_(torch.tensor(new_lengths, dtype=torch.int32, device=device))
        q.mul_(0.75)
        graph.replay()
        ref = _reference(
            q.cpu(), [k[:n] for k,n in zip(ks, new_lengths)],
            [v[:n] for v,n in zip(vs, new_lengths)], q_lengths, gqa, scale,
        )
        _check(out, ref, dtype)


@pytest.mark.parametrize("invalid", ["bf16", "metadata_dtype", "metadata_rows",
                                     "output_dtype", "alias", "page_size"])
def test_alu_rejects_invalid_inputs_before_native(device, alu_backend, monkeypatch, invalid):
    dtype = torch.float16
    impl = alu_backend.AluAttentionImpl(
        num_heads=4, head_size=128, scale=128**-0.5, num_kv_heads=1,
        alibi_slopes=None, sliding_window=None, kv_cache_dtype="auto",
    )
    q = torch.zeros((1, 4, 128), dtype=dtype, device=device)
    cache = torch.zeros((1, 1, 16, 256), dtype=dtype, device=device)
    out = torch.empty_like(q)
    meta = SimpleNamespace(
        use_cascade=False, causal=True,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([1], dtype=torch.int32, device=device),
        block_table=torch.tensor([[0]], dtype=torch.int32, device=device),
        num_actual_tokens=1, max_query_len=1, max_seq_len=1,
    )
    if invalid == "bf16":
        q, cache, out = (t.bfloat16() for t in (q, cache, out))
    elif invalid == "metadata_dtype":
        meta.seq_lens = meta.seq_lens.long()
    elif invalid == "metadata_rows":
        meta.block_table = meta.block_table.expand(2, -1)
    elif invalid == "output_dtype":
        out = out.float()
    elif invalid == "alias":
        out = q
    else:
        cache = torch.zeros((1, 1, 48, 256), dtype=dtype, device=device)

    def reject_launch(*args, **kwargs):
        pytest.fail("invalid configuration reached native launch")

    monkeypatch.setattr(impl._native, "dec", reject_launch)
    monkeypatch.setattr(impl._native, "fwd_varlen", reject_launch)
    with pytest.raises(RuntimeError, match="configuration is unsupported"):
        impl.forward(SimpleNamespace(), q, None, None, cache, meta, out)


def test_alu_native_failure_never_retries(device, alu_backend, monkeypatch):
    impl = alu_backend.AluAttentionImpl(
        num_heads=4, head_size=128, scale=128**-0.5, num_kv_heads=1,
        alibi_slopes=None, sliding_window=None, kv_cache_dtype="auto",
    )
    q = torch.zeros((1, 4, 128), dtype=torch.float16, device=device)
    cache = torch.zeros((1, 1, 16, 256), dtype=q.dtype, device=device)
    meta = SimpleNamespace(
        use_cascade=False, causal=True,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([1], dtype=torch.int32, device=device),
        block_table=torch.tensor([[0]], dtype=torch.int32, device=device),
        num_actual_tokens=1, max_query_len=1, max_seq_len=1,
    )
    calls = []

    def failed_native(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("simulated native launch failure")

    def forbidden_fallback(*args, **kwargs):
        pytest.fail("unsafe retry after a native launch failure")

    monkeypatch.setattr(impl._native, "dec", failed_native)
    monkeypatch.setattr(impl._native, "fwd_varlen", forbidden_fallback)
    monkeypatch.setattr(alu_backend.TritonAttentionImpl, "forward", forbidden_fallback)
    with pytest.raises(RuntimeError, match="simulated native launch failure"):
        impl.forward(SimpleNamespace(), q, None, None, cache, meta, torch.empty_like(q))
    assert calls == [True]
