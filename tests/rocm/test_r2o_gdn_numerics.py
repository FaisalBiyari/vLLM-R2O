# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent GDN recurrence references for Triton and the ALU companion."""

import os

import pytest
import torch


@pytest.fixture(scope="module")
def device():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1030":
        pytest.skip("requires gfx1030")
    return torch.device("cuda:0")


def _require_alu():
    if os.environ.get("R2O_TEST_ALU") != "1":
        pytest.skip("set R2O_TEST_ALU=1 to qualify the companion")
    from alu_attn import _C

    return _C


def _check(actual, expected, atol=0.003, rtol=0.003):
    actual = actual.cpu()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def _chunk_reference(k, w, u, g, h0, lengths, bt=64):
    # k/w/u are natural packed token tensors on CPU. Compute the mathematical
    # recurrence using FP64 products and the specified FP16 operand roundings.
    H, Hg = u.shape[2], k.shape[2]
    h, values, final = [], [], []
    offset = 0
    for i, length in enumerate(lengths):
        state = h0[i].double().clone()
        for start in range(offset, offset + length, bt):
            end = min(start + bt, offset + length)
            h.append(state.half())
            kk = k[0, start:end].repeat_interleave(H // Hg, dim=1).double()
            ww = w[0, start:end].double()
            uu = u[0, start:end].double()
            gg = g[0, start:end].double()
            delta = uu - torch.einsum("thk,hvk->thv", ww, state.half().double())
            values.append(delta.half())
            last = gg[-1]
            weighted = (delta * (last[None, :] - gg).exp()[..., None]).half()
            state = state * last.exp()[:, None, None] + torch.einsum(
                "thv,thk->hvk", weighted.double(), kk
            )
        final.append(state.float())
        offset += length
    return torch.stack(h).unsqueeze(0), torch.cat(values).unsqueeze(0), torch.stack(final)


@pytest.mark.parametrize("lengths", [[1], [63], [65], [193], [31, 65, 17]])
@pytest.mark.parametrize("initial", [False, True])
def test_gdn_chunk_reference_and_packed_fallback(device, monkeypatch, lengths, initial):
    from vllm.third_party.flash_linear_attention.ops import chunk_delta_h as chunk

    hkv, heads, dim = 1, 4, 128
    rng = torch.Generator().manual_seed(19)
    total = sum(lengths)
    k = (torch.randn((1, total, hkv, dim), generator=rng) * 0.05).half()
    w = (torch.randn((1, total, heads, dim), generator=rng) * 0.05).half()
    u = (torch.randn((1, total, heads, dim), generator=rng) * 0.1).half()
    gates = -torch.rand((1, total, heads), generator=rng) * 0.1
    g = torch.empty_like(gates)
    offset = 0
    for length in lengths:
        for start in range(offset, offset + length, 64):
            end = min(start + 64, offset + length)
            g[:, start:end] = gates[:, start:end].cumsum(1)
        offset += length
    h0 = (torch.randn((len(lengths), heads, dim, dim), generator=rng) * 0.01
          if initial else torch.zeros(len(lengths), heads, dim, dim))
    expected = _chunk_reference(k, w, u, g, h0, lengths)
    cu = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0, dtype=torch.int32)

    def reject_packed(*args, **kwargs):
        raise AssertionError("packed input must not enter boundary-less ALU prefill")

    # Exercise the real packed path, including a single packed sequence.
    monkeypatch.setattr(chunk.envs, "VLLM_ROCM_GFX1030_GDN_PREFILL_ALU", True)
    monkeypatch.setattr(chunk, "_ALU_GDN_PREFILL", reject_packed)
    actual = chunk.chunk_gated_delta_rule_fwd_h(
        k.to(device), w.to(device), u.to(device), g=g.to(device),
        initial_state=h0.to(device) if initial else None,
        output_final_state=True, cu_seqlens=cu.to(device),
    )
    for got, ref in zip(actual, expected):
        _check(got, ref)

    # The companion's dense route has no boundary input. Exercise it only
    # when explicitly requested and verify that the native kernel was called.
    if len(lengths) == 1 and os.environ.get("R2O_TEST_ALU") == "1":
        native = _require_alu().gdn_prefill
        calls = []

        def spy(*args):
            calls.append(True)
            return native(*args)

        monkeypatch.setattr(chunk, "_ALU_GDN_PREFILL", spy)
        actual = chunk.chunk_gated_delta_rule_fwd_h(
            k.to(device), w.to(device), u.to(device), g=g.to(device),
            initial_state=h0.to(device) if initial else None,
            output_final_state=True,
        )
        assert calls == [True]
        for got, ref in zip(actual, expected):
            _check(got, ref)


def _decode_reference(mixed, a, b, A_log, dt_bias, state, indices, hkv, heads):
    dim = 128
    result = torch.zeros((len(indices), 1, heads, dim), dtype=torch.float16)
    state = state.clone()
    for i, slot in enumerate(indices.tolist()):
        if slot <= 0:
            continue
        q, k, v = mixed[i].double().split((hkv * dim, hkv * dim, heads * dim))
        q = q.view(hkv, dim).repeat_interleave(heads // hkv, 0)
        k = k.view(hkv, dim).repeat_interleave(heads // hkv, 0)
        v = v.view(heads, dim)
        q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt() * dim ** -0.5
        k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        decay = (-A_log.double().exp() * torch.nn.functional.softplus(
            a[i].double() + dt_bias.double())).exp()
        h = state[slot].double() * decay[:, None, None]
        delta = (v - torch.einsum("hvk,hk->hv", h, k)) * b[i].double().sigmoid()[:, None]
        h += delta[:, :, None] * k[:, None, :]
        result[i, 0] = torch.einsum("hvk,hk->hv", h, q).half()
        state[slot] = h.float()
    return result, state


@pytest.mark.parametrize("backend", ["triton", "gdn_dec", "gdn_dec_v4"])
@pytest.mark.parametrize("batch", [1, 4, 9])
def test_gdn_decode_reference_and_state(device, backend, batch):
    from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )

    native = None if backend == "triton" else getattr(_require_alu(), backend)
    hkv, heads, dim = 1, 4, 128
    rng = torch.Generator().manual_seed(67)
    state = torch.randn((batch + 2, heads, dim, dim), generator=rng) * 0.05
    idx = torch.arange(1, batch + 1, dtype=torch.int32)
    if batch > 1:
        idx[-1] = 0  # scheduler padding must leave slot zero unchanged
    A_log = torch.linspace(-3, 1, heads)
    dt_bias = torch.linspace(-1, 1, heads)
    state_gpu = state.to(device)
    # Several steps must preserve the recurrent state, not only output.
    for step in range(4):
        mixed = (torch.randn((batch, (2 * hkv + heads) * dim), generator=rng) * 0.2).half()
        a = (torch.randn((batch, heads), generator=rng) * 2).half()
        b = (torch.randn((batch, heads), generator=rng) * 2).half()
        if step == 2:
            a[0, 0] = 25  # stable softplus branch
            mixed[0, :hkv * dim] = 0
        ref, state = _decode_reference(mixed, a, b, A_log, dt_bias, state, idx, hkv, heads)
        args = [t.to(device) for t in (mixed, a, b, A_log, dt_bias)]
        out = torch.full_like(ref, float("nan")).to(device)
        if native is None:
            fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=args[0], a=args[1], b=args[2], A_log=args[3],
                dt_bias=args[4], scale=dim ** -0.5, initial_state=state_gpu,
                out=out, ssm_state_indices=idx.to(device),
                use_qk_l2norm_in_kernel=True,
            )
        else:
            native(*args, state_gpu, idx.to(device), out, dim ** -0.5)
        _check(out, ref)
        _check(state_gpu, state, atol=0.0005, rtol=0.003)
        torch.testing.assert_close(state_gpu[0].cpu(), state[0], atol=0, rtol=0)
