# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

import vllm._aiter_ops as aiter_ops
import vllm.distributed as vllm_distributed
from vllm import ir


def test_rocm_aiter_gemma_rmsnorm_falls_back_after_allreduce(
    monkeypatch: pytest.MonkeyPatch,
):
    class FakeAiterCA:
        world_size = 8
        fully_connected = True

        def custom_fused_ar_rms(self, *args, **kwargs):
            return None

    class FakeAiterAllReduce:
        aiter_ca = FakeAiterCA()

        def use_1stage_fused_ar_rms(self, inp):
            return False

    class FakeQuickReduce:
        disabled = False

        def uses_flydsl_int4(self, inp):
            return False

        def should_quick_allreduce(self, inp):
            raise AssertionError("Gemma norm must not use fused QR+RMSNorm")

    device_comm = SimpleNamespace(qr_comm=FakeQuickReduce())
    monkeypatch.setattr(
        vllm_distributed,
        "get_tp_group",
        lambda: SimpleNamespace(device_communicator=device_comm),
    )
    monkeypatch.setattr(
        aiter_ops.rocm_aiter_ops,
        "get_aiter_allreduce",
        lambda: FakeAiterAllReduce(),
    )
    monkeypatch.setattr(
        vllm_distributed,
        "tensor_model_parallel_all_reduce",
        lambda inp: inp + 2,
    )

    inp = torch.arange(512, dtype=torch.float32).remainder(31).div(16)
    inp = inp.to(torch.bfloat16).view(32, 16)
    residual = torch.full_like(inp, 0.125)
    weight = torch.linspace(-0.1, 0.2, 16).to(torch.bfloat16)
    # Exercise the current public IR endpoint, including Gemma's FP32 gamma.
    with ir.ops.fused_add_rms_norm.set_priority(["native"]):
        reference = ir.ops.fused_add_rms_norm(
            inp + 2, residual, weight.float() + 1.0, 1e-6
        )
        rounded_gamma_reference = ir.ops.fused_add_rms_norm(
            inp + 2, residual, weight + 1.0, 1e-6
        )
        result = aiter_ops._rocm_aiter_fused_allreduce_rmsnorm_impl(
            inp, residual, weight, 1e-6, gemma_norm=True
        )
    for actual, expected in zip(result, reference):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not torch.equal(result[0], rounded_gamma_reference[0])


def test_rocm_aiter_fused_rmsnorm_skips_fused_kernels_for_flydsl_payloads(
    monkeypatch: pytest.MonkeyPatch,
):
    """FlyDSL QuickReduce has no fused RMSNorm. A payload it owns takes the
    unfused all-reduce + RMSNorm, not the fused HIP QR or custom-AR kernels."""

    class FakeAiterCA:
        def custom_fused_ar_rms(self, *args, **kwargs):
            raise AssertionError("FlyDSL payloads must not use fused custom AR")

    class FakeAiterAllReduce:
        aiter_ca = FakeAiterCA()

        def use_1stage_fused_ar_rms(self, inp):
            return False

    class FakeQuickReduce:
        disabled = False

        def uses_flydsl_int4(self, inp):
            return True

        def should_quick_allreduce(self, inp):
            raise AssertionError("FlyDSL payloads must not use fused HIP QR+RMSNorm")

    monkeypatch.setattr(
        vllm_distributed,
        "get_tp_group",
        lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(qr_comm=FakeQuickReduce())
        ),
    )
    monkeypatch.setattr(
        aiter_ops.rocm_aiter_ops, "get_aiter_allreduce", lambda: FakeAiterAllReduce()
    )
    monkeypatch.setattr(
        vllm_distributed, "tensor_model_parallel_all_reduce", lambda inp: inp + 2
    )
    inp = torch.arange(64, dtype=torch.bfloat16).view(4, 16).div(16)
    residual = torch.ones_like(inp)
    weight = torch.linspace(0.8, 1.2, 16).to(torch.bfloat16)
    with ir.ops.fused_add_rms_norm.set_priority(["native"]):
        reference = ir.ops.fused_add_rms_norm(inp + 2, residual, weight, 1e-6)
        result = aiter_ops._rocm_aiter_fused_allreduce_rmsnorm_impl(
            inp, residual, weight, 1e-6
        )
    for actual, expected in zip(result, reference):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
