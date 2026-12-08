# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-testable ALU policy: no GPU kernel or real companion is required."""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.backends import alu_policy as policy


@pytest.fixture(autouse=True)
def clean_flags(monkeypatch):
    for name in ("ALU_DISABLE", "ALU_DISABLE_BACKEND", "ALU_PLATFORM_COMPAT_ONLY",
                 "ALU_FORCE", "ALU_FORCE_BACKEND"):
        monkeypatch.delenv(name, raising=False)


def _native(**overrides):
    fields = dict(DECODE_ABI_VERSION=3, ATTENTION_INTEGRATION_ABI=1,
                  fwd_varlen=lambda: None, dec=lambda: None)
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _mock_import(monkeypatch, native, **overrides):
    monkeypatch.setattr(torch.version, "hip", "test")
    fields = dict(SUPPORTED_GQA=policy.SUPPORTED_GQA,
                  SUPPORTED_HEAD_DIMS=policy.SUPPORTED_HEAD_DIMS)
    fields.update(overrides)
    modules = {"alu_attn": SimpleNamespace(_C=native),
               "alu_attn.concurrency": SimpleNamespace(**fields)}
    monkeypatch.setattr(policy, "import_module", modules.__getitem__)


@pytest.mark.parametrize("field,value,reason", [
    ("DECODE_ABI_VERSION", 2, "decode ABI"),
    ("DECODE_ABI_VERSION", 4, "decode ABI"),
    ("ATTENTION_INTEGRATION_ABI", None, "integration ABI"),
    ("ATTENTION_INTEGRATION_ABI", 2, "integration ABI"),
    ("fwd_varlen", None, "symbol fwd_varlen"),
    ("dec", None, "symbol dec"),
])
def test_abi_rejection(monkeypatch, field, value, reason):
    _mock_import(monkeypatch, _native(**{field: value}))
    native, why = policy.load_native()
    assert native is None and reason in why


@pytest.mark.parametrize("error", [ImportError, OSError, RuntimeError, AttributeError])
def test_missing_or_broken_companion(monkeypatch, error):
    monkeypatch.setattr(torch.version, "hip", "test")

    def fail(_):
        raise error("simulated loader failure")

    monkeypatch.setattr(policy, "import_module", fail)
    native, why = policy.load_native()
    assert native is None and error.__name__ in why


@pytest.mark.parametrize("name", ["ALU_DISABLE", "ALU_DISABLE_BACKEND",
                                  "ALU_PLATFORM_COMPAT_ONLY"])
def test_disable_overrides_force(monkeypatch, name):
    _mock_import(monkeypatch, _native())
    monkeypatch.setenv("ALU_FORCE", "1")
    monkeypatch.setenv("ALU_FORCE_BACKEND", "1")
    monkeypatch.setenv(name, "1")
    native, why = policy.load_native()
    assert native is None and name in why


def test_compatible_companion(monkeypatch):
    native = _native()
    _mock_import(monkeypatch, native)
    assert policy.load_native() == (native, None)
    _mock_import(monkeypatch, native, SUPPORTED_GQA=(1, 2))
    assert "GQA" in policy.load_native()[1]
    _mock_import(monkeypatch, native, SUPPORTED_HEAD_DIMS=(128,))
    assert "head dimensions" in policy.load_native()[1]


def test_non_rocm_never_loads_native(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)

    def fail(_):
        pytest.fail("native loader must not run on non-ROCm")

    monkeypatch.setattr(policy, "import_module", fail)
    assert policy.load_native()[0] is None


@pytest.mark.parametrize("changes", [
    {"num_heads": 5}, {"num_kv_heads": 0}, {"num_heads": 7},
    {"head_size_v": 64}, {"cache_dtype": torch.bfloat16},
    {"has_alibi": True}, {"use_alibi_sqrt": True},
    {"chunk_lookback": 0}, {"query_pre_quantized": True},
])
def test_layer_constraints(changes):
    layer = policy.AluLayerConfig(12, 2, 128, torch.float16)
    assert policy.layer_reason(layer, 128, torch.float16) is None
    assert policy.layer_reason(layer._replace(**changes), 128, torch.float16)
    assert policy.layer_reason(None, 128, torch.float16)


@pytest.mark.parametrize("gqa", policy.SUPPORTED_GQA)
def test_local_gqa_supported(gqa):
    layer = policy.AluLayerConfig(gqa * 2, 2, 128, torch.float16)
    assert policy.layer_reason(layer, 128, torch.float16) is None


@pytest.mark.parametrize("arch,accepted", [("gfx1030:sramecc-", True),
                                           ("gfx90a", False), ("gfx1100", False)])
def test_query_device_architecture(monkeypatch, arch, accepted):
    monkeypatch.setattr(torch.version, "hip", "test")
    seen = []

    def props(device):
        seen.append(device)
        return SimpleNamespace(gcnArchName=arch)

    monkeypatch.setattr(torch.cuda, "get_device_properties", props)
    device = torch.device("cuda:1")
    assert (policy.device_reason(device) is None) == accepted
    assert seen == [device]


def _metadata(starts=(0, 33), lengths=(33,), prefill=(True,), **overrides):
    fields = dict(
        num_reqs=len(lengths), max_query_len=max(b-a for a,b in zip(starts, starts[1:])),
        num_actual_tokens=starts[-1], max_seq_len=max(lengths), causal=True,
        query_start_loc_cpu=torch.tensor(starts, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor(lengths, dtype=torch.int32),
        is_prefilling=torch.tensor(prefill, dtype=torch.bool),
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_fresh_cached_and_mixed_classification():
    assert policy.classify_prefill(_metadata()) == (True, True, 33, 33)
    assert policy.classify_prefill(_metadata(lengths=(90,))) == (False, True, 33, 90)
    fresh = _metadata((0, 33, 70), (33, 37), (True, True))
    assert policy.classify_prefill(fresh) == (True, False, 0, 0)
    mixed = _metadata((0, 33, 34), (33, 90), (True, False))
    assert policy.classify_prefill(mixed) == (False, False, 0, 0)


@pytest.mark.parametrize("overrides", [
    {"is_prefilling": None},
    {"is_prefilling": torch.tensor([False])},
    {"is_prefilling": torch.tensor([1])},
    {"seq_lens_cpu_upper_bound": None},
    {"seq_lens_cpu_upper_bound": torch.tensor([32])},
    {"query_start_loc_cpu": torch.tensor([1, 34])},
    {"query_start_loc_cpu": torch.tensor([0, 0])},
    {"query_start_loc_cpu": torch.tensor([0, 32])},
    {"num_actual_tokens": 64},
    {"max_query_len": 64},
    {"max_seq_len": 32},
    {"causal": False},
    {"causal": torch.tensor([True])},
])
def test_prefill_requires_exact_cpu_scheduler_facts(overrides):
    assert policy.classify_prefill(_metadata(**overrides)) == (False, False, 0, 0)


def test_fast_build_demotes_prefill():
    assert policy.classify_prefill(_metadata(), fast_build=True) == (False, False, 0, 0)
