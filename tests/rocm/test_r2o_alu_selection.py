# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the real R2O selector, with platform and native loading mocked."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import rocm
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends import alu_attn
from vllm.v1.attention.backends.alu_policy import AluLayerConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum as Backend
from vllm.v1.attention.selector import AttentionSelectorConfig, _cached_get_attn_backend


@pytest.fixture
def selector(monkeypatch):
    # Only the candidate enumeration is mocked; actual class validation and
    # forced/automatic fallback are exercised through RocmPlatform.
    monkeypatch.setattr(rocm, "on_gfx1030", lambda: True)
    monkeypatch.setattr(rocm, "on_gfx1201", lambda: False)
    monkeypatch.setattr(rocm, "on_gfx1100", lambda: False)
    monkeypatch.setattr(rocm, "_get_backend_priorities",
                        lambda *args: [Backend.TRITON_ATTN])
    monkeypatch.setattr(rocm, "_uses_turboquant", lambda _: False)
    monkeypatch.setattr(rocm, "_uses_ultraquant", lambda _: False)
    monkeypatch.setattr(rocm.RocmPlatform, "get_device_capability",
                        classmethod(lambda cls: DeviceCapability(10, 3)))
    monkeypatch.setattr(alu_attn.AluAttentionBackend, "supports_compute_capability",
                        classmethod(lambda cls, capability: True))
    monkeypatch.setattr(alu_attn, "load_native",
                        lambda: (SimpleNamespace(), None))
    return rocm.RocmPlatform


def _config(**kw):
    return AttentionSelectorConfig(128, torch.float16, "auto", 1024)._replace(**kw)


def _layer(**kw):
    return AluLayerConfig(12, 2, 128, torch.float16)._replace(**kw)


def test_supported_default_and_explicit_stock(selector):
    cfg = _config()
    assert selector.get_attn_backend_cls(
        None, cfg, alu_layer_config=_layer()
    ) == Backend.ALU_ATTN.get_path()
    assert selector.get_attn_backend_cls(
        Backend.TRITON_ATTN, cfg, alu_layer_config=_layer()
    ) == Backend.TRITON_ATTN.get_path()


@pytest.mark.parametrize("config,layer", [
    ({"dtype": torch.bfloat16}, {"cache_dtype": torch.bfloat16}),
    ({"head_size": 144}, {"head_size_v": 144}),
    ({"block_size": 48}, {}),
    ({"has_sink": True}, {}),
    ({"use_mm_prefix": True}, {}),
    ({"attn_type": AttentionType.ENCODER_ONLY}, {}),
    ({"use_non_causal": True}, {}),
    ({"use_rswa": True}, {}),
    ({"use_batch_invariant": True}, {}),
    ({"use_adaptive_verification": True}, {}),
    ({"use_kv_connector": True}, {}),
    ({"kv_cache_dtype": "fp8"}, {}),
    ({}, {"num_heads": 10}),
    ({}, {"has_alibi": True}),
    ({}, {"use_alibi_sqrt": True}),
    ({}, {"chunk_lookback": 0}),
    ({}, {"query_pre_quantized": True}),
    ({}, {"cache_dtype": torch.bfloat16}),
])
def test_auto_fallback_and_forced_error(selector, config, layer):
    cfg, facts = _config(**config), _layer(**layer)
    assert selector.get_attn_backend_cls(
        None, cfg, alu_layer_config=facts
    ) == Backend.TRITON_ATTN.get_path()
    with pytest.raises(ValueError, match="Selected backend"):
        selector.get_attn_backend_cls(Backend.ALU_ATTN, cfg, alu_layer_config=facts)


@pytest.mark.parametrize("reason", ["ALU companion unavailable: OSError",
                                  "ALU requires decode ABI 3",
                                  "ALU_DISABLE disables ALU attention"])
def test_unavailable_companion(selector, monkeypatch, reason):
    monkeypatch.setattr(alu_attn, "load_native", lambda: (None, reason))
    assert selector.get_attn_backend_cls(
        None, _config(), alu_layer_config=_layer()
    ) == Backend.TRITON_ATTN.get_path()
    with pytest.raises(ValueError, match=reason):
        selector.get_attn_backend_cls(
            Backend.ALU_ATTN, _config(), alu_layer_config=_layer()
        )


def test_missing_layer_geometry_does_not_guess(selector):
    assert selector.get_attn_backend_cls(None, _config()) == Backend.TRITON_ATTN.get_path()


@pytest.mark.parametrize("plugin", [False, True])
def test_layer_geometry_is_part_of_cache_and_plugin_cannot_bypass(
    selector, monkeypatch, plugin
):
    import vllm.platforms as platforms

    if plugin:
        def bypass(*args, **kwargs):
            pytest.fail("companion platform attention override must not bypass R2O")

        cls = type("ALUPlatform", (selector,), {
            "__module__": "alu_attn.alu_platform",
            "get_attn_backend_cls": classmethod(bypass),
        })
    else:
        cls = selector
    monkeypatch.setattr(platforms, "current_platform", cls())
    _cached_get_attn_backend.cache_clear()
    try:
        config = _config()
        good = _cached_get_attn_backend(None, config, alu_layer_config=_layer())
        bad = _cached_get_attn_backend(
            None, config, alu_layer_config=_layer(num_heads=10)
        )
        assert good.get_name() == "ALU_ATTN"
        assert bad.get_name() == "TRITON_ATTN"
    finally:
        _cached_get_attn_backend.cache_clear()


def test_declared_native_capabilities():
    cls = alu_attn.AluAttentionBackend
    assert cls.supports_head_size(512)
    assert not cls.supports_head_size(144)
    assert cls.supports_block_size(1024)
    assert not cls.supports_block_size(48)
    assert cls.supports_dtype(torch.float16) and not cls.supports_dtype(torch.bfloat16)
    assert not cls.supports_kv_cache_dtype("fp8")
    assert not cls.supports_sink()
    assert not cls.supports_mm_prefix()
    assert not cls.supports_non_causal()
    assert not cls.supports_rswa()
    assert not cls.supports_kv_connector()
    assert not cls.supports_pcp() and not cls.supports_dcp()
    assert not cls.supports_device_cpu_query_lens_mismatch()
