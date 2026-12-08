# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU agreement tests for native eligibility and one common RCCL fallback.

Load the dependency-free policy by path so these tests also run in release
qualification environments without an installed vLLM native extension.
"""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import pytest


def _load_policy(name):
    path = (
        Path(__file__).resolve().parents[2]
        / "vllm/distributed/device_communicators"
        / f"{name}.py"
    )
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


policy = _load_policy("quick_reduce_policy")
communicator_policy = _load_policy("r2o_communicator_policy")


def _proposals(world=2, arch="gfx1030"):
    profile = policy.GFX1030_PROFILE if arch == "gfx1030" else policy.ROCM_PROFILE
    config = policy.QuickReduceConfig(
        regime="FP",
        cast_bf16=False,
        max_bytes=policy.GFX1030_MAX_BYTES,
        min_bytes=0,
    )
    return [
        policy.QuickReduceProposal(
            rank=rank,
            enabled=True,
            arch=arch,
            host_id="host-a",
            device_id=f"0000:{rank + 1:02x}:00.0",
            profile=profile,
            abi=policy.QR_ABI_VERSION,
            module_digest="same-native-binary",
            config=config,
        )
        for rank in range(world)
    ]


@pytest.mark.parametrize(
    "arch,world",
    [
        ("gfx1030", 2),
        ("gfx1030", 4),
        ("gfx942", 2),
        ("gfx942", 4),
        ("gfx942", 8),
        ("gfx950", 2),
        ("gfx950", 4),
        ("gfx950", 8),
    ],
)
def test_matching_runtime_native_and_config_evidence_is_eligible(arch, world):
    assert policy.startup_rejection(_proposals(world, arch)) is None


@pytest.mark.parametrize(
    "arch,world,reason",
    [
        ("gfx1030", 8, "TP2/TP4"),
        ("gfx90a", 2, "architecture"),
        ("gfx942-other", 2, "architecture"),
        ("gfx940", 2, "architecture"),
        ("gfx1030", 1, "2, 4, or 8"),
        ("gfx1030", 3, "2, 4, or 8"),
    ],
)
def test_unqualified_architecture_or_group_uses_fallback(arch, world, reason):
    assert reason in policy.startup_rejection(_proposals(world, arch))


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_any_rank_disable_disables_the_entire_group(rank):
    proposals = _proposals(4)
    proposals[rank] = replace(proposals[rank], enabled=False)
    assert f"rank {rank}" in policy.startup_rejection(proposals)


@pytest.mark.parametrize(
    "field,value",
    [
        ("arch", "gfx950"),
        ("host_id", "another-host"),
        ("profile", policy.ROCM_PROFILE),
        ("abi", 2),
        ("module_digest", "different-native-binary"),
        ("config", policy.QuickReduceConfig("FP", False, 163840, 0)),
    ],
)
def test_rank_configuration_disagreement_never_allocates_native(field, value):
    proposals = _proposals()
    proposals[1] = replace(proposals[1], **{field: value})
    assert f"disagree on QuickReduce {field}" in policy.startup_rejection(proposals)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("abi", 0, "ABI"),
        ("abi", True, "ABI"),
        ("profile", "legacy-quickreduce", "profile"),
        ("host_id", "", "evidence"),
        ("module_digest", "", "evidence"),
        ("config", None, "evidence"),
        ("device_id", "", "GPU identity"),
    ],
)
def test_absent_native_evidence_cannot_be_forced(field, value, reason):
    proposals = [replace(p, **{field: value}) for p in _proposals()]
    assert reason in policy.startup_rejection(proposals)


def test_two_visible_ordinals_cannot_select_the_same_physical_gpu():
    proposals = _proposals()
    proposals[1] = replace(proposals[1], device_id=proposals[0].device_id)
    assert "distinct physical GPUs" in policy.startup_rejection(proposals)


def test_probe_exception_on_one_rank_becomes_a_shared_fallback_reason():
    proposals = _proposals()
    proposals[1] = replace(proposals[1], reason="native identity query failed")
    assert policy.startup_rejection(proposals) == (
        "rank 1: native identity query failed"
    )


def test_malformed_agreement_is_fatal_instead_of_guessed_fallback():
    with pytest.raises(RuntimeError, match="malformed"):
        policy.startup_rejection([object(), object()])
    proposals = _proposals()
    with pytest.raises(RuntimeError, match="rank order"):
        policy.startup_rejection(list(reversed(proposals)))


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"regime": "NONE"}, "disabled"),
        ({"regime": "int4"}, "invalid"),
        ({"cast_bf16": 1}, "cast"),
        ({"max_bytes": 0}, "capacity"),
        ({"max_bytes": -16}, "capacity"),
        ({"max_bytes": True}, "capacity"),
        ({"max_bytes": 2**31 + 16}, "capacity"),
        ({"max_bytes": 17}, "16 bytes"),
        ({"min_bytes": -1}, "minimum"),
        ({"min_bytes": 327681}, "minimum"),
        ({"min_bytes": True}, "minimum"),
        ({"quantization_min_bytes": -1}, "threshold"),
        ({"quantization_min_bytes": True}, "threshold"),
    ],
)
def test_invalid_thresholds_and_environment_settings_are_rejected(changes, reason):
    config = replace(_proposals()[0].config, **changes)
    assert reason in config.rejection(policy.ROCM_PROFILE, 2)


@pytest.mark.parametrize(
    "changes",
    [
        {"regime": "INT8"},
        {"cast_bf16": True},
        {"max_bytes": 327696},
    ],
)
def test_gfx1030_cannot_inherit_cdna_codec_or_cast_profiles(changes):
    config = replace(_proposals()[0].config, **changes)
    assert "uncompressed FP16" in config.rejection(policy.GFX1030_PROFILE, 2)


def test_int3_remains_restricted_to_two_ranks():
    config = policy.QuickReduceConfig("INT3", False, 327680)
    assert config.rejection(policy.ROCM_PROFILE, 2) is None
    assert "two ranks" in config.rejection(policy.ROCM_PROFILE, 4)


def test_exact_capacity_and_zero_minimum_are_valid_boundaries():
    config = policy.QuickReduceConfig("FP", False, 327680, 327680, 0)
    assert config.rejection(policy.GFX1030_PROFILE, 2) is None
    assert replace(config, min_bytes=0).rejection(policy.GFX1030_PROFILE, 2) is None


@pytest.mark.parametrize(
    "profile,world,full_xgmi,accepted",
    [
        (policy.GFX1030_PROFILE, 2, False, False),
        (policy.GFX1030_PROFILE, 2, True, True),
        (policy.GFX1030_PROFILE, 4, True, True),
        (policy.ROCM_PROFILE, 2, False, True),
        (policy.ROCM_PROFILE, 4, False, False),
        (policy.ROCM_PROFILE, 8, True, True),
    ],
)
def test_pcie_permission_does_not_substitute_for_required_xgmi(
    profile,
    world,
    full_xgmi,
    accepted,
):
    reports = [(True, full_xgmi, "")] * world
    assert (policy.topology_rejection(profile, reports) is None) is accepted


def test_asymmetric_peer_atomics_deny_the_whole_group():
    reports = [(True, True, ""), (False, True, "")]
    assert "rank 1" in policy.topology_rejection(policy.GFX1030_PROFILE, reports)
    assert "atomics" in policy.topology_rejection(policy.GFX1030_PROFILE, reports)


def test_topology_probe_error_cannot_reuse_a_positive_topology_result():
    reports = [(True, True, ""), (True, True, "HIP query failed")]
    assert policy.topology_rejection(policy.ROCM_PROFILE, reports) == (
        "rank 1: HIP query failed"
    )


@pytest.mark.parametrize(
    "reports,expected",
    [
        ([(True, True), (True, True)], "pynccl"),
        ([(True, False), (True, True)], "pynccl"),
        ([(True, True), (False, True)], "torch"),
        ([(False, True), (False, True)], "torch"),
    ],
)
def test_every_rank_chooses_the_same_available_rccl_transport(reports, expected):
    assert policy.fallback_transport(reports) == expected


@pytest.mark.parametrize(
    "reports",
    [
        [],
        [(True, False), (False, True)],
        [(False, False), (True, True)],
    ],
)
def test_no_shared_rccl_transport_is_a_group_startup_error(reports):
    with pytest.raises(RuntimeError, match="no common RCCL"):
        policy.fallback_transport(reports)


@pytest.mark.parametrize(
    "name,is_rocm,expected",
    [
        (
            "alu_attn.communicator.AluCommunicator",
            True,
            "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator",
        ),
        (
            "alu_attn.communicator.AluCommunicator",
            False,
            "alu_attn.communicator.AluCommunicator",
        ),
        (
            "other_plugin.communicator.AluCommunicator",
            True,
            "other_plugin.communicator.AluCommunicator",
        ),
        (
            "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator",
            True,
            "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator",
        ),
    ],
)
def test_alu_platform_uses_shared_router_without_remapping_other_plugins(
    name,
    is_rocm,
    expected,
):
    assert (
        communicator_policy.r2o_device_communicator_cls(name, is_rocm=is_rocm)
        == expected
    )
