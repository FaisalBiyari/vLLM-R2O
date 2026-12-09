# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real architecture policy with only GPU inventory/runtime services replaced."""

import importlib.util
import json
import os
import subprocess
import sys
import types
from dataclasses import dataclass

import pytest
import torch


@dataclass
class _Properties:
    gcnArchName: str


class _Devices:
    def __init__(self, monkeypatch):
        self.initialized = False
        self.current = 0
        self.native = ("gfx1030", "gfx942")
        self.hip_ids = (0, 1)
        self.runtime = ("gfx1030", "gfx942")
        self.probe_values = ["gfx1030", "gfx942"]
        self.probe_failure = None
        self.runtime_failure = None
        self.run_real_probe = False
        self.runtime_requests = []
        self.probes = []
        self.smi_queries = 0

        smi = types.ModuleType("amdsmi")
        smi.AmdSmiException = RuntimeError
        smi.AmdSmiMemoryType = type("MemoryType", (), {"VRAM": 0})
        smi.amdsmi_init = lambda: None
        smi.amdsmi_shut_down = lambda: None
        smi.amdsmi_get_processor_handles = lambda: list(range(len(self.native)))
        smi.amdsmi_get_gpu_asic_info = self.asic_info
        smi.amdsmi_get_gpu_enumeration_info = self.enumeration
        smi.amdsmi_get_gpu_device_uuid = lambda handle: f"GPU-{handle}"
        smi.amdsmi_get_gpu_memory_total = lambda handle, kind: 16 << 30
        smi.amdsmi_topo_get_link_type = lambda a, b: {"hops": 1, "type": 2}
        smi.amdsmi_topo_get_numa_node_number = lambda handle: 0
        monkeypatch.setitem(sys.modules, "amdsmi", smi)
        monkeypatch.setattr(torch.version, "hip", "test")
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: self.initialized)
        monkeypatch.setattr(torch.cuda, "current_device", self.current_device)
        monkeypatch.setattr(torch.cuda, "set_device", self.set_device)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: len(self.runtime))
        monkeypatch.setattr(torch.cuda, "get_device_properties", self.properties)
        original_run = subprocess.run

        def run(args, **kwargs):
            if not self.run_real_probe and len(args) == 3 and "gcnArchName" in args[2]:
                self.probes.append((args, kwargs))
                if self.probe_failure is not None:
                    raise self.probe_failure
                return subprocess.CompletedProcess(
                    args, 0, stdout=json.dumps(self.probe_values), stderr=""
                )
            return original_run(args, **kwargs)

        monkeypatch.setattr(subprocess, "run", run)

    def asic_info(self, handle):
        self.smi_queries += 1
        return {
            "target_graphics_version": self.native[handle],
            "market_name": self.native[handle],
            "device_id": "0x0000",
        }

    def enumeration(self, handle):
        if self.hip_ids is None:
            raise RuntimeError("HIP identity unavailable")
        return {"hip_id": self.hip_ids[handle]}

    def current_device(self):
        assert self.initialized, "parent queried the runtime before initialization"
        return self.current

    def set_device(self, device):
        self.initialized = True
        self.current = device if isinstance(device, int) else torch.device(device).index

    def properties(self, device):
        assert self.initialized, "parent initialized HIP to discover architecture"
        index = device if isinstance(device, int) else torch.device(device).index
        if index is None:
            index = self.current
        self.runtime_requests.append(index)
        if self.runtime_failure is not None:
            raise self.runtime_failure
        return _Properties(self.runtime[index])


@pytest.fixture
def devices(monkeypatch):
    monkeypatch.setenv("NCCL_RAS_ENABLE", os.environ.get("NCCL_RAS_ENABLE", "0"))
    for name in tuple(os.environ):
        if name.startswith("HSA_OVERRIDE_GFX_VERSION") or name in (
            "CUDA_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "PYTORCH_ROCM_ARCH",
            "GPU_DEVICE_ORDINAL",
        ):
            monkeypatch.delenv(name, raising=False)
    hardware = _Devices(monkeypatch)
    from vllm.platforms import rocm_arch

    rocm_arch.refresh_gcn_arches()
    yield hardware
    hardware.initialized = False
    rocm_arch.refresh_gcn_arches()


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        ("gfx1030", "gfx1030"),
        ("gfx1030:sramecc-:xnack-", "gfx1030"),
        ("gfx90a:sramecc+:xnack-", "gfx90a"),
        ("gfx942", "gfx942"),
        ("gfx10300", ""),
        ("not-gfx1030", ""),
        ("gfx1030garbage", ""),
    ],
)
def test_architecture_report_requires_an_exact_token(devices, report, expected):
    from vllm.platforms.rocm_arch import get_gcn_arch

    devices.initialized = True
    devices.runtime = (report,)
    assert get_gcn_arch(0) == expected


def test_import_and_refresh_do_not_initialize_parent_hip(devices):
    from vllm.platforms import rocm_arch

    spec = importlib.util.spec_from_file_location(
        "_r2o_architecture_import_test", rocm_arch.__file__
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.refresh_gcn_arches() == ()
    assert module.get_gcn_arch() == "gfx1030"
    assert not devices.initialized
    assert devices.runtime_requests == []
    assert devices.probes == []


def test_platform_import_does_not_initialize_hip_when_inventory_is_unavailable(devices):
    from vllm.platforms import rocm

    devices.native = ()
    devices.probe_failure = OSError("isolated runtime unavailable")
    spec = importlib.util.spec_from_file_location(
        "vllm.platforms._r2o_import_test", rocm.__file__
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not module.on_gfx1030()
    assert module.RocmPlatform.get_device_capability(0) is None
    assert not devices.initialized and devices.runtime_requests == []


def test_stateless_inventory_uses_hip_identity_instead_of_smi_order(devices):
    from vllm.platforms.rocm_arch import get_gcn_arch

    devices.native = ("gfx942", "gfx1030")
    devices.hip_ids = (1, 0)
    assert get_gcn_arch(0) == "gfx1030"
    assert get_gcn_arch(1) == "gfx942"
    assert devices.probes == []


@pytest.mark.parametrize("mask", ["CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"])
def test_stateless_visibility_changes_do_not_reuse_another_device(
    devices, monkeypatch, mask
):
    from vllm.platforms.rocm_arch import get_gcn_arch

    monkeypatch.setenv(mask, "1,0")
    assert get_gcn_arch(0) == "gfx942"
    assert get_gcn_arch(1) == "gfx1030"
    monkeypatch.setenv(mask, "0")
    assert get_gcn_arch(0) == "gfx1030"
    assert get_gcn_arch(1) == ""
    monkeypatch.setenv(mask, "")
    assert get_gcn_arch() == ""
    assert not devices.initialized


def test_heterogeneous_inventory_without_hip_identity_uses_isolated_runtime(devices):
    from vllm.platforms.rocm_arch import get_gcn_arch

    devices.hip_ids = None
    devices.probe_values = ["gfx942", "gfx1030"]
    assert get_gcn_arch(0) == "gfx942"
    assert get_gcn_arch(1) == "gfx1030"
    assert len(devices.probes) == 1
    assert devices.runtime_requests == []


def test_homogeneous_inventory_does_not_need_an_enum_order_guess(devices):
    from vllm.platforms.rocm_arch import get_gcn_arch

    devices.native = ("gfx942", "gfx942")
    devices.hip_ids = None
    assert get_gcn_arch(1) == "gfx942"
    assert devices.probes == []


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("HSA_OVERRIDE_GFX_VERSION", "10.3.0"),
        ("HSA_OVERRIDE_GFX_VERSION", ""),
        ("HSA_OVERRIDE_GFX_VERSION_0", "9.0.6"),
        ("ROCR_VISIBLE_DEVICES", "1"),
        ("GPU_DEVICE_ORDINAL", "1"),
        ("HIP_VISIBLE_DEVICES", "GPU-selected"),
    ],
)
def test_ambiguous_or_overridden_identity_uses_actual_subprocess_report(
    devices, monkeypatch, name, value
):
    from vllm.platforms.rocm_arch import get_gcn_arch

    monkeypatch.setenv(name, value)
    devices.probe_values = ["gfx942:xnack-"]
    assert get_gcn_arch() == "gfx942"
    assert os.environ[name] == value
    assert not devices.initialized and devices.runtime_requests == []
    assert len(devices.probes) == 1
    args, options = devices.probes[0]
    assert args[0] == sys.executable
    assert options["env"][name] == value
    assert 0 < options["timeout"] <= 30


def test_hsa_change_invalidates_stateless_evidence_without_parsing_override(
    devices, monkeypatch
):
    from vllm.platforms.rocm_arch import get_gcn_arch

    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    devices.probe_values = ["gfx942"]
    assert get_gcn_arch() == "gfx942"
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "9.0.6")
    devices.probe_values = ["gfx1030"]
    assert get_gcn_arch() == "gfx1030"
    assert len(devices.probes) == 2


def test_gpu_device_ordinal_changes_invalidate_stateless_evidence(devices, monkeypatch):
    from vllm.platforms.rocm_arch import get_gcn_arch

    monkeypatch.setenv("GPU_DEVICE_ORDINAL", "0")
    devices.probe_values = ["gfx1030"]
    assert get_gcn_arch() == "gfx1030"
    monkeypatch.setenv("GPU_DEVICE_ORDINAL", "1")
    devices.probe_values = ["gfx942"]
    assert get_gcn_arch() == "gfx942"
    assert [options["env"]["GPU_DEVICE_ORDINAL"] for _, options in devices.probes] == [
        "0",
        "1",
    ]


def test_isolated_probe_initializes_child_before_counting_visible_devices(
    devices, monkeypatch, tmp_path
):
    from vllm.platforms.rocm_arch import get_gcn_arch

    (tmp_path / "torch.py").write_text(
        "from types import SimpleNamespace\n"
        "version = SimpleNamespace(hip='test')\n"
        "class Cuda:\n"
        "    initialized = False\n"
        "    def init(self):\n"
        "        self.initialized = True\n"
        "    def device_count(self):\n"
        "        if not self.initialized:\n"
        "            raise RuntimeError('device count sampled before HIP init')\n"
        "        return 1\n"
        "    def get_device_properties(self, index):\n"
        "        assert self.initialized and index == 0\n"
        "        return SimpleNamespace(gcnArchName='gfx942:xnack-')\n"
        "cuda = Cuda()\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1")
    devices.run_real_probe = True
    assert get_gcn_arch(0) == "gfx942"
    assert get_gcn_arch(1) == ""
    assert not devices.initialized and devices.runtime_requests == []


@pytest.mark.parametrize("failure", ["oserror", "timeout", "bad_output"])
def test_failed_isolated_probe_cannot_initialize_parent_as_fallback(
    devices, monkeypatch, failure
):
    from vllm.platforms import rocm
    from vllm.platforms.rocm_arch import get_gcn_arch

    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    if failure == "oserror":
        devices.probe_failure = OSError("probe unavailable")
    elif failure == "timeout":
        devices.probe_failure = subprocess.TimeoutExpired("probe", 30)
    else:
        devices.probe_values = {"architecture": "gfx1030"}
    assert get_gcn_arch() == ""
    assert not rocm.on_gfx1030()
    assert rocm.RocmPlatform.get_device_capability(0) is None
    assert not devices.initialized and devices.runtime_requests == []


def test_build_target_cannot_enable_gfx1030_on_other_hardware(devices, monkeypatch):
    from vllm.platforms import rocm
    from vllm.platforms.rocm_arch import get_gcn_arch

    monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx1030")
    devices.native = ("gfx942", "gfx942")
    assert get_gcn_arch() == "gfx942"
    assert not rocm.on_gfx1030()
    assert os.environ["PYTORCH_ROCM_ARCH"] == "gfx1030"


def test_requested_device_capability_does_not_inherit_device_zero(devices):
    from vllm.platforms import rocm

    devices.initialized = True
    assert tuple(rocm.RocmPlatform.get_device_capability(0)) == (10, 3)
    assert tuple(rocm.RocmPlatform.get_device_capability(1)) == (9, 4)


@pytest.mark.parametrize("device", [1, "cuda:1", torch.device("cuda:1")])
def test_explicit_device_does_not_follow_the_current_device(devices, device):
    from vllm.platforms.rocm_arch import get_gcn_arch

    devices.initialized = True
    assert get_gcn_arch(device) == "gfx942"
    assert get_gcn_arch() == "gfx1030"


def test_runtime_current_device_switch_preserves_mixed_architecture_isolation(devices):
    from vllm.platforms import rocm
    from vllm.platforms.rocm_arch import get_gcn_arch

    rocm.RocmPlatform.set_device(torch.device("cuda:0"))
    assert rocm.on_gfx1030()
    torch.cuda.set_device(1)
    assert get_gcn_arch() == "gfx942"
    assert not rocm.on_gfx1030() and rocm.on_gfx942()
    torch.cuda.set_device(0)
    assert rocm.on_gfx1030() and not rocm.on_gfx942()


@pytest.mark.parametrize("selected", [0, 1])
def test_fp8_cache_interpretation_uses_the_selected_device(devices, selected):
    from vllm.platforms.rocm import RocmPlatform

    devices.runtime = ("gfx1030:xnack-", "gfx942:sramecc+:xnack-")
    current = 1 - selected
    RocmPlatform.set_device(torch.device("cuda", current))
    formats = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    assert RocmPlatform.is_fp8_fnuz() == (current == 1)
    assert RocmPlatform.fp8_dtype() == formats[current]

    selected_device = torch.device("cuda", selected)
    assert RocmPlatform.is_fp8_fnuz(selected_device) == (selected == 1)
    selected_dtype = RocmPlatform.fp8_dtype(selected_device)
    assert selected_dtype == formats[selected]
    values = torch.tensor([1.0, -2.0, 4.0])
    cache_bytes = values.to(formats[selected]).view(torch.uint8)
    torch.testing.assert_close(
        cache_bytes.view(selected_dtype).float(), values, rtol=0, atol=0
    )
    assert not torch.equal(cache_bytes.view(RocmPlatform.fp8_dtype()).float(), values)


def test_paged_attention_same_shape_rechecks_the_current_architecture(devices):
    from vllm.platforms import rocm

    devices.runtime = ("gfx942", "gfx1030")
    rocm.RocmPlatform.set_device(torch.device("cuda:0"))
    arguments = (torch.float16, 128, 16, 4, 4096, 0, "auto")
    assert rocm.use_rocm_custom_paged_attention(*arguments)
    torch.cuda.set_device(1)
    assert not rocm.use_rocm_custom_paged_attention(*arguments)
    torch.cuda.set_device(0)
    assert rocm.use_rocm_custom_paged_attention(*arguments)


@pytest.mark.parametrize("selected", [0, 1])
def test_paged_attention_admission_uses_the_explicit_device(devices, selected):
    from vllm.platforms import rocm

    devices.runtime = ("gfx1030:sramecc-:xnack-", "gfx942:sramecc+:xnack-")
    rocm.RocmPlatform.set_device(torch.device("cuda", 1 - selected))
    selected_device = torch.device("cuda", selected)
    arguments = (torch.float16, 128, 16, 4, 4096, 0, "auto")
    supported = selected == 1
    assert (
        rocm.use_rocm_custom_paged_attention(*arguments, device=selected_device)
        == supported
    )
    assert rocm.use_rocm_custom_paged_attention(*arguments) != supported
    assert rocm.on_gfx1030(selected_device) != supported


@pytest.mark.parametrize("selected", [0, 1])
def test_rdna_predicates_use_the_explicit_device(devices, selected):
    from vllm.platforms import rocm

    devices.runtime = ("gfx942", "gfx1100")
    rocm.RocmPlatform.set_device(torch.device("cuda", 1 - selected))
    selected_device = torch.device("cuda", selected)
    expected = selected == 1
    assert rocm.on_gfx1x(selected_device) == expected
    assert rocm.on_rdna(selected_device) == expected
    assert rocm.on_gfx1x() != expected
    assert rocm.on_rdna() != expected


def test_cdna5_does_not_enter_the_gfx9_paged_attention_kernel(devices):
    from vllm.platforms import rocm

    devices.runtime = ("gfx1250",)
    rocm.RocmPlatform.set_device(torch.device("cuda:0"))
    assert rocm.on_cdna() and rocm.get_cdna_version() == 5
    assert not rocm.on_rdna()
    assert not rocm.use_rocm_custom_paged_attention(
        torch.float16, 128, 16, 4, 4096, 0, "auto"
    )


@pytest.mark.parametrize("runtime_arch", ["gfx1030", "gfx942"])
def test_initialized_runtime_report_wins_over_native_inventory_and_hsa_text(
    devices, monkeypatch, runtime_arch
):
    from vllm.platforms import rocm
    from vllm.platforms.rocm_arch import get_gcn_arch

    devices.initialized = True
    devices.native = ("gfx90a",)
    devices.runtime = (runtime_arch,)
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    assert get_gcn_arch() == runtime_arch
    assert rocm.on_gfx1030() == (runtime_arch == "gfx1030")
    assert devices.probes == [] and devices.smi_queries == 0
    assert os.environ["HSA_OVERRIDE_GFX_VERSION"] == "10.3.0"


@pytest.mark.parametrize(
    ("arch", "capability"),
    [
        ("gfx90a", (9, 0)),
        ("gfx942", (9, 4)),
        ("gfx950", (9, 5)),
        ("gfx1100", (11, 0)),
        ("gfx1201", (12, 0)),
        ("gfx1250", (12, 5)),
    ],
)
def test_stock_architectures_retain_their_own_capabilities(devices, arch, capability):
    from vllm.platforms import rocm

    devices.initialized = True
    devices.runtime = (arch,)
    assert not rocm.on_gfx1030()
    assert tuple(rocm.RocmPlatform.get_device_capability(0)) == capability


def test_refreshed_uniform_architecture_is_safe_in_fullgraph_compilation(devices):
    from vllm.platforms import rocm

    devices.runtime = ("gfx1030", "gfx1030")
    rocm.RocmPlatform.set_device(torch.device("cuda:1"))

    def operation(value):
        return value * 2 if rocm.on_gfx1030() else value + 1

    compiled = torch.compile(operation, backend="eager", fullgraph=True)
    inp = torch.arange(4, dtype=torch.float32)
    torch.testing.assert_close(compiled(inp), inp * 2, atol=0, rtol=0)
