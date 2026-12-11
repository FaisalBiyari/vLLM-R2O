# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""R2O startup policy tests, including independent host-native/build parsers."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_source(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "vllm" / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Import the exact registry and parser through the source-only build route.
# No package installation, vLLM initializer or policy-function mock is needed.
_parser = _load_source("_r2o_test_env_parser", "r2o_env.py")
_registry = _load_source("_r2o_test_env_registry", "envs.py")
envs = _registry
read_bool = _parser.read_bool

BOOL_DEFAULTS = {
    "VLLM_ROCM_GFX1030_CUSTOM_AR": False,
    "VLLM_ROCM_GFX1030_QUICK_REDUCE": False,
    "VLLM_ROCM_GFX1030_GPTQ_GRAPH": False,
    "VLLM_ROCM_GFX1030_WIDE_UA": False,
    "VLLM_ROCM_GFX1030_SPLITKV": False,
    "VLLM_ROCM_GFX1030_WVSPLITK": False,
    "VLLM_ROCM_GFX1030_WVSPLITK_EXT": True,
    "VLLM_ROCM_GFX1030_WVSPLITK_SINGLE": True,
    "VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS": False,
    "VLLM_ROCM_GFX1030_GDN_PREFILL_ALU": False,
    "VLLM_TRITON_FORCE_FIRST_CONFIG": False,
    "VLLM_ROCM_USE_SKINNY_GEMM": True,
    "VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16": True,
    "VLLM_RDNA2_PREFILL_DEBUG": False,
}
BOOLEANS = [
    ("1", True), (" True ", True), ("YES", True), ("on", True),
    ("0", False), (" False ", False), ("NO", False), ("off", False),
    ("", False), (" \t", False),
]
COMPONENTS = ["BACKEND", "QUICK_REDUCE", "GDN_DECODE", "GDN_PREFILL"]


@pytest.fixture(autouse=True)
def clean_policy(monkeypatch):
    envs.disable_envs_cache()
    for name in (
        *BOOL_DEFAULTS,
        "VLLM_ROCM_GFX1030_GDN_ALU",
        "VLLM_ROCM_GFX1030_WVSPLITK_EXT_MAX",
        "VLLM_ROCM_GFX1030_WVSPLITK_SINGLE_MAX",
        "VLLM_ROCM_GFX1030_WVSPLITK_CHUNK",
        "ALU_DISABLE",
        "ALU_PLATFORM_COMPAT_ONLY",
        "ALU_FORCE",
        "ALU_DISPATCH_DEBUG",
        "ALU_GEMM_DEBUG",
        "VLLM_BATCH_INVARIANT",
        *(f"ALU_DISABLE_{part}" for part in COMPONENTS),
        *(f"ALU_FORCE_{part}" for part in COMPONENTS),
    ):
        monkeypatch.delenv(name, raising=False)
    yield
    envs.disable_envs_cache()


@pytest.mark.parametrize("name", BOOL_DEFAULTS)
def test_defaults_and_explicit_values(monkeypatch, name):
    assert getattr(envs, name) is BOOL_DEFAULTS[name]
    assert not envs.is_set(name)
    for value, expected in BOOLEANS:
        monkeypatch.setenv(name, value)
        assert getattr(envs, name) is expected
        assert envs.is_set(name)
    for invalid in ("2", "-1", "maybe", "enable"):
        monkeypatch.setenv(name, invalid)
        with pytest.raises(ValueError, match=name):
            getattr(envs, name)


@pytest.mark.parametrize("value,expected", [(None, 0), ("2", 2), *[(v, int(b)) for v, b in BOOLEANS]])
def test_gdn_mode_is_not_a_boolean(monkeypatch, value, expected):
    name = "VLLM_ROCM_GFX1030_GDN_ALU"
    if value is not None:
        monkeypatch.setenv(name, value)
    assert envs.VLLM_ROCM_GFX1030_GDN_ALU == expected
    monkeypatch.setenv(name, "3")
    with pytest.raises(ValueError, match=name):
        getattr(envs, name)


@pytest.mark.parametrize(
    "name,default,low,high",
    [
        ("VLLM_ROCM_GFX1030_WVSPLITK_EXT_MAX", 25, 5, 25),
        ("VLLM_ROCM_GFX1030_WVSPLITK_SINGLE_MAX", 23, 5, 25),
        ("VLLM_ROCM_GFX1030_WVSPLITK_CHUNK", 12, 2, 25),
    ],
)
def test_wvsplitk_limits_are_typed_and_bounded(monkeypatch, name, default, low, high):
    assert getattr(envs, name) == default
    for value in (low, high):
        monkeypatch.setenv(name, f" {value} ")
        assert getattr(envs, name) == value
    for invalid in ("", "true", "3.5", str(low - 1), str(high + 1), "9" * 5000):
        monkeypatch.setenv(name, invalid)
        with pytest.raises(ValueError, match=name):
            getattr(envs, name)


@pytest.mark.parametrize("component", COMPONENTS)
def test_alu_precedence_and_component_isolation(monkeypatch, component):
    monkeypatch.setenv("ALU_FORCE", "1")
    monkeypatch.setenv(f"ALU_FORCE_{component}", "1")
    assert envs.r2o_alu_disabled_reason(component) is None
    flag = f"ALU_DISABLE_{component}"
    # Unknown nonempty companion values remain true for backward compatibility.
    for value in ("yes", "1", "unknown"):
        monkeypatch.setenv(flag, value)
        assert envs.r2o_alu_disabled_reason(component) == flag
    for other in COMPONENTS:
        if other != component:
            assert envs.r2o_alu_disabled_reason(other) is None
    monkeypatch.setenv("ALU_PLATFORM_COMPAT_ONLY", "on")
    assert envs.r2o_alu_disabled_reason(component) == "ALU_PLATFORM_COMPAT_ONLY"
    monkeypatch.setenv("ALU_DISABLE", " true ")
    assert envs.r2o_alu_disabled_reason(component) == "ALU_DISABLE"
    monkeypatch.setenv("ALU_DISABLE", "False")
    monkeypatch.setenv("ALU_PLATFORM_COMPAT_ONLY", "")
    monkeypatch.setenv(flag, "off")
    assert envs.r2o_alu_disabled_reason(component) is None
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    assert envs.r2o_alu_disabled_reason(component) == "VLLM_BATCH_INVARIANT"


@pytest.mark.parametrize("name", ["ALU_DISPATCH_DEBUG", "ALU_GEMM_DEBUG"])
def test_debug_flags_honor_explicit_off(monkeypatch, name):
    for value, expected in BOOLEANS:
        monkeypatch.setenv(name, value)
        assert getattr(envs, name) is expected


@pytest.fixture(scope="module")
def native_bool_probe(tmp_path_factory):
    compiler = shutil.which("c++")
    cmake = shutil.which("cmake")
    if not compiler or not cmake:
        pytest.skip("requires host C++ compiler and CMake")
    if not (ROOT / "csrc/rocm/r2o_env.h").is_file():
        pytest.skip("requires source checkout")
    root = tmp_path_factory.mktemp("r2o-bool")
    source = root / "probe.cpp"
    source.write_text(
        '#include "csrc/rocm/r2o_env.h"\n'
        '#include <iostream>\n'
        'int main() { try { std::cout << vllm::rocm::read_env_bool("R2O_BOOL", true); }'
        ' catch (const std::invalid_argument& e) { std::cerr << e.what(); return 2; } }\n'
    )
    binary = root / "probe"
    subprocess.run(
        [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT),
         str(source), "-o", str(binary)],
        check=True, capture_output=True, text=True,
    )
    script = root / "probe.cmake"
    script.write_text(
        f'include("{ROOT / "cmake/r2o_env.cmake"}")\n'
        'r2o_read_env_bool(R2O_BOOL ON value)\n'
        'message(STATUS "RESULT=${value}")\n'
    )
    return [str(binary)], [cmake, "-P", str(script)]


@pytest.mark.parametrize("value,expected", [(None, True), *BOOLEANS, ("2", None), ("maybe", None)])
def test_native_build_and_python_boolean_agree(monkeypatch, native_bool_probe, value, expected):
    monkeypatch.delenv("R2O_BOOL", raising=False)
    if value is not None:
        monkeypatch.setenv("R2O_BOOL", value)
    native, cmake = native_bool_probe
    results = [subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
               for cmd in (native, cmake)]
    if expected is None:
        with pytest.raises(ValueError, match="R2O_BOOL"):
            read_bool("R2O_BOOL", True)
        for result in results:
            assert result.returncode != 0 and "R2O_BOOL" in result.stderr
    else:
        assert read_bool("R2O_BOOL", True) is expected
        assert results[0].returncode == results[1].returncode == 0
        assert results[0].stdout == str(int(expected))
        assert f"RESULT={'ON' if expected else 'OFF'}" in results[1].stdout


def test_rdna2_decode_never_dumps_tensor_data_or_pointers(monkeypatch):
    """Exercise the real dispatcher without importing Torch or vLLM."""
    import ast
    from types import SimpleNamespace
    from unittest.mock import Mock, call as unittest_call

    source = ROOT / "vllm/model_executor/kernels/linear/mixed_precision/rdna2_w4a16.py"
    tree = ast.parse(source.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ("_rdna2_w4a16_select_kernel", "_rdna2_w4a16_gemm")]
    assert len(functions) == 2
    kernel = Mock(return_value=object())
    ns = {"torch": SimpleNamespace(Tensor=object),
          "ops": SimpleNamespace(gptq_gemm_rdna2=kernel), "os": os,
          "open": Mock(side_effect=AssertionError("unsafe tensor dump"))}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), ns)
    x = Mock()
    x.size.side_effect = lambda dim: (1, 4096)[dim]
    weights = [object() for _ in range(4)]
    for value in ("1", "0", "true", "off"):
        monkeypatch.setenv("VLLM_W4A16_PTR_DEBUG", value)
        assert ns["_rdna2_w4a16_gemm"](x, *weights, 4096, 128) is kernel.return_value
        kernel.assert_called_with(x, *weights, False)
    ns["open"].assert_not_called()
    assert x.method_calls == [call for _ in range(4)
                              for call in (unittest_call.size(0), unittest_call.size(1))]


@pytest.mark.parametrize(
    "rocm,arch,wide,head,q_len,gqa,use_3d,expected_wide,expected_waves",
    [
        (True, "gfx1030", True, 256, 512, 6, False, True, False),
        (True, "gfx1030", False, 256, 512, 6, False, False, False),
        (True, "gfx1030", True, 256, 511, 6, False, False, False),
        (True, "gfx1030", True, 256, 1, 6, True, False, True),
        (True, "gfx1030", True, 128, 512, 6, True, False, False),
        (True, "gfx1030", True, 256, 512, 17, True, False, False),
        (True, "gfx1032", True, 256, 512, 6, True, False, False),
        (True, "gfx90a", True, 256, 512, 6, True, False, False),
        (True, "gfx942", True, 256, 512, 6, True, False, False),
        (True, "gfx1100", True, 256, 512, 6, True, False, False),
        (True, "", True, 256, 512, 6, True, False, False),
        (False, "gfx1030", True, 256, 512, 6, True, False, False),
    ],
)
def test_unified_attention_local_tuning_uses_query_device(
    monkeypatch, rocm, arch, wide, head, q_len, gqa, use_3d,
    expected_wide, expected_waves,
):
    """Execute real dispatch predicates without importing GPU modules."""
    import ast
    from types import SimpleNamespace
    from unittest.mock import Mock

    path = ROOT / "vllm/v1/attention/ops/triton_unified_attention.py"
    tree = ast.parse(path.read_text())
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_is_gfx1030_attention_device")
    dispatch = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "unified_attention")
    selected = [n for n in dispatch.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id in
                        ("is_gfx1030", "tuned_gfx1030_long_prefill")
                        for t in n.targets)]
    assert len(selected) == 2
    waves = [n for n in dispatch.body if isinstance(n, ast.If)
             and any(isinstance(t, ast.Constant) and t.value == "waves_per_eu"
                     for t in ast.walk(n))]
    assert len(waves) == 1
    device = object()
    # Deliberately return True for an unspecified/default device to catch
    # regressions to device-zero/current-device selection.
    check = Mock(side_effect=lambda d=None: True if d is None else arch == "gfx1030")
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm",
                        SimpleNamespace(on_gfx1030=check))
    ns = {"current_platform": SimpleNamespace(is_rocm=lambda: rocm),
          "envs": SimpleNamespace(VLLM_ROCM_GFX1030_WIDE_UA=wide),
          "q": SimpleNamespace(device=device), "head_size": head,
          "max_seqlen_q": q_len, "num_queries_per_kv": gqa,
          "use_3d": use_3d, "launch_kwargs": {}}
    exec(compile(ast.Module(body=[helper, *selected, *waves], type_ignores=[]),
                 str(path), "exec"), ns)
    assert ns["tuned_gfx1030_long_prefill"] is expected_wide
    assert ns["launch_kwargs"] == ({"waves_per_eu": 4} if expected_waves else {})
    if rocm:
        check.assert_called_once_with(device)
    else:
        check.assert_not_called()


@pytest.mark.parametrize("index,current,expected", [(0, 1, 0), (1, 0, 1), (None, 1, 1)])
def test_skinny_gemm_cu_and_arch_use_same_owning_ordinal(monkeypatch, index, current, expected):
    import ast
    from types import SimpleNamespace
    from unittest.mock import Mock

    path = ROOT / "vllm/model_executor/layers/utils.py"
    tree = ast.parse(path.read_text())
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_rocm_skinny_device_info")
    arch = Mock(side_effect=lambda i: ("gfx1030", "gfx90a")[i])
    cu = Mock(side_effect=lambda i: (60, 110)[i])
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm_arch",
                        SimpleNamespace(get_gcn_arch=arch))
    ns = {"torch": SimpleNamespace(device=object,
             cuda=SimpleNamespace(current_device=lambda: current)),
          "num_compute_units": cu}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(path), "exec"), ns)
    assert ns["_rocm_skinny_device_info"](SimpleNamespace(index=index)) == (
        ("gfx1030", "gfx90a")[expected], (60, 110)[expected])
    arch.assert_called_once_with(expected)
    cu.assert_called_once_with(expected)


@pytest.mark.parametrize("xptr,wptr,contig,elems,alignment,expected", [
    (16, 32, True, 100, 16, True),
    (20, 32, True, 100, 16, False),
    (20, 32, True, 100, 4, True),
    (16, 34, True, 100, 4, False),
    (16, 32, False, 100, 16, False),
    (16, 32, True, 2**31, 16, False),
])
def test_skinny_vector_load_guards(xptr, wptr, contig, elems, alignment, expected):
    import ast
    from types import SimpleNamespace

    path = ROOT / "vllm/model_executor/layers/utils.py"
    tree = ast.parse(path.read_text())
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_skinny_vector_layout_permits")
    ns = {}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(path), "exec"), ns)
    x = SimpleNamespace(is_contiguous=lambda: contig, data_ptr=lambda: xptr,
                        numel=lambda: elems)
    w = SimpleNamespace(is_contiguous=lambda: True, data_ptr=lambda: wptr,
                        numel=lambda: 100)
    assert ns["_skinny_vector_layout_permits"](x, w, alignment) is expected


def test_native_skinny_shape_arithmetic_without_gpu(tmp_path):
    compiler = shutil.which("g++")
    assert compiler is not None
    src = tmp_path / "shape.cpp"
    src.write_text(
        '#include "csrc/rocm/r2o_skinny_shape.h"\n'
        'using namespace vllm::rocm;\n'
        'int main() {\n'
        '  if (!llmm1_shape_valid(64,8192,1,4)) return 1;\n'
        '  if (llmm1_shape_valid(63,128,1,4) || llmm1_shape_valid(64,0,1,4) ||\n'
        '      llmm1_shape_valid(64,129,1,4) || llmm1_shape_valid(64,8200,1,4) ||\n'
        '      llmm1_shape_valid(64,128,2,4) || llmm1_shape_valid(64,128,1,0) ||\n'
        '      llmm1_shape_valid(2147483644LL,8192,1,4)) return 2;\n'
        '  if (!wvsplitkrc_shape_valid(16,64,1024,4,110)) return 3;\n'
        '  if (wvsplitkrc_shape_valid(1,64,1024,4,110) ||\n'
        '      wvsplitkrc_shape_valid(129,64,1024,4,110) ||\n'
        '      wvsplitkrc_shape_valid(16,65,1024,4,110) ||\n'
        '      wvsplitkrc_shape_valid(16,64,1023,4,110) ||\n'
        '      wvsplitkrc_shape_valid(16,64,1024,0,110) ||\n'
        '      wvsplitkrc_shape_valid(16,64,1024,111,110) ||\n'
        '      wvsplitkrc_shape_valid(16,2147483632LL,1024,4,110)) return 4;\n'
        '  return 0; }\n'
    )
    binary = tmp_path / "shape"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-I", str(ROOT), str(src), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize("capturing", [True, False])
def test_wvsplitkrc_capture_checks_owning_device(capturing):
    import ast
    from contextlib import contextmanager
    from types import SimpleNamespace

    path = ROOT / "vllm/model_executor/layers/utils.py"
    helper = next(n for n in ast.parse(path.read_text()).body
                  if isinstance(n, ast.FunctionDef) and n.name == "_wvsplitkrc_eager")
    calls = []
    owner = object()

    @contextmanager
    def guard(device):
        calls.append(device)
        yield

    ns = {"torch": SimpleNamespace(device=object, cuda=SimpleNamespace(
        device=guard, is_current_stream_capturing=lambda: capturing))}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(path), "exec"), ns)
    assert ns["_wvsplitkrc_eager"](owner) is not capturing
    assert calls == [owner]


@pytest.mark.parametrize("transport,layout,copies", [
    ("torch", "aligned", 1), ("torch", "strided", 1),
    ("torch", "offset", 1), ("pynccl", "aligned", 0),
    ("pynccl", "strided", 1), ("pynccl", "offset", 1),
])
def test_rccl_normalization_copy_budget(transport, layout, copies):
    import ast
    from types import SimpleNamespace

    path = ROOT / "vllm/distributed/device_communicators/cuda_communicator.py"
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == "CudaCommunicator")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
               and n.name in ("_rocm_all_reduce", "_rccl_all_reduce")]
    assert len(methods) == 2
    allocations = []
    submitted = []

    class Tensor:
        def __init__(self, layout):
            self.layout = layout

        def contiguous(self):
            if self.layout == "strided":
                allocations.append("contiguous")
                return Tensor("aligned")
            return self

        def clone(self, **kwargs):
            if kwargs:
                assert kwargs == {"memory_format": "contiguous"}
            allocations.append("clone")
            return Tensor("aligned")

        def data_ptr(self):
            return 18 if self.layout == "offset" else 32

    def submit(tensor, **kwargs):
        assert tensor.layout == "aligned"
        submitted.append(tensor)
        return Tensor("aligned")

    ns = {"torch": SimpleNamespace(Tensor=Tensor, contiguous_format="contiguous"),
          "dist": SimpleNamespace(all_reduce=submit)}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), ns)
    comm = SimpleNamespace(_r2o_batch_invariant=False, qr_comm=None,
                           _r2o_fallback=transport, device_group=object(),
                           pynccl_comm=SimpleNamespace(disabled=False, all_reduce=submit))
    comm._rccl_all_reduce = lambda inp: ns["_rccl_all_reduce"](comm, inp)
    original = Tensor(layout)
    result = ns["_rocm_all_reduce"](comm, original)
    assert len(submitted) == 1
    assert len(allocations) == copies
    assert result is not original
    if transport == "torch":
        assert submitted[0] is result
        assert submitted[0] is not original
        assert allocations == ["clone"]
    assert original.layout == layout


def test_setup_source_loader_without_installed_vllm(tmp_path):
    """Reproduce setup.py's real direct loader in a clean isolated interpreter."""
    code = r"""
import ast
import importlib.util
import os
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
assert importlib.util.find_spec("vllm") is None
tree = ast.parse((root / "setup.py").read_bytes())
loader = [n for n in tree.body if isinstance(n, ast.FunctionDef)
          and n.name == "load_module_from_path"]
assert len(loader) == 1
exec(compile(ast.Module(body=loader, type_ignores=[]), "setup.py", "exec"))
envs = load_module_from_path("envs", root / "vllm" / "envs.py")
assert "vllm" not in sys.modules
assert "vllm.r2o_env" not in sys.modules
assert "torch" not in sys.modules
os.environ["VLLM_TARGET_DEVICE"] = "rocm"
assert envs.VLLM_TARGET_DEVICE == "rocm"
os.environ["VLLM_ROCM_GFX1030_GDN_ALU"] = "2"
assert envs.VLLM_ROCM_GFX1030_GDN_ALU == 2
os.environ["VLLM_ROCM_GFX1030_WIDE_UA"] = "maybe"
try:
    envs.VLLM_ROCM_GFX1030_WIDE_UA
except ValueError:
    pass
else:
    raise AssertionError("invalid boolean accepted")
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", code, str(ROOT)],
        cwd=tmp_path, check=True, timeout=20,
    )


def test_runtime_package_import_keeps_normal_policy(tmp_path):
    code = r"""
import importlib
import pathlib
import sys
import types

root = pathlib.Path(sys.argv[1])
# Do not execute the heavyweight package initializer in this CPU-only test.
pkg = types.ModuleType("vllm")
pkg.__path__ = [str(root / "vllm")]
sys.modules["vllm"] = pkg
registry = importlib.import_module("vllm.envs")
policy = importlib.import_module("vllm.r2o_env")
assert registry.read_bool is policy.read_bool
assert registry.read_bounded_int is policy.read_bounded_int
assert registry.read_gdn_decode_mode is policy.read_gdn_decode_mode
assert "_r2o_build_env_policy" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", code, str(ROOT)],
        cwd=tmp_path, check=True, timeout=20,
    )
