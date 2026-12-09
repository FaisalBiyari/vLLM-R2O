# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only regression tests of the scoped R2O Triton selection contract."""

import ast
import importlib.util
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def policy(monkeypatch):
    # Import the exact production module without importing vLLM or HIP.
    flags = NS(
        VLLM_TRITON_FORCE_FIRST_CONFIG=True,
        VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS=True,
        VLLM_BATCH_INVARIANT=False,
    )
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "vllm", NS(envs=flags))
        m.setitem(sys.modules, "vllm.logger", NS(init_logger=logging.getLogger))
        spec = importlib.util.spec_from_file_location(
            "r2o_selection", ROOT / "vllm/triton_utils/force_first_config.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class Config:
    def __init__(self, kwargs=None, warps=4, stages=3):
        self.kwargs = kwargs or {}
        self.num_warps = warps
        self.num_stages = stages
        self.num_ctas = 1
        self.maxnreg = self.ir_override = self.pre_hook = None

    def all_kwargs(self):
        return {
            **self.kwargs, "num_warps": self.num_warps,
            "num_stages": self.num_stages, "num_ctas": self.num_ctas,
        }


@pytest.fixture
def selection(policy, monkeypatch):
    state = NS(key=(0, "gfx1030", "fp16", 64), capturing=False, ready=True,
               rejected=set(), calls=[], error=None, stock=0)

    def stock(*args, **kwargs):
        state.stock += 1
        return "stock"

    def launch(*args, **kwargs):
        state.calls.append(("launch", kwargs["num_warps"]))
        if state.error is not None:
            raise state.error
        return "ok"

    def preflight(fn, args, kwargs, config, warp_size):
        state.calls.append(("preflight", config.num_warps))
        return config.num_warps not in state.rejected

    tuner = NS(
        run=stock, fn=NS(run=launch, pre_run_hooks=[]),
        configs=[Config(warps=2), Config(warps=1)],
        arg_names=["x", "N"],
        user_defined_pre_hook=False, user_defined_post_hook=False,
        reset_to_zero=[], restore_value=[], early_config_prune=None,
        perf_model=None, best_config=None,
    )
    selector = policy._Selector(tuner, ("cumsum", "chunk_local_cumsum_scalar_kernel"))
    monkeypatch.setattr(policy, "_stock_runtime_required", lambda: False)
    monkeypatch.setattr(
        policy, "_launch_context",
        lambda args, kwargs: (state.key, state.capturing, 32),
    )
    monkeypatch.setattr(policy, "_ready_for_capture", lambda *args: state.ready)
    monkeypatch.setattr(policy, "_preflight", preflight)
    return selector, state


def test_all_six_static_signatures_and_exact_identity(policy):
    assert len(policy._GDN_WINNERS) == 6
    for identity, (kwargs, warps, stages) in policy._GDN_WINNERS.items():
        signatures = tuple(policy._config_signature(c) for c in (
            Config(kwargs, warps + 1, stages), Config(kwargs, warps, stages)
        ))
        assert policy._candidate_order(identity, signatures, True) == [1, 0]
        assert policy._candidate_order(identity, signatures, False) == [0, 1]
        assert policy._candidate_order(identity, signatures[:1], True) == [0]
        assert policy._candidate_order(identity, signatures + signatures[1:], True) == [0, 1, 2]
        fn = NS(__module__=policy._PREFIX + identity[0], __qualname__=identity[1])
        assert policy._kernel_identity(fn) == identity
        fn.__module__ = "unrelated"
        assert policy._kernel_identity(fn) is None
        fn.__module__ = policy._PREFIX + identity[0]
        fn.__qualname__ = "nested." + identity[1]
        assert policy._kernel_identity(fn) is None


def test_exact_source_annotations(policy):
    for module, name in policy._GDN_WINNERS:
        path = ROOT / ("vllm/third_party/flash_linear_attention/ops/" + module + ".py")
        source = ast.parse(path.read_text())
        annotated = [
            n.name for n in ast.walk(source) if isinstance(n, ast.FunctionDef)
            and any(isinstance(d, ast.Call) and isinstance(d.func, ast.Name)
                    and d.func.id == "r2o_autotune" for d in n.decorator_list)
        ]
        assert annotated == [name]
    init = (ROOT / "vllm/triton_utils/__init__.py").read_text()
    assert "_install_force_first_config" not in init


@pytest.mark.parametrize("build,expected", [
    ("3.8.0+git669b31ac.rocm10.0.0", True),
    ("3.8.0+git669b31ac.rocm10.1.0", True),
    ("3.8.0", False),
    ("3.9.0+git669b31ac.rocm10.1.0", False),
    ("3.8.0+gitdeadbeef.rocm10.0.0", False),
])
def test_version_gate(policy, monkeypatch, build, expected):
    monkeypatch.setattr(policy, "version", lambda name: build)
    assert policy._supported_triton() is expected


@pytest.mark.parametrize("force,static,expected", [
    (False, False, "stock"), (False, True, "stock"),
    (True, False, 2), (True, True, 1),
])
def test_independent_flag_combinations(policy, selection, force, static, expected):
    selector, state = selection
    policy.envs.VLLM_TRITON_FORCE_FIRST_CONFIG = force
    policy.envs.VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS = static
    result = selector.run()
    if expected == "stock":
        assert result == "stock" and not state.calls
    else:
        assert result == "ok"
        assert state.calls == [("preflight", expected), ("launch", expected)]


def test_preflight_rejection_then_single_launch_and_cache(selection):
    selector, state = selection
    state.rejected.add(1)
    assert selector.run() == "ok"
    assert state.calls == [("preflight", 1), ("preflight", 2), ("launch", 2)]
    state.calls.clear()
    assert selector.run() == "ok"
    assert state.calls == [("launch", 2)]
    assert selector.tuner.best_config is selector.tuner.configs[0]


def test_all_rejected_never_launch_or_benchmark(selection):
    selector, state = selection
    state.rejected.update((1, 2))
    with pytest.raises(RuntimeError, match="no valid"):
        selector.run()
    assert state.calls == [("preflight", 1), ("preflight", 2)]
    assert not selector.cache and state.stock == 0


def test_launch_error_is_not_retried_or_cached(selection):
    selector, state = selection
    state.error = RuntimeError("launch failed after submission")
    with pytest.raises(RuntimeError, match="after submission"):
        selector.run()
    assert state.calls == [("preflight", 1), ("launch", 1)]
    assert not selector.cache and state.stock == 0


def test_cache_isolated_by_device_shape_dtype_flags_and_configs(policy, selection):
    selector, state = selection
    selector.run()
    for key in ((1, "gfx1030", "fp16", 64), (1, "gfx1030", "bf16", 64),
                (1, "gfx1030", "bf16", 65)):
        state.key = key
        selector.run()
    policy.envs.VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS = False
    selector.run()
    selector.tuner.configs.reverse()
    selector.run()
    assert len(selector.cache) == 6
    assert sum(kind == "preflight" for kind, _ in state.calls) == 6


def test_capture_requires_warm_selection_and_exact_loaded_specialization(selection):
    selector, state = selection
    state.capturing = True
    with pytest.raises(RuntimeError, match="cold configuration"):
        selector.run()
    assert not state.calls
    state.capturing = False
    selector.run()
    state.capturing = True
    state.ready = False
    with pytest.raises(RuntimeError, match="specialization is not loaded"):
        selector.run()
    state.ready = True
    state.calls.clear()
    assert selector.run() == "ok"
    assert state.calls == [("launch", 1)]


@pytest.mark.parametrize("attr,value", [
    ("user_defined_pre_hook", True), ("user_defined_post_hook", True),
    ("reset_to_zero", ["x"]), ("restore_value", ["x"]),
    ("early_config_prune", lambda *args: []), ("perf_model", lambda *args: 0),
])
def test_custom_tuner_contract_delegates_to_stock(selection, attr, value):
    selector, state = selection
    setattr(selector.tuner, attr, value)
    assert selector.run() == "stock" and not state.calls


def test_unsupported_runtime_hooks_architecture_and_config(policy, selection, monkeypatch):
    selector, state = selection
    policy.envs.VLLM_BATCH_INVARIANT = True
    assert selector.run() == "stock"
    policy.envs.VLLM_BATCH_INVARIANT = False
    selector.tuner.fn.pre_run_hooks.append(lambda: None)
    assert selector.run() == "stock"
    selector.tuner.fn.pre_run_hooks.clear()
    selector.tuner.configs[0].pre_hook = lambda args: None
    assert selector.run() == "stock"
    selector.tuner.configs[0].pre_hook = None
    with monkeypatch.context() as m:
        m.setattr(policy, "_launch_context", lambda *args: None)
        assert selector.run() == "stock"
    monkeypatch.setattr(policy, "_stock_runtime_required", lambda: True)
    assert selector.run() == "stock"
    assert not state.calls


def test_bounded_cache_and_fork_reset(policy, selection, monkeypatch):
    selector, state = selection
    monkeypatch.setattr(policy, "_CACHE_LIMIT", 2)
    for i in range(4):
        state.key = (0, "gfx1030", i)
        selector.run()
    assert len(selector.cache) == 2
    old_lock = selector.lock
    # Change simulated process identity once, not on each getpid call.
    new_pid = selector.pid + 1
    monkeypatch.setattr(policy.os, "getpid", lambda: new_pid)
    selector.run()
    assert len(selector.cache) == 1 and selector.lock is not old_lock


def test_concurrent_same_signature_preflights_once(selection):
    selector, state = selection
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(lambda _: selector.run(), range(16))) == ["ok"] * 16
    assert state.calls.count(("preflight", 1)) == 1
    assert state.calls.count(("launch", 1)) == 16


def test_real_context_key_and_cross_device_rejection(policy, monkeypatch):
    class Tensor:
        def __init__(self):
            self.device = NS(type="cuda", index=0)
            self.dtype = "fp16"
            self.shape = (4, 64)
            self.strides = (64, 1)
            self.ptr = 4096

        def stride(self):
            return self.strides

        def data_ptr(self):
            return self.ptr

    x = Tensor()
    target = NS(backend="hip", arch="gfx1030", warp_size=32)
    cuda = NS(is_initialized=lambda: True, current_device=lambda: 0,
              is_current_stream_capturing=lambda: False)
    knobs = NS(runtime=NS(debug=False), compilation=NS(instrumentation_mode=""))
    monkeypatch.setitem(sys.modules, "torch", NS(Tensor=Tensor, version=NS(hip="10.1"), cuda=cuda))
    monkeypatch.setitem(sys.modules, "triton", NS(knobs=knobs))
    monkeypatch.setitem(sys.modules, "triton.runtime.driver",
                        NS(driver=NS(active=NS(get_current_target=lambda: target))))
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm_arch",
                        NS(get_gcn_arch=lambda device: "gfx1030"))

    def key():
        return policy._launch_context((x, 64), {"grid": (1,), "N": 32})[0]

    seen = {key()}
    for name, value in (("shape", (8, 64)), ("dtype", "bf16"),
                        ("strides", (1, 8)), ("ptr", 4100)):
        setattr(x, name, value)
        seen.add(key())
    assert len(seen) == 5
    assert key() != policy._launch_context((x, 65), {"grid": (1,), "N": 32})[0]
    x.device.index = 1
    assert policy._launch_context((x,), {"grid": (1,)}) is None
    x.device.index = 0
    target.arch = "gfx90a"
    assert policy._launch_context((x,), {"grid": (1,)}) is None
    cuda.is_initialized = lambda: False
    assert policy._launch_context((x,), {"grid": (1,)}) is None


def test_compile_only_preflight_never_invokes_launcher(policy, monkeypatch):
    class OutOfResources(Exception):
        pass

    class CompileTimeAssertionFailure(Exception):
        pass

    class CompiledKernel:
        function = object()
        metadata = NS(num_warps=4)
        n_max_threads = 256

        @property
        def run(self):
            def forbidden(*args):
                raise AssertionError("preflight must never execute the launcher")
            return forbidden

    monkeypatch.setitem(sys.modules, "triton.compiler.compiler", NS(CompiledKernel=CompiledKernel))
    monkeypatch.setitem(sys.modules, "triton.compiler.errors",
                        NS(CompileTimeAssertionFailure=CompileTimeAssertionFailure))
    monkeypatch.setitem(sys.modules, "triton.runtime.errors", NS(OutOfResources=OutOfResources))
    compiled = CompiledKernel()

    def run(*args, **kwargs):
        assert kwargs["warmup"] is True
        return compiled

    fn = NS(run=run)
    assert policy._preflight(fn, (), {"grid": (1,), "warmup": False}, Config(), 32)
    compiled.function = None
    assert not policy._preflight(fn, (), {"grid": (1,)}, Config(), 32)

    def fail(*args, **kwargs):
        raise OutOfResources()

    fn.run = fail
    assert not policy._preflight(fn, (), {}, Config(), 32)

    def unexpected(*args, **kwargs):
        raise RuntimeError("compiler bug")

    fn.run = unexpected
    with pytest.raises(RuntimeError, match="compiler bug"):
        policy._preflight(fn, (), {}, Config(), 32)


def test_scoped_decorator_does_not_modify_class(policy, monkeypatch):
    class JITFunction:
        def __init__(self, module, name):
            self.base = NS(__module__=module, __qualname__=name)

    class Autotuner:
        def __init__(self, fn):
            self.fn = fn
            self.base_fn = fn.base

        def run(self, *args, **kwargs):
            return "stock"

    stock = Autotuner.run
    monkeypatch.setitem(sys.modules, "triton.runtime.autotuner", NS(Autotuner=Autotuner))
    monkeypatch.setitem(sys.modules, "triton.runtime.jit", NS(JITFunction=JITFunction))
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", NS(
        triton=NS(autotune=lambda **options: Autotuner),
    ))
    monkeypatch.setattr(policy, "_supported_triton", lambda: True)
    fn = JITFunction(policy._PREFIX + "cumsum", "chunk_local_cumsum_scalar_kernel")
    decorate = policy.r2o_autotune(configs=[], key=[])
    assert isinstance(decorate(fn).run.__self__, policy._Selector)
    assert Autotuner.run is stock
    assert decorate(JITFunction("other", fn.base.__qualname__)).run.__func__ is stock
    assert policy.r2o_autotune(configs=[], key=[], pre_hook=lambda: None)(fn).run.__func__ is stock
    policy.envs.VLLM_TRITON_FORCE_FIRST_CONFIG = False
    assert decorate(fn).run.__func__ is stock
    policy.envs.VLLM_TRITON_FORCE_FIRST_CONFIG = True
    monkeypatch.setattr(policy, "_supported_triton", lambda: False)
    assert decorate(fn).run.__func__ is stock


def test_empty_amd_hook_chains_are_not_truthy_vetoes(policy, monkeypatch):
    # The pinned AMD HookChain has no __bool__ or __len__.
    runtime = NS(interpret=False, jit_cache_hook=None, jit_post_compile_hook=None,
                 add_stages_inspection_hook=None, kernel_load_start_hook=NS(calls=[]),
                 kernel_load_end_hook=NS(calls=[]))
    compilation = NS(listener=None, override=False, always_compile=False)
    knobs = NS(runtime=runtime, compilation=compilation, autotuning=NS(listener=None))
    active = NS(get=lambda: None)
    monkeypatch.setitem(sys.modules, "triton", NS(knobs=knobs))
    monkeypatch.setitem(sys.modules, "triton.runtime._async_compile", NS(active_mode=active))
    assert not policy._stock_runtime_required()
    runtime.kernel_load_start_hook.calls.append(object())
    assert policy._stock_runtime_required()
    runtime.kernel_load_start_hook.calls.clear()
    active.get = lambda: object()
    assert policy._stock_runtime_required()


def test_exact_jit_cache_check_does_not_compile(policy, monkeypatch):
    class CompiledKernel:
        function = object()
        metadata = NS(num_warps=4)
        n_max_threads = 256

    kernel = CompiledKernel()
    knobs = NS(runtime=NS(debug=True), compilation=NS(instrumentation_mode="trace"))
    monkeypatch.setitem(sys.modules, "triton", NS(knobs=knobs))
    monkeypatch.setitem(sys.modules, "triton.compiler.compiler", NS(CompiledKernel=CompiledKernel))
    monkeypatch.setitem(sys.modules, "triton.runtime.jit",
                        NS(compute_cache_key=lambda cache, spec, options: (tuple(spec), options)))

    def binder(*args, **kwargs):
        assert args == (64,)
        assert kwargs["debug"] is True
        assert kwargs["instrumentation_mode"] == "trace"
        assert "grid" not in kwargs and "warmup" not in kwargs
        return {}, [kwargs["num_warps"]], "options"

    target = NS(backend="hip", arch="gfx1030")
    kernels = {((4,), "options"): kernel}
    fn = NS(device_caches={0: (kernels, {}, target, None, binder)}, debug=False)
    kwargs = {"grid": (1,), "warmup": False}
    assert policy._ready_for_capture(fn, (64,), kwargs, Config(), 0, 32)
    assert not policy._ready_for_capture(fn, (64,), kwargs, Config(warps=2), 0, 32)
    assert not policy._ready_for_capture(fn, (64,), kwargs, Config(), 1, 32)
    kernel.function = None
    assert not policy._ready_for_capture(fn, (64,), kwargs, Config(), 0, 32)
