# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in, per-kernel gfx1030 configuration selection.

Only explicitly decorated FLA kernels use this path. Never retry a real
kernel launch; resource rejection is restricted to compile/load preflight.
"""

import os
import re
import threading
from collections import OrderedDict
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)
_CACHE_LIMIT = 128
_PREFIX = "vllm.third_party.flash_linear_attention.ops."
# Historical winners are requests, not evidence of current numerical validity.
# Match the full configuration, and only for these exact function identities.
_GDN_WINNERS = {
    ("cumsum", "chunk_local_cumsum_scalar_kernel"): ({}, 1, 3),
    ("chunk_scaled_dot_kkt", "chunk_scaled_dot_kkt_fwd_kernel"): ({"BK": 32}, 4, 4),
    ("solve_tril", "merge_16x16_to_64x64_inverse_kernel"): ({}, 2, 4),
    ("wy_fast", "recompute_w_u_fwd_kernel"): ({}, 8, 2),
    ("chunk_delta_h", "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"): (
        {"BV": 32}, 4, 2,
    ),
    ("chunk_o", "chunk_fwd_kernel_o"): ({"BK": 32, "BV": 64}, 8, 2),
}


def _kernel_identity(fn):
    module = getattr(fn, "__module__", "")
    if not module.startswith(_PREFIX):
        return None
    identity = (module[len(_PREFIX):], getattr(fn, "__qualname__", ""))
    return identity if identity in _GDN_WINNERS else None


def _config_signature(config):
    if (
        config.pre_hook is not None
        or config.num_ctas != 1
        or config.maxnreg is not None
        or config.ir_override is not None
    ):
        return None
    options = config.all_kwargs()
    if any(type(value) not in (int, bool, str) for value in options.values()):
        return None
    return tuple(sorted(options.items()))


def _candidate_order(identity, signatures, static):
    indices = list(range(len(signatures)))
    if static:
        kwargs, warps, stages = _GDN_WINNERS[identity]
        expected = tuple(sorted({
            **kwargs, "num_warps": warps, "num_stages": stages, "num_ctas": 1,
        }.items()))
        matches = [i for i in indices if signatures[i] == expected]
        if len(matches) == 1:
            indices.remove(matches[0])
            indices.insert(0, matches[0])
    return indices


@lru_cache(maxsize=1)
def _supported_triton():
    # The compile/load contract below was inspected at ROCm/triton 669b31ac.
    # A bare or different build of 3.8.0 is not sufficient evidence.
    try:
        installed = version("triton")
    except PackageNotFoundError:
        return False
    supported = re.fullmatch(
        r"3\.8\.0\+git669b31ac[0-9a-f]*\.rocm10\.[01]\.0", installed
    ) is not None
    if not supported:
        logger.warning(
            "R2O first-config: unrecognized Triton build %s; using stock autotuning",
            installed,
        )
    return supported


def _stock_runtime_required():
    from triton import knobs
    from triton.runtime._async_compile import active_mode

    # Do not bypass tuning, compiler or kernel-load callbacks. Ordinary
    # launch tracing still observes the single real launch.
    return (
        active_mode.get() is not None
        or knobs.runtime.interpret
        or knobs.runtime.jit_cache_hook is not None
        or knobs.runtime.jit_post_compile_hook is not None
        or knobs.runtime.add_stages_inspection_hook is not None
        or bool(knobs.runtime.kernel_load_start_hook.calls)
        or bool(knobs.runtime.kernel_load_end_hook.calls)
        or knobs.compilation.listener is not None
        or knobs.compilation.override
        or knobs.compilation.always_compile
        or knobs.autotuning.listener is not None
    )


def _launch_context(args, kwargs):
    """Return a device-specific, value-only signature without retaining tensors."""
    import torch

    if not torch.version.hip or not torch.cuda.is_initialized():
        return None
    device = torch.cuda.current_device()
    from vllm.platforms.rocm_arch import get_gcn_arch

    if get_gcn_arch(device) != "gfx1030":
        return None
    from triton import knobs
    from triton.runtime.driver import driver

    target = driver.active.get_current_target()
    if target.backend != "hip" or target.arch != "gfx1030":
        return None

    def describe(value):
        if type(value) is torch.Tensor:
            if value.device.type != "cuda" or value.device.index != device:
                raise ValueError("tensor is not on the launch device")
            return (
                "tensor", str(value.dtype), tuple(value.shape),
                tuple(value.stride()), value.data_ptr() % 16,
            )
        if value is None or type(value) in (int, bool, str):
            return (type(value).__name__, value)
        if type(value) is float:
            return ("float", value.hex())
        raise ValueError("unsupported argument")

    # Grid is a launch geometry, not a compilation option. These six kernels
    # use pure host grid functions. Include concrete grids when supplied.
    grid = kwargs.get("grid")
    if not callable(grid) and not isinstance(grid, (tuple, list)):
        return None
    values = [*args, *(v for k, v in kwargs.items() if k not in ("grid", "warmup"))]
    if not any(type(v) is torch.Tensor for v in values):
        return None
    try:
        positional = tuple(describe(v) for v in args)
        named = tuple(sorted(
            (k, describe(v)) for k, v in kwargs.items()
            if k not in ("grid", "warmup")
        ))
    except (ValueError, RuntimeError, TypeError):
        return None
    return (
        (device, target.arch, target.warp_size, knobs.runtime.debug,
         knobs.compilation.instrumentation_mode, positional, named,
         None if callable(grid) else tuple(grid)),
        torch.cuda.is_current_stream_capturing(),
        target.warp_size,
    )


def _preflight(fn, args, kwargs, config, warp_size):
    """Compile with actual arguments and load handles, but do not launch."""
    from triton.compiler.compiler import CompiledKernel
    from triton.compiler.errors import CompileTimeAssertionFailure
    from triton.runtime.errors import OutOfResources

    try:
        compiled = fn.run(*args, **{**kwargs, "warmup": True}, **config.all_kwargs())
        if not isinstance(compiled, CompiledKernel):
            # Async compile / interpret / changed contract: no valid proof.
            raise RuntimeError("R2O first-config: unexpected Triton warmup result")
        # In the pinned fork this property initializes handles and checks
        # resources. Do not invoke the returned launcher.
        _ = compiled.run
        # A cached failed handle can expose an error launcher instead of
        # raising again on property access. Do not select it.
        return (
            compiled.function is not None
            and compiled.metadata.num_warps * warp_size <= compiled.n_max_threads
        )
    except (OutOfResources, CompileTimeAssertionFailure):
        return False


def _ready_for_capture(fn, args, kwargs, config, device, warp_size):
    """Prove the exact JIT specialization is already loaded, without compiling."""
    from triton import knobs
    from triton.compiler.compiler import CompiledKernel
    from triton.runtime.jit import compute_cache_key

    entry = fn.device_caches.get(device)
    if entry is None:
        return False
    kernels, key_cache, target, _, binder = entry
    if target.backend != "hip" or target.arch != "gfx1030":
        return False
    options = {k: v for k, v in kwargs.items() if k not in ("grid", "warmup")}
    options.update(config.all_kwargs())
    options["debug"] = options.get("debug", fn.debug) or knobs.runtime.debug
    options["instrumentation_mode"] = knobs.compilation.instrumentation_mode
    _, specialization, options = binder(*args, **options)
    compiled = kernels.get(compute_cache_key(key_cache, specialization, options))
    return (
        isinstance(compiled, CompiledKernel)
        and compiled.function is not None
        and compiled.metadata.num_warps * warp_size <= compiled.n_max_threads
    )


class _Selector:
    """One bounded cache and lock per explicitly annotated autotuner."""

    def __init__(self, tuner, identity):
        self.tuner = tuner
        self.identity = identity
        self.stock_run = tuner.run
        self.pid = os.getpid()
        self.lock = threading.RLock()
        self.cache = OrderedDict()

    def run(self, *args, **kwargs):
        # Never inherit a parent's selections or a possibly held lock.
        if self.pid != os.getpid():
            self.pid = os.getpid()
            self.lock = threading.RLock()
            self.cache = OrderedDict()
        with self.lock:
            return self._run(args, kwargs)

    def _run(self, args, kwargs):
        tuner = self.tuner
        # These semantics belong to Triton. Do not emulate or bypass them.
        if (
            not envs.VLLM_TRITON_FORCE_FIRST_CONFIG
            or envs.VLLM_BATCH_INVARIANT
            or kwargs.get("warmup", False)
            or tuner.user_defined_pre_hook
            or tuner.user_defined_post_hook
            or tuner.reset_to_zero
            or tuner.restore_value
            or tuner.early_config_prune is not None
            or tuner.perf_model is not None
            or tuner.fn.pre_run_hooks
            or len(tuner.configs) < 2
            or _stock_runtime_required()
        ):
            return self.stock_run(*args, **kwargs)
        signatures = tuple(_config_signature(c) for c in tuner.configs)
        if any(s is None for s in signatures):
            return self.stock_run(*args, **kwargs)
        # Reject overlapping caller/config options before preflight.
        bound_names = set(tuner.arg_names[:len(args)]) | kwargs.keys()
        if any(bound_names.intersection(dict(s)) for s in signatures):
            return self.stock_run(*args, **kwargs)
        context = _launch_context(args, kwargs)
        if context is None:
            return self.stock_run(*args, **kwargs)
        launch_key, capturing, warp_size = context
        static = envs.VLLM_ROCM_GFX1030_GDN_STATIC_WINNERS
        key = (launch_key, signatures, static)
        index = self.cache.get(key)
        if index is None:
            if capturing:
                raise RuntimeError(
                    "R2O first-config: cold configuration during graph capture; "
                    "warm this signature eagerly or disable first-config before startup"
                )
            order = _candidate_order(self.identity, signatures, static)
            for candidate in order:
                if _preflight(tuner.fn, args, kwargs, tuner.configs[candidate], warp_size):
                    index = candidate
                    break
            if index is None:
                # No actual kernel was launched. Do not benchmark rejected
                # candidates or hide unrelated compilation/runtime errors.
                raise RuntimeError("R2O first-config: no valid compile/load configuration")
            logger.debug(
                "R2O first-config: %s selected %s",
                self.identity, tuner.configs[index],
            )
        config = tuner.configs[index]
        if capturing and not _ready_for_capture(
            tuner.fn, args, kwargs, config, launch_key[0], warp_size
        ):
            raise RuntimeError(
                "R2O first-config: selected JIT specialization is not loaded "
                "for graph capture; warm it eagerly"
            )
        tuner.best_config = config
        # Exactly one real launch. Do not catch and retry launch errors.
        # Cache only a selection whose launch returned successfully.
        result = tuner.fn.run(*args, **kwargs, **config.all_kwargs())
        self.cache[key] = index
        self.cache.move_to_end(key)
        if len(self.cache) > _CACHE_LIMIT:
            self.cache.popitem(last=False)
        return result


def r2o_autotune(**options):
    """Like triton.autotune, with a scoped opt-in for six GDN kernels."""
    from vllm.triton_utils import triton

    stock_decorator = triton.autotune(**options)

    def decorate(fn):
        tuner = stock_decorator(fn)
        if (
            not envs.VLLM_TRITON_FORCE_FIRST_CONFIG
            or envs.VLLM_BATCH_INVARIANT
            or set(options) - {"configs", "key", "use_cuda_graph"}
            or not _supported_triton()
        ):
            return tuner
        from triton.runtime.autotuner import Autotuner
        from triton.runtime.jit import JITFunction

        identity = _kernel_identity(tuner.base_fn)
        if identity is None or type(tuner) is not Autotuner or type(fn) is not JITFunction:
            return tuner
        # Instance-local override; never change Autotuner.run on the class.
        tuner.run = _Selector(tuner, identity).run
        return tuner

    return decorate
