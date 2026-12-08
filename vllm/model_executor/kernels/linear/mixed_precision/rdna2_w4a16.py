# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A16 GPTQ kernel for AMD RDNA2 (gfx1030) — fp16 activations only.

Ported from the opengfx1030-vllm-rdna fork (c6d99ca305 lineage) into the
ALU-0.9.6 campaign tree (2026-10-10). Two HIP kernels live in
``csrc/rocm/q_gemm_rdna2.cu`` (decode) and ``csrc/rocm/q_gemm_rdna2_prefill.cu``
(multi-config prefill), exposed via ``torch.ops._rocm_C.gptq_gemm_rdna2`` and
``torch.ops._rocm_C.gptq_gemm_rdna2_prefill``. A runtime dispatcher picks the
kernel per (M, K, N) and falls through to the upstream Exllama ``gptq_gemm``
for large-M shapes where Triton/fused GEMM beats the HIP path.

Adaptations vs the fork (see the internal notes plan note, 2026-10-10):
  * Follows this tree's ``exllama.py`` conventions: no ``has_g_idx`` config
    field; qzeros is always passed through (GPTQv1 zero-1 +1 handled by the
    kernel via use_v2_format=False).
  * GPTQv1 (uint4b8) only. AWQ/W4A8 branches stripped — those C++ kernels are
    not in this tree; other quant types fall through to the next kernel in the
    registry (RDNAHybrid / TritonW4A16 / Exllama).
  * arch gate: ``on_gfx1030()`` (this tree has no ``on_gfx10x()``).
  * act-order (desc_act) checkpoints are rejected by the framework before the
    kernel is ever selected (``normalize_and_validate_gptq_desc_act`` raises),
    so no in-kernel permutation path is needed.

gfx1030 has no ``v_dot2_f32_bf16`` (RDNA3+), hence fp16 activations only.
Registered AHEAD of RDNAHybrid/TritonW4A16 for gfx1030 auto-select. Force
another kernel with ``--linear-backend`` or ``VLLM_DISABLED_KERNELS``.
"""

import os

import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.config import get_current_vllm_config_or_none
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.model_executor.parameter import BasevLLMParameter, permute_param_layout_
from vllm.platforms import current_platform
from vllm.platforms.rocm import on_gfx1030
from vllm.scalar_type import scalar_types
from vllm.utils.torch_utils import direct_register_custom_op

from .MPLinearKernel import MPLinearKernel, MPLinearLayerConfig

logger = init_logger(__name__)

def _native_graph_policy(config, allow_graphs: bool) -> tuple[bool, str | None]:
    """Gate managed graph serving until independent outputs are qualified."""
    if allow_graphs:
        return True, None
    if config is not None:
        model = config.model_config
        compilation = config.compilation_config
        if model is not None and model.enforce_eager:
            return True, None
        if (
            compilation is not None
            and compilation.cudagraph_mode == CUDAGraphMode.NONE
            and not compilation.cudagraph_mm_encoder
        ):
            return True, None
    return (
        False,
        "RDNA2 native GPTQ graph execution is experimental; use --enforce-eager "
        "for native kernels or explicitly set VLLM_ROCM_GFX1030_GPTQ_GRAPH=1 "
        "for hardware qualification",
    )


def _rdna2_w4a16_select_kernel(m: int, k: int, n: int, group_size: int = 32) -> str:
    """Pick the GPTQ-W4A16 kernel for (M, K, N) on gfx1030.

    Tuned in the fork on Qwen3.6-27B-class shapes (same arch, same shapes):
      M > 256              -> exllama (compute-bound GEMM; the fused Triton
                              path is ~3x slower at prefill shapes on gfx1030)
      32 < M <= 256        -> exllama when N >= 3072 (MLP gate/up shape),
                              otherwise the RDNA2 decode kernel
      M <= 32, K >= 4096   -> RDNA2 decode (v_dot2 path)
      M <= 32, K < 4096    -> tile-based prefill kernel (faster at small K)
    """
    if m > 256:
        return "exllama"
    if m > 32:
        if n >= 3072:
            return "exllama"
        return "rdna2_decode"
    if k >= 4096:
        return "rdna2_decode"
    return "prefill"


def _rdna2_w4a16_gemm(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    w_zp: torch.Tensor,
    w_s: torch.Tensor,
    w_g_idx: torch.Tensor,
    n: int,
    group_size: int,
) -> torch.Tensor:
    m = x_2d.size(0)
    k = x_2d.size(1)
    kernel_name = _rdna2_w4a16_select_kernel(m, k, n, group_size=group_size)

    # GPTQv1 stores zero-1 -> kernel adds 1 to recover the original zero
    # (use_v2_format=False, zero_offset=1 in q_gemm_rdna2.cu).
    use_v2_format = False

    if kernel_name == "prefill" and hasattr(ops, "gptq_gemm_rdna2_prefill"):
        output = ops.gptq_gemm_rdna2_prefill(
            x_2d, w_q, w_zp, w_s, w_g_idx, use_v2_format
        )
    elif kernel_name == "exllama" and hasattr(ops, "gptq_gemm"):
        # NOTE: this tree's gptq_gemm wrapper is 7-arg (no g_idx — the
        # act-order permutation is baked into the shuffled weights upstream;
        # desc_act checkpoints are rejected before kernel selection).
        output = ops.gptq_gemm(
            x_2d, w_q, w_zp, w_s, True, use_v2_format, 4
        )
    elif kernel_name == "rdna2_decode" and hasattr(ops, "gptq_gemm_rdna2"):
        if os.environ.get("VLLM_W4A16_PTR_DEBUG") and not torch.cuda.is_current_stream_capturing():
            dev = torch.cuda.current_device()
            with open(f"/tmp/w4a16_ptrs_{dev}.log", "a") as f:
                xv = x_2d[0, :4].tolist()
                f.write(
                    f"decode m={m} k={k} n={n} "
                    f"capt={torch.cuda.is_current_stream_capturing()} "
                    f"x={x_2d.data_ptr():#x} xv={xv} shape={tuple(x_2d.shape)} "
                    f"stride={tuple(x_2d.stride())} wq={w_q.data_ptr():#x} "
                    f"wg={w_g_idx.data_ptr():#x} "
                    f"sz={w_g_idx.numel() if w_g_idx.numel() else 0}\n"
                )
        output = ops.gptq_gemm_rdna2(
            x_2d, w_q, w_zp, w_s, w_g_idx, use_v2_format
        )
        if os.environ.get("VLLM_W4A16_PTR_DEBUG") and not torch.cuda.is_current_stream_capturing():
            with open("/tmp/w4a16_ptrs.log", "a") as f:
                vals = output[0, :4].tolist()
                f.write(f"decode out={output.data_ptr():#x} vals={vals}\n")
    else:
        raise RuntimeError(
            f"RDNA2 W4A16 dispatcher: kernel_name={kernel_name!r} but the "
            "matching op is unavailable (gptq_gemm_rdna2 / "
            "gptq_gemm_rdna2_prefill / gptq_gemm); rebuild the C++ extension"
        )
    return output


def _rdna2_w4a16_gemm_fake(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    w_zp: torch.Tensor,
    w_s: torch.Tensor,
    w_g_idx: torch.Tensor,
    n: int,
    group_size: int,
) -> torch.Tensor:
    return x_2d.new_empty((x_2d.size(0), n))


direct_register_custom_op(
    op_name="rdna2_w4a16_gemm",
    op_func=_rdna2_w4a16_gemm,
    fake_impl=_rdna2_w4a16_gemm_fake,
)


class RDNA2W4A16LinearKernel(MPLinearKernel):
    # uint4b8 — GPTQv1 (zero-bias: stored as zero-1, kernel applies +1)
    SUPPORTED_QUANT_TYPES = [scalar_types.uint4b8]

    @classmethod
    def get_min_capability(cls) -> int:
        # ROCm gates via on_gfx1030() in can_implement.
        return 60

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "RDNA2 W4A16 kernel is ROCm-only"

        if not on_gfx1030():
            return False, "RDNA2 W4A16 kernel requires gfx1030"

        # The HIP op is registered by the C++ extension; if running against a
        # build that doesn't include it (e.g. partial rebuild), fall through
        # gracefully to the next kernel in the registry.
        if not (
            hasattr(torch.ops, "_rocm_C")
            and hasattr(torch.ops._rocm_C, "gptq_gemm_rdna2")
            and hasattr(torch.ops._rocm_C, "gptq_gemm_rdna2_prefill")
            and hasattr(torch.ops._rocm_C, "rdna2_graph_output_abi")
        ):
            return False, "RDNA2 native GPTQ output ABI missing; rebuild extension"

        if torch.ops._rocm_C.rdna2_graph_output_abi() != 2:
            return False, "RDNA2 native GPTQ requires independent-output ABI 2"

        if c.act_type != torch.float16:
            return False, "RDNA2 W4A16 kernel only supports fp16 on gfx1030"

        if c.weight_type not in cls.SUPPORTED_QUANT_TYPES:
            return (
                False,
                f"Quant type ({c.weight_type}) not supported by "
                f"RDNA2 W4A16 kernel; supported: {cls.SUPPORTED_QUANT_TYPES}",
            )

        if c.group_size < 32 or c.group_size % 32 != 0:
            return (
                False,
                "RDNA2 W4A16 requires a positive group size divisible by 32",
            )

        k, n = c.partition_weight_shape
        if k <= 0 or k % 32 != 0 or k % c.group_size != 0 or n <= 0:
            return (
                False,
                "RDNA2 W4A16 requires positive tile-aligned rank-local K/N",
            )
        if (k // 8) * n > 2**31 - 1 or (k // c.group_size) * n > 2**31 - 1:
            return False, "RDNA2 W4A16 packed shapes exceed int32 indexing limits"

        if c.full_weight_shape[0] % c.group_size != 0:
            return (
                False,
                f"Group size ({c.group_size}) does not evenly divide K "
                f"({c.full_weight_shape[0]})",
            )

        # Output features must be a multiple of the pack factor (8 nibbles per
        # int32) so qzeros packing aligns against the BLOCK_KN_SIZE*4 = 512
        # N-stride and the per-thread 4-column dot2 groupings.
        if c.partition_weight_shape[1] % 8 != 0:
            return (
                False,
                "Output features must be a multiple of 8 for the RDNA2 "
                "W4A16 kernel (qzeros packing)",
            )

        allowed, reason = _native_graph_policy(
            get_current_vllm_config_or_none(),
            envs.VLLM_ROCM_GFX1030_GPTQ_GRAPH,
        )
        if not allowed:
            logger.warning_once(
                "Skipping RDNA2 native GPTQ during kernel selection: %s", reason
            )
            return False, reason
        if envs.VLLM_ROCM_GFX1030_GPTQ_GRAPH:
            logger.warning_once(
                "Experimental RDNA2 native GPTQ graph opt-in is active; "
                "hardware qualification is required."
            )
        return True, None

    # ----- Weight prep (identical layout/shuffle as ExllamaLinearKernel) ----

    def process_weights_after_loading(self, layer: torch.nn.Module):
        c = self.config

        # qzeros is always registered by AutoGPTQLinearMethod and passed
        # through unchanged (GPTQv1 zero-1 convention handled in-kernel via
        # use_v2_format=False). No zero synthesis needed.

        # The HIP kernels take an (possibly empty) int32 g_idx tensor; this
        # tree's GPTQ path never creates one, so materialize an empty one.
        self.w_gidx_name = "g_idx"
        if not hasattr(layer, self.w_gidx_name):
            device = getattr(layer, self.w_q_name).device
            setattr(
                layer,
                self.w_gidx_name,
                torch.nn.Parameter(
                    torch.empty((0,), dtype=torch.int32, device=device),
                    requires_grad=False,
                ),
            )

        def transform_w_q(x):
            assert isinstance(x, BasevLLMParameter)
            permute_param_layout_(x, input_dim=0, output_dim=1, packed_dim=0)
            x_cont = x.data.contiguous()
            # Same 4-bit exllama shuffle as ExllamaLinearKernel. The RDNA2
            # kernels read weights in the same shuffled int32 layout and use
            # the (qa & 0x000F000F) bit-trick on top (no act-order perm —
            # desc_act checkpoints are rejected upstream).
            ops.gptq_shuffle(x_cont, c.weight_type.size_bits)
            return x_cont

        def transform_w_s(x):
            assert isinstance(x, BasevLLMParameter)
            permute_param_layout_(x, input_dim=0, output_dim=1)
            x.data = x.data.contiguous()
            return x.to(dtype=c.act_type)

        self._transform_param(layer, self.w_q_name, transform_w_q)
        self._transform_param(layer, self.w_s_name, transform_w_s)

    # ----- Forward --------------------------------------------------------

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.config

        x_2d = x.reshape(-1, x.shape[-1])
        out_shape = x.shape[:-1] + (c.partition_weight_shape[1],)

        w_q, w_s, w_zp = self._get_weight_params(layer)
        w_g_idx = getattr(layer, self.w_gidx_name)

        assert w_zp is not None, "Zero points are required by RDNA2 W4A16"

        n = c.partition_weight_shape[1]
        output = torch.ops.vllm.rdna2_w4a16_gemm(
            x_2d, w_q, w_zp, w_s, w_g_idx, n, c.group_size
        )

        if bias is not None:
            output.add_(bias)
        return output.reshape(out_shape)
