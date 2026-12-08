# SPDX-License-Identifier: Apache-2.0
"""ALU Attention backend for AMD RDNA2 (gfx1030).

ALU Attention is the default MHA backend for gfx1030. It runs standard causal
decoder attention for prompt processing, decode and MTP verification using
native ALU HIP kernels.

The Triton backend classes are inherited only for vLLM metadata construction
and the existing KV-cache update contract; Triton attention computation is
not used by this backend's forward path.
"""

import math
import os

import torch

from vllm import envs
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.v1.attention.backends.alu_policy import (
    KERNEL_PAGE_SIZES,
    SUPPORTED_CACHE_DTYPES,
    SUPPORTED_DTYPES,
    SUPPORTED_GQA,
    SUPPORTED_HEAD_DIMS,
    classify_prefill,
    device_reason,
    load_native,
)
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadataBuilder,
)


class AluAttentionBackend(TritonAttentionBackend):
    # Inherit cache representation/update and metadata, NOT Triton's wider
    # attention semantics or BF16/quantized query support.
    supported_dtypes = list(SUPPORTED_DTYPES)
    supported_kv_cache_dtypes = list(SUPPORTED_CACHE_DTYPES)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return list(KERNEL_PAGE_SIZES)

    @classmethod
    def supports_block_size(cls, block_size):
        return block_size is None or block_size in KERNEL_PAGE_SIZES

    @classmethod
    def get_supported_head_sizes(cls):
        return list(SUPPORTED_HEAD_DIMS)

    @classmethod
    def supports_head_size(cls, head_size):
        return head_size in SUPPORTED_HEAD_DIMS

    @classmethod
    def supports_attn_type(cls, attn_type):
        return attn_type == AttentionType.DECODER

    @classmethod
    def supports_sink(cls):
        return False

    @classmethod
    def supports_mm_prefix(cls):
        return False

    @classmethod
    def supports_non_causal(cls):
        return False

    @classmethod
    def supports_rswa(cls):
        return False

    @classmethod
    def supports_alibi_sqrt(cls):
        return False

    @classmethod
    def supports_per_head_quant_scales(cls):
        return False

    @classmethod
    def supports_kv_connector(cls):
        return False

    @classmethod
    def supports_pcp(cls):
        return False

    @classmethod
    def supports_dcp(cls):
        return False

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls):
        return False

    @classmethod
    def supports_compute_capability(cls, capability):
        # Capability (10,3) is not sufficient on its own (CUDA is not HIP).
        if not torch.version.hip or capability != (10, 3):
            return False
        from vllm.platforms.rocm import on_gfx1030

        return on_gfx1030()

    @classmethod
    def supports_combination(
        cls, head_size, dtype, kv_cache_dtype, block_size, use_mla,
        has_sink, use_sparse, use_mm_prefix, device_capability,
    ):
        if not cls.supports_compute_capability(device_capability):
            return "ALU requires ROCm gfx1030"
        if dtype not in SUPPORTED_DTYPES:
            return "ALU paged attention requires FP16 or FP32"
        if kv_cache_dtype not in (None, "auto"):
            expected = "float16" if dtype == torch.float16 else "float32"
            if kv_cache_dtype != expected:
                return "ALU requires equal query and KV cache dtypes"
        return load_native()[1]

    @staticmethod
    def get_name():
        return "ALU_ATTN"

    @classmethod
    def supports_batch_invariance(cls):
        # Split scheduling may change reduction order with batch shape.
        return False

    @staticmethod
    def get_impl_cls():
        return AluAttentionImpl

    @staticmethod
    def get_builder_cls():
        return AluAttentionMetadataBuilder


class AluAttentionMetadataBuilder(TritonAttentionMetadataBuilder):
    """Use host planning only for eager prefill, device metadata for replay."""

    # FULL decode and uniform multi-token verification keep the existing
    # paged native route. Mixed/prefill full graphs need separate qualification.
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    supports_draft_decode_metadata_update = False

    @staticmethod
    def _set_route(metadata, route):
        (metadata.alu_all_fresh_prefill, metadata.alu_single_prefill,
         metadata.alu_single_q_len, metadata.alu_single_seq_len) = route
        return metadata

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(
            common_prefix_len, common_attn_metadata, fast_build
        )
        return self._set_route(
            metadata, classify_prefill(common_attn_metadata, fast_build)
        )

    def build_for_cudagraph_capture(self, common_attn_metadata):
        # Do not use Triton's seq_lens.fill_(1): that can invalidate a
        # multi-token verification row. Keep the runner's dummy device
        # metadata and capture only the dynamic paged route.
        metadata = super().build(0, common_attn_metadata)
        return self._set_route(metadata, (False, False, 0, 0))


class AluAttentionImpl(TritonAttentionImpl):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._native, reason = load_native()
        if reason:
            raise RuntimeError(f"ALU_ATTN unavailable: {reason}")
        reason = device_reason(torch.device("cuda", torch.cuda.current_device()))
        if reason:
            raise RuntimeError(reason)
        if (
            self.attn_type != AttentionType.DECODER
            or envs.VLLM_BATCH_INVARIANT
            or self.num_heads <= 0 or self.num_kv_heads <= 0
            or self.num_heads > 65535 or self.num_kv_heads > 65535
            or self.num_heads % self.num_kv_heads
            or self.num_heads // self.num_kv_heads not in SUPPORTED_GQA
            or self.head_size not in SUPPORTED_HEAD_DIMS
            or self.kv_cache_dtype not in SUPPORTED_CACHE_DTYPES
            or self.alibi_slopes is not None or self.sinks is not None
            or self.use_alibi_sqrt or self.chunk_lookback != -1
            or not math.isfinite(self.scale)
            or not math.isfinite(self.logits_soft_cap)
            or self.logits_soft_cap < 0
        ):
            raise ValueError("ALU_ATTN: unsupported layer configuration")
        self.supports_quant_query_input = False

    def fused_output_quant_supported(self, quant_key):
        return False

    def _unsupported_reason(
        self, layer, query, kv_cache, meta, output, output_scale,
        output_block_scale,
    ):
        if self.attn_type != AttentionType.DECODER:
            return "only decoder self-attention is supported"
        if getattr(meta, "use_cascade", False) or meta.causal is not True:
            return "standard causal decoder attention without cascade is required"
        if self.kv_cache_dtype not in SUPPORTED_CACHE_DTYPES:
            return "unsupported KV cache dtype"
        if getattr(self, "_is_per_token_head_quant", False):
            return "per-token/head KV quantization is not supported"
        if output_scale is not None or output_block_scale is not None:
            return "fused output quantization is not supported"
        if self.alibi_slopes is not None or self.sinks is not None or self.use_alibi_sqrt:
            return "ALiBi and sinks are not supported"
        if self.chunk_lookback != -1:
            return "chunk lookback is not supported"
        for name in ("mm_prefix_range", "mm_prefix_range_tensor",
                     "rswa_prefix_lens", "rswa_window"):
            if getattr(meta, name, None) is not None:
                return f"unsupported attention metadata: {name}"
        reason = device_reason(query.device)
        if reason:
            return reason
        if (
            query.ndim != 3 or not query.is_contiguous()
            or query.shape[1:] != (self.num_heads, self.head_size)
            or query.dtype not in SUPPORTED_DTYPES
        ):
            return "query must be contiguous supported [T,H,D]"
        if (
            self.num_heads <= 0 or self.num_kv_heads <= 0
            or self.num_heads % self.num_kv_heads
            or self.num_heads // self.num_kv_heads not in SUPPORTED_GQA
            or self.head_size not in SUPPORTED_HEAD_DIMS
        ):
            return "unsupported rank-local head geometry"
        if (
            kv_cache.ndim != 4 or kv_cache.device != query.device
            or kv_cache.dtype != query.dtype
            or kv_cache.shape[0] <= 0
            or kv_cache.shape[1] != self.num_kv_heads
            or kv_cache.shape[2] not in KERNEL_PAGE_SIZES
            or kv_cache.shape[-1] != 2 * self.head_size
            or kv_cache.stride(-1) != 1
            or any(stride <= 0 for stride in kv_cache.stride())
        ):
            return "incompatible [blocks,heads,page,K|V] cache layout or dtype"
        if query.dtype == torch.float16 and (
            kv_cache.data_ptr() % 16
            or any(size > 1 and stride * 2 % 16
                   for size, stride in zip(kv_cache.shape[:-1], kv_cache.stride()[:-1]))
        ):
            return "FP16 cache row bases and strides must be 16-byte aligned"
        if self.kv_cache_dtype != "auto" and (
            self.kv_cache_dtype != ("float16" if query.dtype == torch.float16 else "float32")
        ):
            return "query dtype disagrees with configured KV cache dtype"
        for name, rank in (("query_start_loc", 1), ("seq_lens", 1), ("block_table", 2)):
            value = getattr(meta, name, None)
            if (
                not isinstance(value, torch.Tensor) or value.ndim != rank
                or value.device != query.device or value.dtype != torch.int32
            ):
                return f"{name} must be same-device int32 with rank {rank}"
            if rank == 1 and not value.is_contiguous():
                return f"{name} must be contiguous"
        batch = meta.seq_lens.numel()
        table = meta.block_table
        if (
            batch <= 0 or meta.query_start_loc.numel() != batch + 1
            or table.shape[0] != batch or table.shape[1] <= 0
            or table.stride(1) != 1 or table.stride(0) < table.shape[1]
            or table.stride(0) > 2**31 - 1
            or table.shape[1] * kv_cache.shape[2] > (2**31 - 1) // 4
            or not 0 <= meta.num_actual_tokens <= query.shape[0]
            or not 0 <= meta.max_query_len <= query.shape[0]
            or not 0 <= meta.max_seq_len <= table.shape[1] * kv_cache.shape[2]
        ):
            return "inconsistent batch, token bounds or page-table geometry"
        if (
            output.device != query.device or output.dtype != query.dtype
            or not output.is_contiguous()
            or output.shape not in (query.shape,
                                    (query.shape[0], self.num_heads * self.head_size))
        ):
            return "output must be same-device, same-dtype contiguous query shape"
        # Reject shared storage before a native call OR a dense result copy.
        output_storage = output.untyped_storage().data_ptr()
        if any(
            output_storage == tensor.untyped_storage().data_ptr()
            for tensor in (query, kv_cache, meta.query_start_loc, meta.seq_lens, table)
        ):
            return "output storage must not alias query, cache or metadata"
        # GPU metadata values are the runner's contract. Do not copy or inspect
        # them on the host, especially during graph capture/replay.
        return None

    def _record_route(self, route, metadata):
        # Count actual attempted native routes, not CPU metadata candidates.
        if os.getenv("ALU_DISPATCH_DEBUG") != "1":
            return
        state = getattr(self, "_alu_disp", None)
        if state is None:
            state = self._alu_disp = {"FRESH": 0, "SPP": 0, "DEC": 0, "n": 0}
        state[route] += 1
        state["n"] += 1
        if state["n"] % 100 == 0:
            import sys

            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            print(
                f"[ALU_DISPATCH] rank={rank} steps={state['n']} "
                f"FRESH={state['FRESH']} SPP={state['SPP']} DEC={state['DEC']}",
                file=sys.stderr, flush=True,
            )

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        if attn_metadata is None or query.numel() == 0:
            return output.fill_(0)

        reason = self._unsupported_reason(
            layer,
            query,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
        )

        if reason is not None:
            raise RuntimeError(
                "ALU_ATTN configuration is unsupported: "
                f"{reason}"
            )

        # A captured Python branch cannot be reclassified on replay.
        # Always use the device-metadata paged route during capture.
        with torch.cuda.device(query.device):
            capturing = torch.cuda.is_current_stream_capturing()

        # Fresh prompt processing uses ALU's tiled Flash-Attention-style
        # forward kernel. This avoids using the decode-oriented paged kernel
        # for thousands of query rows.
        #
        # Only pure fresh-prefill batches use this path. Any batch containing
        # decode or cached/extended prompt rows remains on _C.dec until ALU
        # gains a dedicated native paged-prefill kernel.
        use_fresh_prefill = bool(
            getattr(
                attn_metadata,
                "alu_all_fresh_prefill",
                False,
            )
        )

        # The currently qualified Qwen path has no sliding window. Keep
        # non-default sliding-window configurations on the already-qualified
        # native paged path until their fwd_varlen semantics are validated.
        no_sliding_window = (
            self.sliding_window[0] < 0
            and self.sliding_window[1] < 0
        )

        # KV-shared layers (e.g. Gemma4 MTP / assistant draft layers) do not
        # compute their own K/V; they read the target's K/V from the shared
        # paged KV cache (is_kv_shared_layer=True, kv_sharing_target_layer_name
        # set by the proposer). The fresh-prefill fast path is an optimization
        # that needs the layer's *current* K/V tensors, which are absent here
        # (key/value are None). Falling through lets the native paged path
        # (_C.dec / single-paged-prefill) read K/V from the shared cache — the
        # documented "MTP verification" path. Previously this raised and
        # crashed EngineCore the first time a KV-shared draft layer hit a
        # fresh-prefill batch.
        if use_fresh_prefill:
            n = attn_metadata.num_actual_tokens
            use_fresh_prefill = (
                not capturing
                and 0 < n <= query.shape[0]
                and 0 < attn_metadata.max_query_len <= n
                and all(
                    t is not None and t.ndim == 3
                    and t.shape[0] >= n
                    and t.shape[1:] == (self.num_kv_heads, self.head_size)
                    and t.device == query.device and t.dtype == query.dtype
                    for t in (key, value)
                )
            )

        if use_fresh_prefill and no_sliding_window:
            if any(
                output.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
                for t in (key, value)
            ):
                raise RuntimeError("ALU_ATTN output storage must not alias key or value")

            num_actual_tokens = (
                attn_metadata.num_actual_tokens
            )

            q = query[:num_actual_tokens]
            k = key[:num_actual_tokens]
            v = value[:num_actual_tokens]

            if not q.is_contiguous():
                q = q.contiguous()

            if not k.is_contiguous():
                k = k.contiguous()

            if not v.is_contiguous():
                v = v.contiguous()

            self._record_route("FRESH", attn_metadata)
            result = self._native.fwd_varlen(
                q,
                k,
                v,
                attn_metadata.query_start_loc,
                attn_metadata.query_start_loc,
                attn_metadata.max_query_len,
                attn_metadata.max_query_len,
                self.scale,
                True,
                -1,
                0,
                (
                    0.0
                    if self.logits_soft_cap is None
                    else self.logits_soft_cap
                ),
                None,
                0.0,
                0,
            )

            if isinstance(result, tuple):
                result = result[0]

            output_view = output.view_as(query)

            output_view[:num_actual_tokens].copy_(
                result
            )

            if num_actual_tokens < output_view.shape[0]:
                output_view[
                    num_actual_tokens:
                ].zero_()

            return output

        # Native ALU paged-prefill architecture (single request):
        #
        #   paged vLLM KV cache
        #       -> gather the one request's physical pages
        #       -> dense K/V through the current sequence length
        #       -> native ALU fwd_varlen
        #
        # q_len and seq_len are
        # supplied by CPU scheduler metadata. No GPU .item() synchronization
        # is needed.
        #
        # This path is deliberately restricted to:
        #   * one request,
        #   * real prompt processing (q_len > 16),
        #   * FP16, which is the qualified Qwen3.8 deployment,
        #   * eager/non-captured execution,
        #   * no sliding window.
        #
        # Multi-request/mixed batches remain on ALU's native paged _C.dec
        # path and are not changed by this optimization.
        use_single_paged_prefill = bool(
            getattr(
                attn_metadata,
                "alu_single_prefill",
                False,
            )
        )

        if (
            use_single_paged_prefill
            and not use_fresh_prefill
            and no_sliding_window
            and query.dtype == torch.float16
            and not capturing
        ):
            q_len = int(
                getattr(
                    attn_metadata,
                    "alu_single_q_len",
                    0,
                )
            )
            seq_len = int(
                getattr(
                    attn_metadata,
                    "alu_single_seq_len",
                    0,
                )
            )

            if q_len <= 16 or seq_len < q_len:
                raise RuntimeError(
                    "invalid ALU single-request prefill metadata: "
                    f"q_len={q_len}, seq_len={seq_len}"
                )

            if (
                attn_metadata.seq_lens.numel() != 1
                or q_len != attn_metadata.num_actual_tokens
                or q_len != attn_metadata.max_query_len
                or seq_len > attn_metadata.max_seq_len
            ):
                raise RuntimeError(
                    "ALU single-request prefill metadata disagrees with batch bounds"
                )

            hs = self.head_size

            # vLLM:
            #   [blocks, kv_heads, page, 2*head_size]
            #
            # ALU dense forward wants:
            #   [sequence, kv_heads, head_size]
            paged = kv_cache.transpose(1, 2)
            key_cache, value_cache = paged.split(
                hs,
                dim=-1,
            )

            page = int(key_cache.shape[1])
            kv_heads = int(key_cache.shape[2])
            num_pages = int(key_cache.shape[0])

            needed_pages = (
                seq_len + page - 1
            ) // page

            table_width = int(
                attn_metadata.block_table.shape[1]
            )

            # Never silently truncate the gather while passing the original
            # seq_len to the dense kernel. That changes attention semantics
            # and can read beyond the materialized K/V tensors.
            if not 0 < needed_pages <= min(num_pages, table_width):
                raise RuntimeError(
                    "ALU paged-prefill cache/table cannot cover seq_len: "
                    f"need {needed_pages} pages, cache={num_pages}, "
                    f"table={table_width}"
                )

            # Physical page IDs stay GPU-resident.
            block_ids = (
                attn_metadata.block_table[
                    0,
                    :needed_pages,
                ]
                .to(dtype=torch.long)
                .contiguous()
            )

            # index_select materializes only the pages belonging to this
            # request. Flatten page-major storage and trim padding after
            # the final partially-filled page.
            k_dense = (
                key_cache
                .index_select(0, block_ids)
                .reshape(
                    -1,
                    kv_heads,
                    hs,
                )[:seq_len]
                .contiguous()
            )

            v_dense = (
                value_cache
                .index_select(0, block_ids)
                .reshape(
                    -1,
                    kv_heads,
                    hs,
                )[:seq_len]
                .contiguous()
            )

            q = (
                query[:q_len]
                .reshape(
                    q_len,
                    self.num_heads,
                    hs,
                )
                .contiguous()
            )

            cu_q = (
                attn_metadata.query_start_loc[:2]
                .to(dtype=torch.int32)
                .contiguous()
            )

            cu_k = torch.tensor(
                [0, seq_len],
                dtype=torch.int32,
                device=q.device,
            )

            self._record_route("SPP", attn_metadata)
            result = self._native.fwd_varlen(
                q,
                k_dense,
                v_dense,
                cu_q,
                cu_k,
                q_len,
                seq_len,
                self.scale,
                True,
                -1,
                0,
                (
                    0.0
                    if self.logits_soft_cap is None
                    else self.logits_soft_cap
                ),
                None,
                0.0,
                0,
            )

            if isinstance(result, tuple):
                result = result[0]

            output_view = output.view_as(query)

            output_view[:q_len].copy_(result)

            if q_len < output_view.shape[0]:
                output_view[q_len:].zero_()

            return output

        # Decode, MTP verification, multi-request cached prompt processing,
        # mixed batches, and other non-C1 prompt extensions consume vLLM's
        # paged KV cache directly through native ALU decode.
        cache = kv_cache.transpose(1, 2)

        self._record_route("DEC", attn_metadata)
        self._native.dec(
            query,
            cache,
            cache,
            attn_metadata.block_table,
            attn_metadata.seq_lens,
            None,
            None,
            None,
            None,
            False,
            self.scale,
            (
                self.sliding_window[0] + 1
                if self.sliding_window[0] >= 0
                else -1
            ),
            0,
            kv_row=0,
            v_off=self.head_size,
            query_start_loc=attn_metadata.query_start_loc,
            causal=True,
            window_right=self.sliding_window[1],
            softcap=self.logits_soft_cap,
            output=output.view_as(query),
        )

        return output
