// Modified by the R2O fork from the pinned upstream vLLM source.
// Preserve upstream and third-party notices; see docs/R2O_THIRD_PARTY.md.

#pragma once

#include <torch/all.h>

torch::Tensor LLMM1(at::Tensor& in_a, at::Tensor& in_b,
                    const int64_t rows_per_block);

torch::Tensor wvSplitK(const at::Tensor& in_a, const at::Tensor& in_b,
                       const std::optional<at::Tensor>& in_bias,
                       const int64_t CuCount);

torch::Tensor wvSplitK_int4_g(const at::Tensor& in_a, const at::Tensor& in_b,
                              const at::Tensor& in_scale,
                              const std::optional<at::Tensor>& in_zero_points,
                              const std::optional<at::Tensor>& in_bias,
                              const int64_t CuCount, const int64_t group_size);

torch::Tensor wvSplitKrc(const at::Tensor& in_a, const at::Tensor& in_b,
                         const std::optional<at::Tensor>& in_bias,
                         const int64_t CuCount);

void wvSplitKQ(const at::Tensor& in_a, const at::Tensor& in_b,
               const std::optional<at::Tensor>& in_bias, at::Tensor& out_c,
               const at::Tensor& scale_a, const at::Tensor& scale_b,
               const int64_t CuCount);


// Fused Gemma-flavour RMSNorm (x * (1+w) * rstd) for RDNA (gfx1030/gfx1100).
// Definitions in csrc/rocm/layernorm_gemma.cu. Replaces the inductor-only
// ir.ops.rms_norm path (unfused 5-kernel chain under compilation mode 0).
void gemma_rms_norm(torch::Tensor& out, const torch::Tensor& input,
                    const torch::Tensor& weight, double epsilon);
void fused_add_gemma_rms_norm(torch::Tensor& input, torch::Tensor& residual,
                              const torch::Tensor& weight, double epsilon);

// Independent-output ABI and deprecated no-op compatibility hooks.
int64_t rdna2_graph_output_abi();
void rdna2_set_graph_capturing(bool on);
void rdna2_freeze_capture_persist();

// W4A16 GPTQ kernels for AMD RDNA2 (gfx1030). Definitions in
// csrc/rocm/q_gemm_rdna2.cu / q_gemm_rdna2_prefill.cu.
torch::Tensor gptq_gemm_rdna2(torch::Tensor a, torch::Tensor b_q_weight,
                              torch::Tensor b_qzeros, torch::Tensor b_scales,
                              torch::Tensor b_g_idx, bool use_v2_format);
torch::Tensor gptq_gemm_rdna2_prefill(torch::Tensor a, torch::Tensor b_q_weight,
                                      torch::Tensor b_qzeros,
                                      torch::Tensor b_scales,
                                      torch::Tensor b_g_idx,
                                      bool use_v2_format);
torch::Tensor mxfp4_w4a8_gemv_rdna3(const at::Tensor& a, const at::Tensor& b_q,
                                    const at::Tensor& b_scale);

torch::Tensor gptq_gemm_rdna3(torch::Tensor a, torch::Tensor b_q_weight,
                              torch::Tensor b_qzeros, torch::Tensor b_scales,
                              bool use_v2_format);

torch::Tensor gptq_gemm_rdna3_wmma(torch::Tensor a, torch::Tensor b_q_weight,
                                   torch::Tensor b_qzeros,
                                   torch::Tensor b_scales, bool use_v2_format);

void moe_gptq_gemm_rdna3(torch::Tensor a, torch::Tensor c,
                         torch::Tensor b_q_weight, torch::Tensor b_scales,
                         torch::Tensor b_qzeros, torch::Tensor topk_weights,
                         torch::Tensor sorted_token_ids,
                         torch::Tensor expert_ids,
                         torch::Tensor num_tokens_post_padded, int64_t top_k,
                         int64_t block_size_m, bool mul_topk_weight,
                         int64_t output_topk);

void paged_attention(
    torch::Tensor& out, torch::Tensor& exp_sums, torch::Tensor& max_logits,
    torch::Tensor& tmp_out, torch::Tensor& query, torch::Tensor& key_cache,
    torch::Tensor& value_cache, int64_t num_kv_heads, double scale,
    torch::Tensor& block_tables, torch::Tensor& seq_lens,
    const std::optional<torch::Tensor>& query_start_loc, int64_t block_size,
    int64_t max_seq_len, const std::optional<torch::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::Tensor& k_scale,
    torch::Tensor& v_scale, const std::optional<torch::Tensor>& fp8_out_scale,
    const std::string& mfma_type, bool use_interleaved_v_cache);

// RDNA3.5 only: Fused Gated Delta Net prefill kernel.
// Mutates `out` and `final_state` in place.
void rdna35_gdn_chunked(torch::Tensor& q, torch::Tensor& k, torch::Tensor& v,
                        torch::Tensor& g, torch::Tensor& beta,
                        std::optional<torch::Tensor> initial_state,
                        torch::Tensor& cu_seqlens, torch::Tensor& out,
                        torch::Tensor& final_state, double scale);
