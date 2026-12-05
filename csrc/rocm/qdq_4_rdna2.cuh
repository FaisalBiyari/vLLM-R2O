// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// W4A16 dequant primitives for RDNA2 (gfx1030),
// using the activation/scale dtype (half).
// The fp16 path reuses the classic exllamav2 bit-trick:
//
//   (qa & 0x000F000F) | 0x64006400  ->  half2(1024+q_lo, 1024+q_hi)
//   (qa & 0x00F000F0) | 0x64006400  ->  half2(1024+q_lo*16, 1024+q_hi*16)
//
// The "*16 then divide by 16 in the FMA" trick for the upper-nibble pairs
// works in fp16 because the mantissa (10 bits) is wide enough to hold a value
// shifted by 4 bits.

#ifndef _qdq_4_rdna2_cuh
#define _qdq_4_rdna2_cuh

#include <cstdint>

#include <hip/hip_fp16.h>

namespace vllm {
namespace gptq_rdna2 {

// ---------------------------------------------------------------------------
// fp16 path
// ---------------------------------------------------------------------------

// Precompute scale-baked constants for a single zero/scale pair.
//   z1z16[0] = scale * (-1024 - zero)            (used for "low" pairs)
//   z1z16[1] = scale * (-64   - zero)            (used for "high" pairs)
//   y1y16[0] = scale * 1                          (low pairs are q + 1024)
//   y1y16[1] = scale * (1/16)                     (high pairs are q*16 + 1024)
__forceinline__ __device__ void prep_zero_scale_fp16(uint32_t zero, half scale,
                                                     half2 (&z1z16)[2],
                                                     half2 (&y1y16)[2]) {
  // half(-1024 - zero) via the exllamav2 bit-trick:
  //   half bits 0xE400 == -1024.0 ; ORing the zero into mantissa subtracts it.
  union {
    uint16_t u;
    half h;
  } z1u;
  z1u.u = (uint16_t)(0xE400 | zero);
  half z1 = z1u.h;
  half z16 = __hsub(__int2half_rn(-64), __int2half_rn((int)zero));

  half2 scale2 = __half2half2(scale);
  z1z16[0] = __hmul2(scale2, __half2half2(z1));
  z1z16[1] = __hmul2(scale2, __half2half2(z16));

  half y1 = __float2half_rn(1.0f);
  half y16 = __float2half_rn(1.0f / 16.0f);
  y1y16[0] = __hmul2(scale2, __half2half2(y1));
  y1y16[1] = __hmul2(scale2, __half2half2(y16));
}

// Dequantize one int32 (8 shuffled 4-bit weights) into 4 half2 pairs:
//   dq[0] = (q[0], q[1]) * scale - zero*scale
//   dq[1] = (q[2], q[3]) * scale - zero*scale
//   dq[2] = (q[4], q[5]) * scale - zero*scale
//   dq[3] = (q[6], q[7]) * scale - zero*scale
__forceinline__ __device__ void dequant_4bit_8_fp16(uint32_t qa, half2 (&dq)[4],
                                                    half2 (&z1z16)[2],
                                                    half2 (&y1y16)[2]) {
  const uint32_t c0 = 0x64006400;

  union {
    uint32_t u;
    half2 h2;
  } q0, q1, q2, q3;
  q0.u = (qa & 0x000F000F) | c0;  // half2(q[0]+1024, q[1]+1024)
  q1.u = (qa & 0x00F000F0) | c0;  // half2(q[2]*16+1024, q[3]*16+1024)
  uint32_t qa_hi = qa >> 8;
  q2.u = (qa_hi & 0x000F000F) | c0;  // half2(q[4]+1024, q[5]+1024)
  q3.u = (qa_hi & 0x00F000F0) | c0;  // half2(q[6]*16+1024, q[7]*16+1024)

  dq[0] = __hfma2(q0.h2, y1y16[0], z1z16[0]);
  dq[1] = __hfma2(q1.h2, y1y16[1], z1z16[1]);
  dq[2] = __hfma2(q2.h2, y1y16[0], z1z16[0]);
  dq[3] = __hfma2(q3.h2, y1y16[1], z1z16[1]);
}

// ---------------------------------------------------------------------------
// fp32-precision dequant path (2026-10-10, ALU 0.9.6).
//
// The fp16 path above pre-rounds (1024+zero)*scale to fp16 (~512 magnitude)
// and recovers (q-zero)*scale (~0.009) by fp16 cancellation in the FMA:
// two fp16 roundings of 11-bit values -> ~5% structural per-weight error
// (measured 6.2e-2 rel-L2 on Qwen3.8-27B GPTQ-4bit layer 0 down_proj).
// That error compounds across 48 layers into incoherent output.
//
// This variant does the FMA in fp32: (1024+q)*scale and (1024+zero)*scale
// are EXACT in fp32 (both <= 2^22), and their difference is exact by
// Sterbenz (ratio < 1.08). One final fp16 rounding per weight = Exllama
// parity (1.7e-4). The dot product is UNCHANGED (packed fp16 fdot2).
// ---------------------------------------------------------------------------

// z1_f32  = -(1024+zero)*scale   (fp32, exact)
// z16_f32 = -(64+zero)*scale     (fp32, exact; high *16 pair)
// y1y16   = (scale, scale/16)    (fp16, unchanged)
__forceinline__ __device__ void prep_zero_scale_fp32(uint32_t zero, half scale,
                                                     float& z1_f32,
                                                     float& z16_f32,
                                                     half2& y1y16) {
  const float s = __half2float(scale);
  z1_f32 = -(1024.0f + (float)zero) * s;
  z16_f32 = -(64.0f + (float)zero) * s;
  half2 s2 = __half2half2(scale);
  y1y16 = __hmul2(s2, __halves2half2(__float2half_rn(1.0f),
                                     __float2half_rn(1.0f / 16.0f)));
}

// Dequantize one int32 (8 shuffled 4-bit weights) into 4 half2 pairs with
// fp32 FMA precision. Same bit-trick nibble unpacking as the fp16 path.
__forceinline__ __device__ void dequant_4bit_8_fp16_fp32(uint32_t qa,
                                                         half2 (&dq)[4],
                                                         float z1_f32,
                                                         float z16_f32,
                                                         half2 y1y16) {
  const uint32_t c0 = 0x64006400;
  union {
    uint32_t u;
    half2 h2;
  } q0, q1, q2, q3;
  q0.u = (qa & 0x000F000F) | c0;  // half2(q[0]+1024, q[1]+1024)
  q1.u = (qa & 0x00F000F0) | c0;  // half2(q[2]*16+1024, q[3]*16+1024)
  uint32_t qa_hi = qa >> 8;
  q2.u = (qa_hi & 0x000F000F) | c0;  // half2(q[4]+1024, q[5]+1024)
  q3.u = (qa_hi & 0x00F000F0) | c0;  // half2(q[6]*16+1024, q[7]*16+1024)

  const float y_lo = __half2float(__low2half(y1y16));   // scale
  const float y_hi = __half2float(__high2half(y1y16));  // scale/16
  dq[0] = __floats2half2_rn(
      fmaf(__half2float(__low2half(q0.h2)), y_lo, z1_f32),
      fmaf(__half2float(__high2half(q0.h2)), y_lo, z1_f32));
  dq[1] = __floats2half2_rn(
      fmaf(__half2float(__low2half(q1.h2)), y_hi, z16_f32),
      fmaf(__half2float(__high2half(q1.h2)), y_hi, z16_f32));
  dq[2] = __floats2half2_rn(
      fmaf(__half2float(__low2half(q2.h2)), y_lo, z1_f32),
      fmaf(__half2float(__high2half(q2.h2)), y_lo, z1_f32));
  dq[3] = __floats2half2_rn(
      fmaf(__half2float(__low2half(q3.h2)), y_hi, z16_f32),
      fmaf(__half2float(__high2half(q3.h2)), y_hi, z16_f32));
}

}  // namespace gptq_rdna2
}  // namespace vllm

#endif  // _qdq_4_rdna2_cuh
