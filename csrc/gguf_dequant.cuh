// train/gguf_dequant.cuh - Shared 16-element dequantizers for INT8_ROW, Q8_0, Q6_K, IQ3_XXS, IQ3_S
// plus sm_80+/sm_89/sm_120 BF16 Tensor-Core MMA & ldmatrix helpers.
//
// Quantization block formats, lookup tables, and dequantization equations follow llama.cpp / ggml (MIT License).
// Copyright (c) 2023-2026 The ggml authors.
// Copyright (c) 2026 Strata contributors.
#pragma once

#include "strata_train_api.h"

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#  include <cuda_bf16.h>
#  include <cuda_fp16.h>
#  include <cuda_runtime.h>
#  define GGML_COMMON_DECL_CUDA
#  define GGML_COMMON_IMPL_CUDA
#  define STRATA_HD __host__ __device__ __forceinline__
#  define STRATA_D  __device__ __forceinline__
#  define STRATA_RESTRICT __restrict__
#else
#  include <math.h>
#  define GGML_COMMON_DECL_C
#  define GGML_COMMON_IMPL_C
#  define STRATA_HD static inline
#  ifdef _MSC_VER
#    define STRATA_RESTRICT __restrict
#  else
#    define STRATA_RESTRICT __restrict__
#  endif
#endif

// Pull exact block structs (block_q8_0, block_q6_K, block_iq3_xxs, block_iq3_s) and IQ3 grid tables
// directly from Strata's pinned third_party/llama.cpp/ggml/src/ggml-common.h.
#include "ggml-common.h"

namespace strata::train {

// Bytes per row for a matrix of `K` columns in format `fmt`.
// All Ling-3.0-tiny expert dimensions (512, 1024, 1536) are multiples of 256.
STRATA_HD size_t weight_row_bytes(int fmt, int K) {
    switch (fmt) {
        case STRATA_FMT_INT8_ROW: return (size_t) K;
        case STRATA_FMT_Q8_0:     return (size_t) (K / QK8_0) * sizeof(block_q8_0);
        case STRATA_FMT_Q6_K:     return (size_t) (K / QK_K)  * sizeof(block_q6_K);
        case STRATA_FMT_IQ3_XXS:  return (size_t) (K / QK_K)  * sizeof(block_iq3_xxs);
        case STRATA_FMT_IQ3_S:    return (size_t) (K / QK_K)  * sizeof(block_iq3_s);
        case STRATA_FMT_IQ2_XXS:  return (size_t) (K / QK_K)  * sizeof(block_iq2_xxs);
        case STRATA_FMT_IQ2_XS:   return (size_t) (K / QK_K)  * sizeof(block_iq2_xs);
        case STRATA_FMT_IQ2_S:    return (size_t) (K / QK_K)  * sizeof(block_iq2_s);
        case STRATA_FMT_IQ1_M:    return (size_t) (K / QK_K)  * sizeof(block_iq1_m);
        case STRATA_FMT_Q4_K:     return (size_t) (K / QK_K)  * sizeof(block_q4_K);
        case STRATA_FMT_BF16:     return (size_t) K * 2u;
        default: return 0;
    }
}

STRATA_HD float fp16_bits_to_f32(uint16_t h) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(h));
#else
    // IEEE 754 binary16 -> binary32 exact conversion for CPU verification.
    uint32_t sign = (uint32_t) (h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

STRATA_HD uint16_t read_u16_unaligned(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

STRATA_HD uint32_t read_u32_unaligned(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

STRATA_HD uint8_t iq3_xxs_signs_from_7bit(uint32_t s7) {
    s7 &= 0x7Fu;
#ifdef __CUDA_ARCH__
    const uint32_t p = __popc(s7) & 1u;
    return (uint8_t) (s7 | (p << 7));
#else
    uint32_t p = 0u;
    for (uint32_t t = s7; t != 0u; t &= (t - 1u)) p ^= 1u;
    return (uint8_t) (s7 | (p << 7));
#endif
}

// ------------------------------------------------------------------------------------------------------------------
// Exact 16-element dequantizer into float[16] (identical on CPU and GPU for bit-exact CPU testing!).
//   row_ptr: pointer to the start of one weight row in raw storage
//   k_start: column offset along the row, MUST be a multiple of 16
//   grid_lut:
//     - IQ3_XXS: pointer to iq3xxs_grid[256] (shared memory on GPU, constant array on CPU)
//     - IQ3_S:   pointer to iq3s_grid[512]   (shared memory on GPU, constant array on CPU)
//     - others:  unused (may be nullptr)
// ------------------------------------------------------------------------------------------------------------------
template <int FMT>
STRATA_HD void dequant_16_f32(
    const uint8_t* STRATA_RESTRICT row_ptr,
    float row_scale_f32,
    int k_start,
    const uint32_t* STRATA_RESTRICT grid_lut,
    float out[16]) {

    if constexpr (FMT == STRATA_FMT_INT8_ROW) {
        const int8_t* q = reinterpret_cast<const int8_t*>(row_ptr + k_start);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j] = (float) q[j] * row_scale_f32;
        }
    } else if constexpr (FMT == STRATA_FMT_Q8_0) {
        // block_q8_0: 2B half d, 32B int8 qs[32] -> 34 bytes (2-byte aligned).
        const int ib = k_start >> 5;
        const int h  = (k_start >> 4) & 1;
        const uint8_t* blk = row_ptr + (size_t) ib * sizeof(block_q8_0);
        const float d = fp16_bits_to_f32(read_u16_unaligned(blk));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2 + 16 * h);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j] = d * (float) qs[j];
        }
    } else if constexpr (FMT == STRATA_FMT_Q6_K) {
        // block_q6_K: ql[128], qh[64], scales[16], half d -> 210 bytes (2-byte aligned).
        const int ibs   = k_start >> 8;
        const int sub16 = (k_start >> 4) & 15;   // 0..15, each 16-elem group has a single scale!
        const int ip    = sub16 >> 3;            // 0 or 1
        const int qtr   = (sub16 >> 1) & 3;      // 0, 1, 2, 3 -> offsets 0, 32, 64, 96
        const int h16   = sub16 & 1;             // 0 or 1 (l = 0..15 or 16..31)

        const uint8_t* blk = row_ptr + (size_t) ibs * sizeof(block_q6_K);
        const uint8_t* ql  = blk + 64 * ip + 32 * (qtr & 1) + 16 * h16;
        const uint8_t* qh  = blk + 128 + 32 * ip + 16 * h16;
        const int8_t   sc  = reinterpret_cast<const int8_t*>(blk + 192)[sub16];
        const float    d   = fp16_bits_to_f32(read_u16_unaligned(blk + 208));
        const float    ds  = d * (float) sc;
        const int ql_shift = (qtr >= 2) ? 4 : 0;
        const int qh_shift = 2 * qtr;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int q = (int) (((ql[j] >> ql_shift) & 0xFu) | (((qh[j] >> qh_shift) & 3u) << 4)) - 32;
            out[j] = ds * (float) q;
        }
    } else if constexpr (FMT == STRATA_FMT_IQ3_XXS) {
        // block_iq3_xxs: half d (2B), qs[96] = 64B grid indices + 32B gas (8 x uint32) -> 98 bytes (2-byte aligned).
        const int ibs = k_start >> 8;
        const int ib  = (k_start >> 5) & 7;      // sub-block 0..7 of 32 elements
        const int h16 = (k_start >> 4) & 1;      // 0 -> il=0,1; 1 -> il=2,3

        const uint8_t* blk = row_ptr + (size_t) ibs * sizeof(block_iq3_xxs);
        const float d0 = fp16_bits_to_f32(read_u16_unaligned(blk));
        const uint8_t* q3 = blk + 2 + 8 * ib + 4 * h16;
        const uint32_t aux32 = read_u32_unaligned(blk + 2 + 64 + 4 * ib);
        const float dl = d0 * (0.5f + (float) (aux32 >> 28)) * 0.5f;

#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int il = 2 * h16 + u;
            const uint8_t signs = iq3_xxs_signs_from_7bit(aux32 >> (7 * il));
            const uint32_t g0 = grid_lut[q3[2 * u + 0]];
            const uint32_t g1 = grid_lut[q3[2 * u + 1]];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = (float) ((g0 >> (8 * j)) & 0xFFu);
                const float v1 = (float) ((g1 >> (8 * j)) & 0xFFu);
                out[8 * u + j + 0] = dl * v0 * ((signs & (1u << (j + 0))) ? -1.0f : 1.0f);
                out[8 * u + j + 4] = dl * v1 * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (FMT == STRATA_FMT_IQ3_S) {
        // block_iq3_s: half d (2B), qs[64], qh[8], signs[32], scales[4] -> 110 bytes (2-byte aligned).
        const int ibs = k_start >> 8;
        const int ib  = (k_start >> 5) & 7;
        const int h16 = (k_start >> 4) & 1;

        const uint8_t* blk = row_ptr + (size_t) ibs * sizeof(block_iq3_s);
        const float d0 = fp16_bits_to_f32(read_u16_unaligned(blk));
        const uint8_t* qs = blk + 2 + 8 * ib + 4 * h16;
        const uint32_t qh = blk[2 + 64 + ib];
        const uint8_t* sgn = blk + 2 + 64 + 8 + 4 * ib + 2 * h16;
        const uint8_t sc_byte = blk[2 + 64 + 8 + 32 + (ib >> 1)];
        const int sc_nib = (sc_byte >> (4 * (ib & 1))) & 0xF;
        const float dl = d0 * (float) (1 + 2 * sc_nib);

#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int il = 2 * h16 + u;
            const uint32_t idx0 = (uint32_t) qs[2 * u + 0] | ((qh << (8 - 2 * il)) & 256u);
            const uint32_t idx1 = (uint32_t) qs[2 * u + 1] | ((qh << (7 - 2 * il)) & 256u);
            const uint32_t g0 = grid_lut[idx0];
            const uint32_t g1 = grid_lut[idx1];
            const uint8_t signs = sgn[u];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = (float) ((g0 >> (8 * j)) & 0xFFu);
                const float v1 = (float) ((g1 >> (8 * j)) & 0xFFu);
                out[8 * u + j + 0] = dl * v0 * ((signs & (1u << (j + 0))) ? -1.0f : 1.0f);
                out[8 * u + j + 4] = dl * v1 * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (FMT == STRATA_FMT_IQ2_XXS) {
        // block_iq2_xxs: half d (2B), uint16_t qs[32] (64B) -> 66 bytes (2-byte aligned).
        const int ibs = k_start >> 8;
        const int ib  = (k_start >> 5) & 7;
        const int h16 = (k_start >> 4) & 1;

        const uint8_t* blk = row_ptr + (size_t) ibs * sizeof(block_iq2_xxs);
        const float d0 = fp16_bits_to_f32(read_u16_unaligned(blk));
        const uint32_t aux0 = read_u32_unaligned(blk + 2 + 8 * ib);
        const uint32_t aux1 = read_u32_unaligned(blk + 2 + 8 * ib + 4);
        const float db = d0 * (0.5f + (float) (aux1 >> 28)) * 0.25f;

#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int il = 2 * h16 + u;
            const uint32_t gidx = (aux0 >> (8 * il)) & 0xFFu;
            const uint64_t g = iq2xxs_grid[gidx];
            const uint8_t signs = iq3_xxs_signs_from_7bit(aux1 >> (7 * il));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = (float) ((g >> (8 * j)) & 0xFFu);
                out[8 * u + j] = db * v * ((signs & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (FMT == STRATA_FMT_IQ2_XS) {
        // block_iq2_xs: half d (2B), uint16_t qs[32] (64B), uint8_t scales[8] -> 74 bytes.
        const int ibs = k_start >> 8;
        const int ib  = (k_start >> 5) & 7;
        const int h16 = (k_start >> 4) & 1;

        const uint8_t* blk = row_ptr + (size_t) ibs * sizeof(block_iq2_xs);
        const float d0 = fp16_bits_to_f32(read_u16_unaligned(blk));
        const uint8_t sc_byte = blk[2 + 64 + ib];
        const uint32_t sc_nib = (h16 == 0) ? (sc_byte & 0xFu) : (sc_byte >> 4);
        const float db = d0 * (0.5f + (float) sc_nib) * 0.25f;

#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int il = 2 * h16 + u;
            const uint16_t q16 = read_u16_unaligned(blk + 2 + 8 * ib + 2 * il);
            const uint64_t g = iq2xs_grid[q16 & 511u];
            const uint8_t signs = iq3_xxs_signs_from_7bit((uint32_t) q16 >> 9);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = (float) ((g >> (8 * j)) & 0xFFu);
                out[8 * u + j] = db * v * ((signs & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (FMT == STRATA_FMT_IQ2_S) {
        // block_iq2_s: half d (2B), uint8_t qs[64] (32B grid lo + 32B signs), qh[8], scales[8] -> 82 bytes.
        const int ibs = k_start >> 8;
        const int ib  = (k_start >> 5) & 7;
        const int h16 = (k_start >> 4) & 1;

        const uint8_t* blk = row_ptr + (size_t) ibs * sizeof(block_iq2_s);
        const float d0 = fp16_bits_to_f32(read_u16_unaligned(blk));
        const uint8_t* qs_lo = blk + 2 + 4 * ib;
        const uint8_t* sgn   = blk + 2 + 32 + 4 * ib;
        const uint32_t qh    = blk[2 + 64 + ib];
        const uint8_t sc_byte = blk[2 + 64 + 8 + ib];
        const uint32_t sc_nib = (h16 == 0) ? (sc_byte & 0xFu) : (sc_byte >> 4);
        const float dl = d0 * (0.5f + (float) sc_nib) * 0.25f;

#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int il = 2 * h16 + u;
            const uint32_t gidx = (uint32_t) qs_lo[il] | ((qh << (8 - 2 * il)) & 0x300u);
            const uint64_t g = iq2s_grid[gidx];
            const uint8_t signs = sgn[il];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = (float) ((g >> (8 * j)) & 0xFFu);
                out[8 * u + j] = dl * v * ((signs & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (FMT == STRATA_FMT_IQ1_M) {
        // block_iq1_m: qs[32], qh[16], scales[8] -> 56 bytes.
        const int ibs = k_start >> 8;
        const int ib  = (k_start >> 5) & 7;
        const int h16 = (k_start >> 4) & 1;

        const uint8_t* blk = row_ptr + (size_t) ibs * sizeof(block_iq1_m);
        const uint16_t sc0 = read_u16_unaligned(blk + 48 + 0);
        const uint16_t sc1 = read_u16_unaligned(blk + 48 + 2);
        const uint16_t sc2 = read_u16_unaligned(blk + 48 + 4);
        const uint16_t sc3 = read_u16_unaligned(blk + 48 + 6);
        const uint16_t scale_u16 = (uint16_t) ((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                               ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const float d0 = fp16_bits_to_f32(scale_u16);
        const uint16_t sc_word = (ib >> 1) == 0 ? sc0 : ((ib >> 1) == 1 ? sc1 : ((ib >> 1) == 2 ? sc2 : sc3));
        const uint32_t sc3b = (sc_word >> (6 * (ib & 1) + 3 * h16)) & 0x7u;
        const float dl = d0 * (float) (2u * sc3b + 1u);

        const uint8_t* qs_p = blk + 4 * ib + 2 * h16;
        const uint8_t  qh_b = blk[32 + 2 * ib + h16];

#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t gidx = (uint32_t) qs_p[u] | (((uint32_t) qh_b << (8 - 4 * u)) & 0x700u);
            const bool neg = (qh_b & (u == 0 ? 0x08u : 0x80u)) != 0u;
#ifdef __CUDACC__
            const float delta = neg ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);
            const uint32_t g32 = iq1s_grid_gpu[gidx];
            const uint32_t lo = g32 & 0x0F0F0F0Fu;
            const uint32_t hi = (g32 >> 4) & 0x0F0F0F0Fu;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[8 * u + j + 0] = dl * ((float) ((lo >> (8 * j)) & 0xFFu) + delta);
                out[8 * u + j + 4] = dl * ((float) ((hi >> (8 * j)) & 0xFFu) + delta);
            }
#else
            const float delta = neg ? -IQ1S_DELTA : IQ1S_DELTA;
            const uint64_t g64 = iq1s_grid[gidx];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                out[8 * u + j] = dl * ((float) (int8_t) ((g64 >> (8 * j)) & 0xFFu) + delta);
            }
#endif
        }
    } else if constexpr (FMT == STRATA_FMT_Q4_K) {
        // block_q4_K: half d (2B), half dmin (2B), uint8_t scales[12], uint8_t qs[128] -> 144 bytes.
        const int ibs = k_start >> 8;
        const int is  = (k_start >> 5) & 7;
        const int h16 = (k_start >> 4) & 1;

        const uint8_t* blk = row_ptr + (size_t) ibs * sizeof(block_q4_K);
        const float d    = fp16_bits_to_f32(read_u16_unaligned(blk));
        const float dmin = fp16_bits_to_f32(read_u16_unaligned(blk + 2));
        const uint8_t* sc_ptr = blk + 4;
        uint8_t sc, m;
        if (is < 4) {
            sc = sc_ptr[is] & 63u;
            m  = sc_ptr[is + 4] & 63u;
        } else {
            sc = (uint8_t) ((sc_ptr[is + 4] & 0xFu) | ((sc_ptr[is - 4] >> 6) << 4));
            m  = (uint8_t) ((sc_ptr[is + 4] >> 4)   | ((sc_ptr[is - 0] >> 6) << 4));
        }
        const float d1 = d * (float) sc;
        const float m1 = dmin * (float) m;
        const uint8_t* q = blk + 16 + 32 * (is >> 1) + 16 * h16;
        const int shift = 4 * (is & 1);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j] = d1 * (float) ((q[j] >> shift) & 0xFu) - m1;
        }
    } else if constexpr (FMT == STRATA_FMT_BF16) {
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(row_ptr) + k_start;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t bits = (uint32_t) bp[j] << 16;
            float f;
            memcpy(&f, &bits, sizeof(f));
            out[j] = f;
        }
    }
}

#ifdef __CUDACC__

// Pack 16 floats into 8 __nv_bfloat162 -> two 128-bit uint4 stores (16 bf16 = 32 bytes).
STRATA_D void pack_16_f32_to_bf16(const float in[16], __nv_bfloat16* __restrict__ dst) {
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    __nv_bfloat162 b0 = __floats2bfloat162_rn(in[0],  in[1]);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(in[2],  in[3]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(in[4],  in[5]);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(in[6],  in[7]);
    __nv_bfloat162 b4 = __floats2bfloat162_rn(in[8],  in[9]);
    __nv_bfloat162 b5 = __floats2bfloat162_rn(in[10], in[11]);
    __nv_bfloat162 b6 = __floats2bfloat162_rn(in[12], in[13]);
    __nv_bfloat162 b7 = __floats2bfloat162_rn(in[14], in[15]);
    uint4 v0, v1;
    v0.x = *reinterpret_cast<const uint32_t*>(&b0);
    v0.y = *reinterpret_cast<const uint32_t*>(&b1);
    v0.z = *reinterpret_cast<const uint32_t*>(&b2);
    v0.w = *reinterpret_cast<const uint32_t*>(&b3);
    v1.x = *reinterpret_cast<const uint32_t*>(&b4);
    v1.y = *reinterpret_cast<const uint32_t*>(&b5);
    v1.z = *reinterpret_cast<const uint32_t*>(&b6);
    v1.w = *reinterpret_cast<const uint32_t*>(&b7);
    d4[0] = v0;
    d4[1] = v1;
}

// Fast device specialization for INT8_ROW (single 128-bit load -> 16 bf16).
template <int FMT>
STRATA_D void dequant_16_to_smem_bf16(
    const uint8_t* __restrict__ row_ptr,
    float row_scale_f32,
    int k_start,
    const uint32_t* __restrict__ grid_lut,
    __nv_bfloat16* __restrict__ dst_smem) {
    if constexpr (FMT == STRATA_FMT_BF16) {
        const uint4* src4 = reinterpret_cast<const uint4*>(row_ptr + (size_t) k_start * 2u);
        uint4* dst4 = reinterpret_cast<uint4*>(dst_smem);
        dst4[0] = src4[0];
        dst4[1] = src4[1];
    } else if constexpr (FMT == STRATA_FMT_INT8_ROW) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + k_start);
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
        float tmp[16];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = ws[w];
            tmp[4 * w + 0] = (float) (int8_t) (v & 0xFFu) * row_scale_f32;
            tmp[4 * w + 1] = (float) (int8_t) ((v >> 8) & 0xFFu) * row_scale_f32;
            tmp[4 * w + 2] = (float) (int8_t) ((v >> 16) & 0xFFu) * row_scale_f32;
            tmp[4 * w + 3] = (float) (int8_t) (v >> 24) * row_scale_f32;
        }
        pack_16_f32_to_bf16(tmp, dst_smem);
    } else {
        float tmp[16];
        dequant_16_f32<FMT>(row_ptr, row_scale_f32, k_start, grid_lut, tmp);
        pack_16_f32_to_bf16(tmp, dst_smem);
    }
}

// Stage IQ3 grid table into shared memory (avoids __constant__ cache serialization on divergent lookups).
template <int FMT, int THREADS>
STRATA_D void stage_grid_lut(uint32_t* __restrict__ s_grid, int tid) {
    if constexpr (FMT == STRATA_FMT_IQ3_XXS) {
        for (int i = tid; i < 256; i += THREADS) {
            s_grid[i] = iq3xxs_grid[i];
        }
    } else if constexpr (FMT == STRATA_FMT_IQ3_S) {
        for (int i = tid; i < 512; i += THREADS) {
            s_grid[i] = iq3s_grid[i];
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// sm_80+ (Ada sm_89 & Blackwell sm_120) Tensor Core BF16 MMA and ldmatrix helpers.
// ------------------------------------------------------------------------------------------------------------------

STRATA_D uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

STRATA_D void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#else
    (void) smem_ptr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

STRATA_D void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#else
    (void) smem_ptr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

STRATA_D void mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

#endif  // __CUDACC__

}  // namespace strata::train
