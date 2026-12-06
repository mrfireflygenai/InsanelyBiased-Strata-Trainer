// train/tests/test_dequant_cpu.cpp - Zero-GPU CPU verification of our 16-element dequantizers
// (Q8_0, Q6_K, IQ3_XXS, IQ3_S) against llama.cpp's ggml-quants.c reference dequantizers.
//
// Quantization formats follow llama.cpp / ggml (MIT License).
// Copyright (c) 2023-2026 The ggml authors.
// Copyright (c) 2026 Strata contributors.
#include "gguf_dequant.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
#include "ggml-quants.h"
}

namespace {

// Minimal ggml fp16 <-> fp32 helpers needed by ggml-quants.c when compiled standalone without ggml.c.
extern "C" float ggml_fp16_to_fp32(ggml_fp16_t x) {
    return strata::train::fp16_bits_to_f32(static_cast<uint16_t>(x));
}

extern "C" ggml_fp16_t ggml_fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (ggml_fp16_t) sign;
    if (exp >= 31) return (ggml_fp16_t) (sign | 0x7C00u);
    return (ggml_fp16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

extern "C" float ggml_table_f32_f16[1 << 16] = {};

extern "C" void ggml_abort(const char* file, int line, const char* fmt, ...) {
    std::fprintf(stderr, "ggml_abort at %s:%d: %s\n", file, line, fmt);
    std::abort();
}
extern "C" size_t ggml_type_size(enum ggml_type) { return 0; }
extern "C" size_t ggml_row_size(enum ggml_type, int64_t) { return 0; }
extern "C" const char* ggml_type_name(enum ggml_type) { return ""; }

void init_fp16_table() {
    for (uint32_t i = 0; i < (1u << 16); ++i) {
        ggml_table_f32_f16[i] = strata::train::fp16_bits_to_f32(static_cast<uint16_t>(i));
    }
}

uint16_t random_finite_fp16(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    return static_cast<uint16_t>(ggml_fp32_to_fp16(dist(rng)));
}

template <int FMT, typename RefFn>
bool check_format(const char* name, int K, const uint32_t* lut, RefFn ref_fn, std::mt19937& rng) {
    const size_t row_bytes = strata::train::weight_row_bytes(FMT, K);
    const int n_rows = 32;
    std::vector<uint8_t> raw((size_t) n_rows * row_bytes);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (uint8_t& b : raw) b = (uint8_t) byte_dist(rng);

    // Replace all fp16 scale fields with clean finite non-NaN fp16 values.
    for (int r = 0; r < n_rows; ++r) {
        uint8_t* row = raw.data() + (size_t) r * row_bytes;
        if constexpr (FMT == STRATA_FMT_Q8_0) {
            for (int ib = 0; ib < K / QK8_0; ++ib) {
                uint16_t d = random_finite_fp16(rng);
                memcpy(row + (size_t) ib * sizeof(block_q8_0), &d, 2);
            }
        } else if constexpr (FMT == STRATA_FMT_Q6_K) {
            for (int ib = 0; ib < K / QK_K; ++ib) {
                uint16_t d = random_finite_fp16(rng);
                memcpy(row + (size_t) ib * sizeof(block_q6_K) + 208, &d, 2);
            }
        } else if constexpr (FMT == STRATA_FMT_IQ3_XXS) {
            for (int ib = 0; ib < K / QK_K; ++ib) {
                uint16_t d = random_finite_fp16(rng);
                memcpy(row + (size_t) ib * sizeof(block_iq3_xxs), &d, 2);
            }
        } else if constexpr (FMT == STRATA_FMT_IQ3_S) {
            for (int ib = 0; ib < K / QK_K; ++ib) {
                uint16_t d = random_finite_fp16(rng);
                memcpy(row + (size_t) ib * sizeof(block_iq3_s), &d, 2);
            }
        } else if constexpr (FMT == STRATA_FMT_IQ2_XXS) {
            for (int ib = 0; ib < K / QK_K; ++ib) {
                uint16_t d = random_finite_fp16(rng);
                memcpy(row + (size_t) ib * sizeof(block_iq2_xxs), &d, 2);
            }
        } else if constexpr (FMT == STRATA_FMT_IQ2_XS) {
            for (int ib = 0; ib < K / QK_K; ++ib) {
                uint16_t d = random_finite_fp16(rng);
                memcpy(row + (size_t) ib * sizeof(block_iq2_xs), &d, 2);
            }
        } else if constexpr (FMT == STRATA_FMT_IQ2_S) {
            for (int ib = 0; ib < K / QK_K; ++ib) {
                uint16_t d = random_finite_fp16(rng);
                memcpy(row + (size_t) ib * sizeof(block_iq2_s), &d, 2);
            }
        } else if constexpr (FMT == STRATA_FMT_IQ1_M) {
            for (int ib = 0; ib < K / QK_K; ++ib) {
                // Keep the 4 high nibbles of scales[0..3] (the packed fp16 scale d) finite non-NaN!
                uint16_t d = random_finite_fp16(rng);
                uint8_t* sc_bytes = row + (size_t) ib * sizeof(block_iq1_m) + 48;
                uint16_t sc[4];
                memcpy(sc, sc_bytes, 8);
                sc[0] = (uint16_t) ((sc[0] & 0x0FFFu) | ((d & 0x000Fu) << 12));
                sc[1] = (uint16_t) ((sc[1] & 0x0FFFu) | ((d & 0x00F0u) << 8));
                sc[2] = (uint16_t) ((sc[2] & 0x0FFFu) | ((d & 0x0F00u) << 4));
                sc[3] = (uint16_t) ((sc[3] & 0x0FFFu) | (d & 0xF000u));
                memcpy(sc_bytes, sc, 8);
            }
        } else if constexpr (FMT == STRATA_FMT_Q4_K) {
            for (int ib = 0; ib < K / QK_K; ++ib) {
                uint16_t d = random_finite_fp16(rng);
                uint16_t dm = random_finite_fp16(rng);
                memcpy(row + (size_t) ib * sizeof(block_q4_K), &d, 2);
                memcpy(row + (size_t) ib * sizeof(block_q4_K) + 2, &dm, 2);
            }
        }
    }

    std::vector<float> ref(K), ours(K);
    double max_abs = 0.0;
    double max_rel = 0.0;
    for (int r = 0; r < n_rows; ++r) {
        const uint8_t* row = raw.data() + (size_t) r * row_bytes;
        ref_fn(row, ref.data(), K);
        for (int k = 0; k < K; k += 16) {
            strata::train::dequant_16_f32<FMT>(row, 1.0f, k, lut, ours.data() + k);
        }
        for (int k = 0; k < K; ++k) {
            const double diff = std::fabs((double) ours[k] - (double) ref[k]);
            max_abs = std::max(max_abs, diff);
            const double denom = std::max(1e-12, std::fabs((double) ref[k]));
            max_rel = std::max(max_rel, diff / denom);
        }
    }
    const bool ok = (max_abs <= 1e-6);
    std::printf("[%s] %-8s (K=%d, %d rows): max_abs=%.3e max_rel=%.3e\n",
                ok ? "PASS" : "FAIL", name, K, n_rows, max_abs, max_rel);
    return ok;
}

}  // namespace

int main() {
    init_fp16_table();
    std::mt19937 rng(20261206);
    bool ok = true;
    for (int K : {512, 1536, 2048}) {
        ok &= check_format<STRATA_FMT_Q8_0>("Q8_0", K, nullptr,
            [](const void* x, float* y, int64_t k) { dequantize_row_q8_0((const block_q8_0*) x, y, k); }, rng);
        ok &= check_format<STRATA_FMT_Q6_K>("Q6_K", K, nullptr,
            [](const void* x, float* y, int64_t k) { dequantize_row_q6_K((const block_q6_K*) x, y, k); }, rng);
        ok &= check_format<STRATA_FMT_Q4_K>("Q4_K", K, nullptr,
            [](const void* x, float* y, int64_t k) { dequantize_row_q4_K((const block_q4_K*) x, y, k); }, rng);
        ok &= check_format<STRATA_FMT_IQ3_XXS>("IQ3_XXS", K, iq3xxs_grid,
            [](const void* x, float* y, int64_t k) { dequantize_row_iq3_xxs((const block_iq3_xxs*) x, y, k); }, rng);
        ok &= check_format<STRATA_FMT_IQ3_S>("IQ3_S", K, iq3s_grid,
            [](const void* x, float* y, int64_t k) { dequantize_row_iq3_s((const block_iq3_s*) x, y, k); }, rng);
        ok &= check_format<STRATA_FMT_IQ2_XXS>("IQ2_XXS", K, nullptr,
            [](const void* x, float* y, int64_t k) { dequantize_row_iq2_xxs((const block_iq2_xxs*) x, y, k); }, rng);
        ok &= check_format<STRATA_FMT_IQ2_XS>("IQ2_XS", K, nullptr,
            [](const void* x, float* y, int64_t k) { dequantize_row_iq2_xs((const block_iq2_xs*) x, y, k); }, rng);
        ok &= check_format<STRATA_FMT_IQ2_S>("IQ2_S", K, nullptr,
            [](const void* x, float* y, int64_t k) { dequantize_row_iq2_s((const block_iq2_s*) x, y, k); }, rng);
        ok &= check_format<STRATA_FMT_IQ1_M>("IQ1_M", K, nullptr,
            [](const void* x, float* y, int64_t k) { dequantize_row_iq1_m((const block_iq1_m*) x, y, k); }, rng);
    }
    return ok ? 0 : 1;
}
