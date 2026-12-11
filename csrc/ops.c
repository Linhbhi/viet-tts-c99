#define _POSIX_C_SOURCE 200809L
/*
 * Pure C99 neural kernels with optional SIMD fast paths (ARM64 NEON, x86-64 AVX2, WASM SIMD128).
 * Features:
 *   - ARM64 NEON 4x4 register-blocked W8A8 (vmull_s8 + vmlal_high_s8 + vpadalq_s16) microkernel
 *   - Q4_G32 (4-bit symmetric group-32 + FP16 scale) W4A8 microkernel (~6x smaller than FP32)
 *   - Parallel L1-cache-fused Conv1D (fused leaky_relu + im2col + W8A8/W4A8 + residual add)
 *   - Persistent POSIX pthread pool with automatic core-count detection (zero external deps)
 */
#include "ops.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef VTTS_USE_THREADS
#include <pthread.h>
#include <unistd.h>
#endif

#if defined(__aarch64__) && !defined(VTTS_SCALAR_ONLY)
#include <arm_neon.h>
#define VTTS_USE_NEON 1
#elif defined(__AVX2__) && !defined(VTTS_SCALAR_ONLY)
#include <immintrin.h>
#define VTTS_USE_AVX2 1
#elif defined(__wasm_simd128__) && !defined(VTTS_SCALAR_ONLY)
#include <wasm_simd128.h>
#define VTTS_USE_WASM_SIMD 1
#endif

const char *vtts_active_simd_name(void) {
#if defined(VTTS_USE_NEON) && defined(__ARM_FEATURE_DOTPROD)
    return "arm64-neon-sdot";
#elif defined(VTTS_USE_NEON)
    return "arm64-neon-i8";
#elif defined(VTTS_USE_AVX2)
    return "x86_64-avx2-i8";
#elif defined(VTTS_USE_WASM_SIMD)
    return "wasm-simd128-i8";
#else
    return "portable-scalar";
#endif
}

/* ---- IEEE-754 FP16 -> FP32 Helper (strict-aliasing-safe C99) ---- */

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            /* Subnormal */
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(float));
    return out;
}

/* ---- Arena Allocator ---- */

static size_t align64(size_t v) {
    return (v + 63u) & ~(size_t)63u;
}

int vtts_arena_init(VttsArena *a, size_t cap_bytes) {
    a->base = (uint8_t *)malloc(cap_bytes + 64u);
    if (!a->base) {
        a->cap = 0;
        a->used = 0;
        return -1;
    }
    a->cap = cap_bytes;
    a->used = 0;
    return 0;
}

void vtts_arena_free(VttsArena *a) {
    free(a->base);
    a->base = NULL;
    a->cap = 0;
    a->used = 0;
}

void vtts_arena_reset(VttsArena *a) {
    a->used = 0;
}

size_t vtts_arena_mark(const VttsArena *a) {
    return a->used;
}

void vtts_arena_restore(VttsArena *a, size_t mark) {
    a->used = mark;
}

float *vtts_arena_alloc_f32(VttsArena *a, size_t count) {
    size_t bytes = align64(count * sizeof(float));
    if (a->used + bytes > a->cap) return NULL;
    uintptr_t base_addr = (uintptr_t)(a->base + a->used);
    uintptr_t aligned_addr = (base_addr + 63u) & ~(uintptr_t)63u;
    size_t pad = (size_t)(aligned_addr - base_addr);
    if (a->used + pad + bytes > a->cap) return NULL;
    float *ptr = (float *)aligned_addr;
    a->used += pad + bytes;
    return ptr;
}

/* ---- Positional Encoding ---- */

void vtts_add_sinusoidal_pe(float *x, int L, int D) {
    const float neg_log_10000 = -9.210340371976184f;
    for (int pos = 0; pos < L; pos++) {
        float *row = x + (size_t)pos * (size_t)D;
        for (int i = 0; i < D; i += 2) {
            float div = expf((float)i * (neg_log_10000 / (float)D));
            float ang = (float)pos * div;
            row[i] += sinf(ang);
            if (i + 1 < D) row[i + 1] += cosf(ang);
        }
    }
}

/* ---- Depthwise Conv1D (Symmetric Zero-Padding with optional dilation) ---- */

void vtts_conv1d_dw_dilated(const float *x, const float *w, const float *b, float *out,
                            int T, int D, int K, int dilation) {
    int pad = (K / 2) * dilation;
    for (int t = 0; t < T; t++) {
        float *o = out + (size_t)t * (size_t)D;
        memcpy(o, b, (size_t)D * sizeof(float));
        for (int k = 0; k < K; k++) {
            int src_t = t + k * dilation - pad;
            if (src_t < 0 || src_t >= T) continue;
            const float *in_row = x + (size_t)src_t * (size_t)D;
            for (int d = 0; d < D; d++) {
                o[d] += in_row[d] * w[(size_t)d * (size_t)K + (size_t)k];
            }
        }
    }
}

void vtts_conv1d_dw(const float *x, const float *w, const float *b, float *out, int T, int D, int K) {
    vtts_conv1d_dw_dilated(x, w, b, out, T, D, K, 1);
}

/* ---- LayerNorm (no-affine folded & full affine) ---- */

void vtts_layernorm_no_affine(float *x, int T, int D, float eps) {
    const float inv_d = 1.0f / (float)D;
    for (int t = 0; t < T; t++) {
        float *row = x + (size_t)t * (size_t)D;
        float sum = 0.0f;
        for (int d = 0; d < D; d++) sum += row[d];
        float mean = sum * inv_d;

        float var_sum = 0.0f;
        for (int d = 0; d < D; d++) {
            float diff = row[d] - mean;
            var_sum += diff * diff;
        }
        float inv_std = 1.0f / sqrtf(var_sum * inv_d + eps);
        for (int d = 0; d < D; d++) {
            row[d] = (row[d] - mean) * inv_std;
        }
    }
}

void vtts_layernorm_affine(float *x, const float *gamma, const float *beta, int T, int D, float eps) {
    const float inv_d = 1.0f / (float)D;
    for (int t = 0; t < T; t++) {
        float *row = x + (size_t)t * (size_t)D;
        float sum = 0.0f;
        for (int d = 0; d < D; d++) sum += row[d];
        float mean = sum * inv_d;

        float var_sum = 0.0f;
        for (int d = 0; d < D; d++) {
            float diff = row[d] - mean;
            var_sum += diff * diff;
        }
        float inv_std = 1.0f / sqrtf(var_sum * inv_d + eps);
        for (int d = 0; d < D; d++) {
            row[d] = (row[d] - mean) * inv_std * gamma[d] + beta[d];
        }
    }
}

/* ---- GELU & Elementwise Helpers ---- */

void vtts_gelu_tanh_inplace(float *x, size_t n) {
    const float c = 0.7978845608028654f;
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        float inner = c * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + tanhf(inner));
    }
}

void vtts_add_inplace(float *dst, const float *src, size_t n) {
    size_t i = 0;
#if defined(VTTS_USE_NEON)
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(dst + i,     vaddq_f32(vld1q_f32(dst + i),     vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
#endif
    for (; i < n; i++) {
        dst[i] += src[i];
    }
}

/* ---- Dynamic Per-Row INT8 Activation Quantization ([-127, +127]) ---- */

static inline int8_t clamp_i8_127(int v) {
    if (v > 127) return 127;
    if (v < -127) return -127;
    return (int8_t)v;
}

static float quantize_row_i8(const float *x, int8_t *xq, int n) {
#if defined(VTTS_USE_NEON)
    float32x4_t vmax = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
    }
    float amax = vmaxvq_f32(vmax);
    for (; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    if (amax < 1e-12f) {
        memset(xq, 0, (size_t)n);
        return 0.0f;
    }
    float inv_s = 127.0f / amax;
    float32x4_t vinv = vdupq_n_f32(inv_s);
    int16x8_t v_min16 = vdupq_n_s16(-127);
    int16x8_t v_max16 = vdupq_n_s16(127);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        int32x4_t q0 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(x + i),      vinv));
        int32x4_t q1 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4),  vinv));
        int32x4_t q2 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8),  vinv));
        int32x4_t q3 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv));
        int16x8_t p0 = vmaxq_s16(v_min16, vminq_s16(v_max16, vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))));
        int16x8_t p1 = vmaxq_s16(v_min16, vminq_s16(v_max16, vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3))));
        vst1q_s8(xq + i, vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1)));
    }
    for (; i < n; i++) {
        float scaled = x[i] * inv_s;
        int q = (int)(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
        xq[i] = clamp_i8_127(q);
    }
    return amax * (1.0f / 127.0f);
#else
    float amax = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    if (amax < 1e-12f) {
        memset(xq, 0, (size_t)n);
        return 0.0f;
    }
    float inv_s = 127.0f / amax;
    for (int i = 0; i < n; i++) {
        float scaled = x[i] * inv_s;
        int q = (int)(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
        xq[i] = clamp_i8_127(q);
    }
    return amax * (1.0f / 127.0f);
#endif
}

/* Gather Conv1D receptive field for frame t (with optional leaky_relu) and quantize to int8 in L1. */
static float gather_and_quantize_conv1d_row(const float *x, int T, int in_c, int k, int dilation,
                                            int t, float lrelu_slope, int8_t *xq) {
    const int pad = (k / 2) * dilation;
    const int in_dim = k * in_c;
    float amax = 0.0f;
    int do_lrelu = (lrelu_slope != 0.0f);

    /* Pass 1: find amax across the k valid neighbor frames */
    for (int ki = 0; ki < k; ki++) {
        int src_t = t + ki * dilation - pad;
        if (src_t < 0 || src_t >= T) continue;
        const float *src = x + (size_t)src_t * (size_t)in_c;
#if defined(VTTS_USE_NEON)
        float32x4_t vmax = vdupq_n_f32(amax);
        float32x4_t vzero = vdupq_n_f32(0.0f);
        float32x4_t vslp = vdupq_n_f32(lrelu_slope);
        int i = 0;
        if (do_lrelu) {
            for (; i + 4 <= in_c; i += 4) {
                float32x4_t v = vld1q_f32(src + i);
                v = vbslq_f32(vcgtq_f32(v, vzero), v, vmulq_f32(v, vslp));
                vmax = vmaxq_f32(vmax, vabsq_f32(v));
            }
        } else {
            for (; i + 4 <= in_c; i += 4) {
                vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i)));
            }
        }
        amax = vmaxvq_f32(vmax);
        for (; i < in_c; i++) {
            float v = src[i];
            if (do_lrelu && v < 0.0f) v *= lrelu_slope;
            float a = fabsf(v);
            if (a > amax) amax = a;
        }
#else
        for (int i = 0; i < in_c; i++) {
            float v = src[i];
            if (do_lrelu && v < 0.0f) v *= lrelu_slope;
            float a = fabsf(v);
            if (a > amax) amax = a;
        }
#endif
    }

    if (amax < 1e-12f) {
        memset(xq, 0, (size_t)in_dim);
        return 0.0f;
    }

    /* Pass 2: gather + leaky_relu + quantize directly into L1 int8_t buffer */
    float inv_s = 127.0f / amax;
    for (int ki = 0; ki < k; ki++) {
        int8_t *dst = xq + (size_t)ki * (size_t)in_c;
        int src_t = t + ki * dilation - pad;
        if (src_t < 0 || src_t >= T) {
            memset(dst, 0, (size_t)in_c);
            continue;
        }
        const float *src = x + (size_t)src_t * (size_t)in_c;
#if defined(VTTS_USE_NEON)
        float32x4_t vinv = vdupq_n_f32(inv_s);
        float32x4_t vzero = vdupq_n_f32(0.0f);
        float32x4_t vslp = vdupq_n_f32(lrelu_slope);
        int16x8_t v_min16 = vdupq_n_s16(-127);
        int16x8_t v_max16 = vdupq_n_s16(127);
        int i = 0;
        for (; i + 16 <= in_c; i += 16) {
            float32x4_t v0 = vld1q_f32(src + i);
            float32x4_t v1 = vld1q_f32(src + i + 4);
            float32x4_t v2 = vld1q_f32(src + i + 8);
            float32x4_t v3 = vld1q_f32(src + i + 12);
            if (do_lrelu) {
                v0 = vbslq_f32(vcgtq_f32(v0, vzero), v0, vmulq_f32(v0, vslp));
                v1 = vbslq_f32(vcgtq_f32(v1, vzero), v1, vmulq_f32(v1, vslp));
                v2 = vbslq_f32(vcgtq_f32(v2, vzero), v2, vmulq_f32(v2, vslp));
                v3 = vbslq_f32(vcgtq_f32(v3, vzero), v3, vmulq_f32(v3, vslp));
            }
            int32x4_t q0 = vcvtaq_s32_f32(vmulq_f32(v0, vinv));
            int32x4_t q1 = vcvtaq_s32_f32(vmulq_f32(v1, vinv));
            int32x4_t q2 = vcvtaq_s32_f32(vmulq_f32(v2, vinv));
            int32x4_t q3 = vcvtaq_s32_f32(vmulq_f32(v3, vinv));
            int16x8_t p0 = vmaxq_s16(v_min16, vminq_s16(v_max16, vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))));
            int16x8_t p1 = vmaxq_s16(v_min16, vminq_s16(v_max16, vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3))));
            vst1q_s8(dst + i, vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1)));
        }
        for (; i < in_c; i++) {
            float v = src[i];
            if (do_lrelu && v < 0.0f) v *= lrelu_slope;
            float sc = v * inv_s;
            int q = (int)(sc >= 0.0f ? (sc + 0.5f) : (sc - 0.5f));
            dst[i] = clamp_i8_127(q);
        }
#else
        for (int i = 0; i < in_c; i++) {
            float v = src[i];
            if (do_lrelu && v < 0.0f) v *= lrelu_slope;
            float sc = v * inv_s;
            int q = (int)(sc >= 0.0f ? (sc + 0.5f) : (sc - 0.5f));
            dst[i] = clamp_i8_127(q);
        }
#endif
    }
    return amax * (1.0f / 127.0f);
}

/* ---- Scalar Linear Reference (exact W8A8 / W4A8 / FP32) ---- */

void vtts_linear_fp32_scalar(const float *x, const float *w, const float *b, float *out,
                             int T, int in_dim, int out_dim) {
    for (int t = 0; t < T; t++) {
        const float *xr = x + (size_t)t * (size_t)in_dim;
        float *yr = out + (size_t)t * (size_t)out_dim;
        for (int o = 0; o < out_dim; o++) {
            const float *wr = w + (size_t)o * (size_t)in_dim;
            float acc = b ? b[o] : 0.0f;
            for (int i = 0; i < in_dim; i++) {
                acc += xr[i] * wr[i];
            }
            yr[o] = acc;
        }
    }
}

void vtts_linear_q8_scalar(const float *x, const int8_t *w_q8, const float *scales, const float *b,
                           float *out, int T, int in_dim, int out_dim) {
    int8_t stack_xq[4096];
    int8_t *xq = (in_dim <= 4096) ? stack_xq : (int8_t *)malloc((size_t)in_dim);
    if (!xq) return;
    for (int t = 0; t < T; t++) {
        const float *xr = x + (size_t)t * (size_t)in_dim;
        float *yr = out + (size_t)t * (size_t)out_dim;
        float xs = quantize_row_i8(xr, xq, in_dim);
        for (int o = 0; o < out_dim; o++) {
            const int8_t *wr = w_q8 + (size_t)o * (size_t)in_dim;
            int32_t acc = 0;
            for (int i = 0; i < in_dim; i++) {
                acc += (int32_t)xq[i] * (int32_t)wr[i];
            }
            yr[o] = (b ? b[o] : 0.0f) + (float)acc * (xs * scales[o]);
        }
    }
    if (xq != stack_xq) free(xq);
}

void vtts_linear_q4_scalar(const float *x, const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                           float *out, int T, int in_dim, int out_dim) {
    int n_groups = in_dim / 32;
    int8_t stack_xq[4096];
    int8_t *xq = (in_dim <= 4096) ? stack_xq : (int8_t *)malloc((size_t)in_dim);
    if (!xq) return;
    for (int t = 0; t < T; t++) {
        const float *xr = x + (size_t)t * (size_t)in_dim;
        float *yr = out + (size_t)t * (size_t)out_dim;
        float xs = quantize_row_i8(xr, xq, in_dim);
        for (int o = 0; o < out_dim; o++) {
            const uint8_t *wr = w_q4 + (size_t)o * (size_t)(in_dim / 2);
            const uint16_t *sr = scales_f16 + (size_t)o * (size_t)n_groups;
            float sum = 0.0f;
            for (int g = 0; g < n_groups; g++) {
                const uint8_t *gp = wr + (size_t)g * 16u;
                const int8_t *xp = xq + (size_t)g * 32u;
                int32_t acc = 0;
                for (int j = 0; j < 16; j++) {
                    int32_t w_lo = (int32_t)(gp[j] & 0x0Fu) - 8;
                    int32_t w_hi = (int32_t)(gp[j] >> 4) - 8;
                    acc += (int32_t)xp[j] * w_lo + (int32_t)xp[j + 16] * w_hi;
                }
                sum += (float)acc * f16_to_f32(sr[g]);
            }
            yr[o] = (b ? b[o] : 0.0f) + sum * xs;
        }
    }
    if (xq != stack_xq) free(xq);
}

/* ---- SIMD-Accelerated Single-Thread Range Kernels ---- */

#if defined(VTTS_USE_NEON)

#if defined(__ARM_FEATURE_DOTPROD)
#define NEON_SDOT_S8(acc, vx, vw) vdotq_s32((acc), (vx), (vw))
#else
static inline int32x4_t neon_sdot_s8_fallback(int32x4_t acc, int8x16_t vx, int8x16_t vw) {
    return vpadalq_s16(acc, vmlal_high_s8(vmull_s8(vget_low_s8(vx), vget_low_s8(vw)), vx, vw));
}
#define NEON_SDOT_S8(acc, vx, vw) neon_sdot_s8_fallback((acc), (vx), (vw))
#endif

static inline float neon_dot_fp32(const float *a, const float *b, int n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),     vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    acc0 = vaddq_f32(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(acc0);
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

static void linear_fp32_4rows(const float *x0, const float *x1, const float *x2, const float *x3,
                              const float *w, const float *b,
                              float *y0, float *y1, float *y2, float *y3,
                              int o0, int o1, int in_dim) {
    int o = o0;
    for (; o + 4 <= o1; o += 4) {
        const float *w0 = w + (size_t)(o + 0) * (size_t)in_dim;
        const float *w1 = w + (size_t)(o + 1) * (size_t)in_dim;
        const float *w2 = w + (size_t)(o + 2) * (size_t)in_dim;
        const float *w3 = w + (size_t)(o + 3) * (size_t)in_dim;
        float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f), a02 = vdupq_n_f32(0.0f), a03 = vdupq_n_f32(0.0f);
        float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f), a12 = vdupq_n_f32(0.0f), a13 = vdupq_n_f32(0.0f);
        float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f), a22 = vdupq_n_f32(0.0f), a23 = vdupq_n_f32(0.0f);
        float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f), a32 = vdupq_n_f32(0.0f), a33 = vdupq_n_f32(0.0f);
        int i = 0;
        for (; i + 4 <= in_dim; i += 4) {
            float32x4_t vx0 = vld1q_f32(x0 + i);
            float32x4_t vx1 = vld1q_f32(x1 + i);
            float32x4_t vx2 = vld1q_f32(x2 + i);
            float32x4_t vx3 = vld1q_f32(x3 + i);
            float32x4_t vw = vld1q_f32(w0 + i);
            a00 = vfmaq_f32(a00, vx0, vw); a10 = vfmaq_f32(a10, vx1, vw);
            a20 = vfmaq_f32(a20, vx2, vw); a30 = vfmaq_f32(a30, vx3, vw);
            vw = vld1q_f32(w1 + i);
            a01 = vfmaq_f32(a01, vx0, vw); a11 = vfmaq_f32(a11, vx1, vw);
            a21 = vfmaq_f32(a21, vx2, vw); a31 = vfmaq_f32(a31, vx3, vw);
            vw = vld1q_f32(w2 + i);
            a02 = vfmaq_f32(a02, vx0, vw); a12 = vfmaq_f32(a12, vx1, vw);
            a22 = vfmaq_f32(a22, vx2, vw); a32 = vfmaq_f32(a32, vx3, vw);
            vw = vld1q_f32(w3 + i);
            a03 = vfmaq_f32(a03, vx0, vw); a13 = vfmaq_f32(a13, vx1, vw);
            a23 = vfmaq_f32(a23, vx2, vw); a33 = vfmaq_f32(a33, vx3, vw);
        }
        float32x4_t r0 = vpaddq_f32(vpaddq_f32(a00, a01), vpaddq_f32(a02, a03));
        float32x4_t r1 = vpaddq_f32(vpaddq_f32(a10, a11), vpaddq_f32(a12, a13));
        float32x4_t r2 = vpaddq_f32(vpaddq_f32(a20, a21), vpaddq_f32(a22, a23));
        float32x4_t r3 = vpaddq_f32(vpaddq_f32(a30, a31), vpaddq_f32(a32, a33));
        if (b) {
            float32x4_t vb = vld1q_f32(b + o);
            r0 = vaddq_f32(r0, vb); r1 = vaddq_f32(r1, vb);
            r2 = vaddq_f32(r2, vb); r3 = vaddq_f32(r3, vb);
        }
        if (i < in_dim) {
            float s0[4], s1[4], s2[4], s3[4];
            vst1q_f32(s0, r0); vst1q_f32(s1, r1); vst1q_f32(s2, r2); vst1q_f32(s3, r3);
            for (; i < in_dim; i++) {
                float xv0 = x0[i], xv1 = x1[i], xv2 = x2[i], xv3 = x3[i];
                float wv0 = w0[i], wv1 = w1[i], wv2 = w2[i], wv3 = w3[i];
                s0[0] += xv0 * wv0; s0[1] += xv0 * wv1; s0[2] += xv0 * wv2; s0[3] += xv0 * wv3;
                s1[0] += xv1 * wv0; s1[1] += xv1 * wv1; s1[2] += xv1 * wv2; s1[3] += xv1 * wv3;
                s2[0] += xv2 * wv0; s2[1] += xv2 * wv1; s2[2] += xv2 * wv2; s2[3] += xv2 * wv3;
                s3[0] += xv3 * wv0; s3[1] += xv3 * wv1; s3[2] += xv3 * wv2; s3[3] += xv3 * wv3;
            }
            r0 = vld1q_f32(s0); r1 = vld1q_f32(s1); r2 = vld1q_f32(s2); r3 = vld1q_f32(s3);
        }
        vst1q_f32(y0 + o, r0); vst1q_f32(y1 + o, r1); vst1q_f32(y2 + o, r2); vst1q_f32(y3 + o, r3);
    }
    for (; o < o1; o++) {
        const float *wr = w + (size_t)o * (size_t)in_dim;
        float bo = b ? b[o] : 0.0f;
        y0[o] = bo + neon_dot_fp32(x0, wr, in_dim);
        y1[o] = bo + neon_dot_fp32(x1, wr, in_dim);
        y2[o] = bo + neon_dot_fp32(x2, wr, in_dim);
        y3[o] = bo + neon_dot_fp32(x3, wr, in_dim);
    }
}

static void linear_fp32_range(const float *x, const float *w, const float *b, float *out,
                              int t0, int t1, int o0, int o1, int in_dim, int out_dim) {
    int t = t0;
    if (in_dim >= 32) {
        for (; t + 4 <= t1; t += 4) {
            linear_fp32_4rows(x + (size_t)(t + 0) * (size_t)in_dim,
                              x + (size_t)(t + 1) * (size_t)in_dim,
                              x + (size_t)(t + 2) * (size_t)in_dim,
                              x + (size_t)(t + 3) * (size_t)in_dim,
                              w, b,
                              out + (size_t)(t + 0) * (size_t)out_dim,
                              out + (size_t)(t + 1) * (size_t)out_dim,
                              out + (size_t)(t + 2) * (size_t)out_dim,
                              out + (size_t)(t + 3) * (size_t)out_dim,
                              o0, o1, in_dim);
        }
    }
    for (; t < t1; t++) {
        const float *xr = x + (size_t)t * (size_t)in_dim;
        float *yr = out + (size_t)t * (size_t)out_dim;
        for (int o = o0; o < o1; o++) {
            const float *wr = w + (size_t)o * (size_t)in_dim;
            yr[o] = (b ? b[o] : 0.0f) + neon_dot_fp32(xr, wr, in_dim);
        }
    }
}

/* 4-row x 4-col INT8xINT8 NEON microkernel (zero int16 overflow since |x|<=127) */
static void q8_gemm_4rows(const int8_t *xq0, const int8_t *xq1, const int8_t *xq2, const int8_t *xq3,
                          float xs0, float xs1, float xs2, float xs3,
                          const int8_t *w_q8, const float *scales, const float *b,
                          float *y0, float *y1, float *y2, float *y3,
                          int o0, int o1, int in_dim, int add_to_out) {
    int o = o0;
    for (; o + 4 <= o1; o += 4) {
        const int8_t *w0 = w_q8 + (size_t)(o + 0) * (size_t)in_dim;
        const int8_t *w1 = w_q8 + (size_t)(o + 1) * (size_t)in_dim;
        const int8_t *w2 = w_q8 + (size_t)(o + 2) * (size_t)in_dim;
        const int8_t *w3 = w_q8 + (size_t)(o + 3) * (size_t)in_dim;

        int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0), a02 = vdupq_n_s32(0), a03 = vdupq_n_s32(0);
        int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0), a12 = vdupq_n_s32(0), a13 = vdupq_n_s32(0);
        int32x4_t a20 = vdupq_n_s32(0), a21 = vdupq_n_s32(0), a22 = vdupq_n_s32(0), a23 = vdupq_n_s32(0);
        int32x4_t a30 = vdupq_n_s32(0), a31 = vdupq_n_s32(0), a32 = vdupq_n_s32(0), a33 = vdupq_n_s32(0);

        int i = 0;
        for (; i + 16 <= in_dim; i += 16) {
            int8x16_t vx0 = vld1q_s8(xq0 + i);
            int8x16_t vx1 = vld1q_s8(xq1 + i);
            int8x16_t vx2 = vld1q_s8(xq2 + i);
            int8x16_t vx3 = vld1q_s8(xq3 + i);

            int8x16_t vw = vld1q_s8(w0 + i);
            a00 = NEON_SDOT_S8(a00, vx0, vw);
            a10 = NEON_SDOT_S8(a10, vx1, vw);
            a20 = NEON_SDOT_S8(a20, vx2, vw);
            a30 = NEON_SDOT_S8(a30, vx3, vw);

            vw = vld1q_s8(w1 + i);
            a01 = NEON_SDOT_S8(a01, vx0, vw);
            a11 = NEON_SDOT_S8(a11, vx1, vw);
            a21 = NEON_SDOT_S8(a21, vx2, vw);
            a31 = NEON_SDOT_S8(a31, vx3, vw);

            vw = vld1q_s8(w2 + i);
            a02 = NEON_SDOT_S8(a02, vx0, vw);
            a12 = NEON_SDOT_S8(a12, vx1, vw);
            a22 = NEON_SDOT_S8(a22, vx2, vw);
            a32 = NEON_SDOT_S8(a32, vx3, vw);

            vw = vld1q_s8(w3 + i);
            a03 = NEON_SDOT_S8(a03, vx0, vw);
            a13 = NEON_SDOT_S8(a13, vx1, vw);
            a23 = NEON_SDOT_S8(a23, vx2, vw);
            a33 = NEON_SDOT_S8(a33, vx3, vw);
        }

        int32_t s[4][4] = {
            {vaddvq_s32(a00), vaddvq_s32(a01), vaddvq_s32(a02), vaddvq_s32(a03)},
            {vaddvq_s32(a10), vaddvq_s32(a11), vaddvq_s32(a12), vaddvq_s32(a13)},
            {vaddvq_s32(a20), vaddvq_s32(a21), vaddvq_s32(a22), vaddvq_s32(a23)},
            {vaddvq_s32(a30), vaddvq_s32(a31), vaddvq_s32(a32), vaddvq_s32(a33)},
        };
        for (; i < in_dim; i++) {
            int32_t xv0 = xq0[i], xv1 = xq1[i], xv2 = xq2[i], xv3 = xq3[i];
            int32_t wv0 = w0[i], wv1 = w1[i], wv2 = w2[i], wv3 = w3[i];
            s[0][0] += xv0 * wv0; s[0][1] += xv0 * wv1; s[0][2] += xv0 * wv2; s[0][3] += xv0 * wv3;
            s[1][0] += xv1 * wv0; s[1][1] += xv1 * wv1; s[1][2] += xv1 * wv2; s[1][3] += xv1 * wv3;
            s[2][0] += xv2 * wv0; s[2][1] += xv2 * wv1; s[2][2] += xv2 * wv2; s[2][3] += xv2 * wv3;
            s[3][0] += xv3 * wv0; s[3][1] += xv3 * wv1; s[3][2] += xv3 * wv2; s[3][3] += xv3 * wv3;
        }

        for (int c = 0; c < 4; c++) {
            float sc = scales[o + c];
            float bo = b ? b[o + c] : 0.0f;
            float v0 = bo + (float)s[0][c] * (xs0 * sc);
            float v1 = bo + (float)s[1][c] * (xs1 * sc);
            float v2 = bo + (float)s[2][c] * (xs2 * sc);
            float v3 = bo + (float)s[3][c] * (xs3 * sc);
            if (add_to_out) {
                y0[o + c] += v0; y1[o + c] += v1; y2[o + c] += v2; y3[o + c] += v3;
            } else {
                y0[o + c] = v0;  y1[o + c] = v1;  y2[o + c] = v2;  y3[o + c] = v3;
            }
        }
    }
    for (; o < o1; o++) {
        const int8_t *wr = w_q8 + (size_t)o * (size_t)in_dim;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        int i = 0;
        for (; i + 16 <= in_dim; i += 16) {
            int8x16_t vw = vld1q_s8(wr + i);
            int8x16_t vx0 = vld1q_s8(xq0 + i);
            int8x16_t vx1 = vld1q_s8(xq1 + i);
            int8x16_t vx2 = vld1q_s8(xq2 + i);
            int8x16_t vx3 = vld1q_s8(xq3 + i);
            a0 = NEON_SDOT_S8(a0, vx0, vw);
            a1 = NEON_SDOT_S8(a1, vx1, vw);
            a2 = NEON_SDOT_S8(a2, vx2, vw);
            a3 = NEON_SDOT_S8(a3, vx3, vw);
        }
        int32_t s0 = vaddvq_s32(a0), s1 = vaddvq_s32(a1), s2 = vaddvq_s32(a2), s3 = vaddvq_s32(a3);
        for (; i < in_dim; i++) {
            int32_t wv = wr[i];
            s0 += xq0[i] * wv; s1 += xq1[i] * wv; s2 += xq2[i] * wv; s3 += xq3[i] * wv;
        }
        float sc = scales[o];
        float bo = b ? b[o] : 0.0f;
        if (add_to_out) {
            y0[o] += bo + (float)s0 * (xs0 * sc);
            y1[o] += bo + (float)s1 * (xs1 * sc);
            y2[o] += bo + (float)s2 * (xs2 * sc);
            y3[o] += bo + (float)s3 * (xs3 * sc);
        } else {
            y0[o] = bo + (float)s0 * (xs0 * sc);
            y1[o] = bo + (float)s1 * (xs1 * sc);
            y2[o] = bo + (float)s2 * (xs2 * sc);
            y3[o] = bo + (float)s3 * (xs3 * sc);
        }
    }
}

static void q8_gemm_1row(const int8_t *xq, float xs,
                         const int8_t *w_q8, const float *scales, const float *b,
                         float *yr, int o0, int o1, int in_dim, int add_to_out) {
    for (int o = o0; o < o1; o++) {
        const int8_t *wr = w_q8 + (size_t)o * (size_t)in_dim;
        int32x4_t acc = vdupq_n_s32(0);
        int i = 0;
        for (; i + 16 <= in_dim; i += 16) {
            int8x16_t vx = vld1q_s8(xq + i);
            int8x16_t vw = vld1q_s8(wr + i);
            acc = NEON_SDOT_S8(acc, vx, vw);
        }
        int32_t s = vaddvq_s32(acc);
        for (; i < in_dim; i++) s += (int32_t)xq[i] * (int32_t)wr[i];
        float v = (b ? b[o] : 0.0f) + (float)s * (xs * scales[o]);
        if (add_to_out) yr[o] += v; else yr[o] = v;
    }
}

/* 4-row x 2-col Q4_G32 (W4A8) NEON microkernel */
static void q4_gemm_4rows(const int8_t *xq0, const int8_t *xq1, const int8_t *xq2, const int8_t *xq3,
                          float xs0, float xs1, float xs2, float xs3,
                          const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                          float *y0, float *y1, float *y2, float *y3,
                          int o0, int o1, int in_dim, int add_to_out) {
    const int n_groups = in_dim / 32;
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const int8x16_t v8 = vdupq_n_s8(8);

    int o = o0;
    for (; o + 2 <= o1; o += 2) {
        const uint8_t *w0 = w_q4 + (size_t)(o + 0) * (size_t)(in_dim / 2);
        const uint8_t *w1 = w_q4 + (size_t)(o + 1) * (size_t)(in_dim / 2);
        const uint16_t *s0p = scales_f16 + (size_t)(o + 0) * (size_t)n_groups;
        const uint16_t *s1p = scales_f16 + (size_t)(o + 1) * (size_t)n_groups;
        float f00 = 0.0f, f10 = 0.0f, f20 = 0.0f, f30 = 0.0f;
        float f01 = 0.0f, f11 = 0.0f, f21 = 0.0f, f31 = 0.0f;

        for (int g = 0; g < n_groups; g++) {
            int off = g * 32;
            int8x16_t x0a = vld1q_s8(xq0 + off), x0b = vld1q_s8(xq0 + off + 16);
            int8x16_t x1a = vld1q_s8(xq1 + off), x1b = vld1q_s8(xq1 + off + 16);
            int8x16_t x2a = vld1q_s8(xq2 + off), x2b = vld1q_s8(xq2 + off + 16);
            int8x16_t x3a = vld1q_s8(xq3 + off), x3b = vld1q_s8(xq3 + off + 16);

            /* Output o+0 */
            uint8x16_t raw = vld1q_u8(w0 + (size_t)g * 16u);
            int8x16_t wa = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), v8);
            int8x16_t wb = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
            float sc0 = f16_to_f32(s0p[g]);

            int32x4_t z0 = vdupq_n_s32(0);
            int32x4_t a0 = NEON_SDOT_S8(NEON_SDOT_S8(z0, x0a, wa), x0b, wb);
            int32x4_t a1 = NEON_SDOT_S8(NEON_SDOT_S8(z0, x1a, wa), x1b, wb);
            int32x4_t a2 = NEON_SDOT_S8(NEON_SDOT_S8(z0, x2a, wa), x2b, wb);
            int32x4_t a3 = NEON_SDOT_S8(NEON_SDOT_S8(z0, x3a, wa), x3b, wb);
            f00 += (float)vaddvq_s32(a0) * sc0;
            f10 += (float)vaddvq_s32(a1) * sc0;
            f20 += (float)vaddvq_s32(a2) * sc0;
            f30 += (float)vaddvq_s32(a3) * sc0;

            /* Output o+1 */
            raw = vld1q_u8(w1 + (size_t)g * 16u);
            wa = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), v8);
            wb = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
            float sc1 = f16_to_f32(s1p[g]);

            a0 = NEON_SDOT_S8(NEON_SDOT_S8(z0, x0a, wa), x0b, wb);
            a1 = NEON_SDOT_S8(NEON_SDOT_S8(z0, x1a, wa), x1b, wb);
            a2 = NEON_SDOT_S8(NEON_SDOT_S8(z0, x2a, wa), x2b, wb);
            a3 = NEON_SDOT_S8(NEON_SDOT_S8(z0, x3a, wa), x3b, wb);
            f01 += (float)vaddvq_s32(a0) * sc1;
            f11 += (float)vaddvq_s32(a1) * sc1;
            f21 += (float)vaddvq_s32(a2) * sc1;
            f31 += (float)vaddvq_s32(a3) * sc1;
        }
        float b0 = b ? b[o + 0] : 0.0f;
        float b1 = b ? b[o + 1] : 0.0f;
        if (add_to_out) {
            y0[o+0] += b0 + f00 * xs0; y1[o+0] += b0 + f10 * xs1; y2[o+0] += b0 + f20 * xs2; y3[o+0] += b0 + f30 * xs3;
            y0[o+1] += b1 + f01 * xs0; y1[o+1] += b1 + f11 * xs1; y2[o+1] += b1 + f21 * xs2; y3[o+1] += b1 + f31 * xs3;
        } else {
            y0[o+0] = b0 + f00 * xs0; y1[o+0] = b0 + f10 * xs1; y2[o+0] = b0 + f20 * xs2; y3[o+0] = b0 + f30 * xs3;
            y0[o+1] = b1 + f01 * xs0; y1[o+1] = b1 + f11 * xs1; y2[o+1] = b1 + f21 * xs2; y3[o+1] = b1 + f31 * xs3;
        }
    }
    for (; o < o1; o++) {
        const uint8_t *wr = w_q4 + (size_t)o * (size_t)(in_dim / 2);
        const uint16_t *sp = scales_f16 + (size_t)o * (size_t)n_groups;
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        for (int g = 0; g < n_groups; g++) {
            int off = g * 32;
            uint8x16_t raw = vld1q_u8(wr + (size_t)g * 16u);
            int8x16_t wa = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), v8);
            int8x16_t wb = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
            float sc = f16_to_f32(sp[g]);

            int8x16_t x0a = vld1q_s8(xq0 + off), x0b = vld1q_s8(xq0 + off + 16);
            int8x16_t x1a = vld1q_s8(xq1 + off), x1b = vld1q_s8(xq1 + off + 16);
            int8x16_t x2a = vld1q_s8(xq2 + off), x2b = vld1q_s8(xq2 + off + 16);
            int8x16_t x3a = vld1q_s8(xq3 + off), x3b = vld1q_s8(xq3 + off + 16);

            int32x4_t z0 = vdupq_n_s32(0);
            f0 += (float)vaddvq_s32(NEON_SDOT_S8(NEON_SDOT_S8(z0, x0a, wa), x0b, wb)) * sc;
            f1 += (float)vaddvq_s32(NEON_SDOT_S8(NEON_SDOT_S8(z0, x1a, wa), x1b, wb)) * sc;
            f2 += (float)vaddvq_s32(NEON_SDOT_S8(NEON_SDOT_S8(z0, x2a, wa), x2b, wb)) * sc;
            f3 += (float)vaddvq_s32(NEON_SDOT_S8(NEON_SDOT_S8(z0, x3a, wa), x3b, wb)) * sc;
        }
        float bo = b ? b[o] : 0.0f;
        if (add_to_out) {
            y0[o] += bo + f0 * xs0; y1[o] += bo + f1 * xs1; y2[o] += bo + f2 * xs2; y3[o] += bo + f3 * xs3;
        } else {
            y0[o] = bo + f0 * xs0; y1[o] = bo + f1 * xs1; y2[o] = bo + f2 * xs2; y3[o] = bo + f3 * xs3;
        }
    }
}

static void q4_gemm_1row(const int8_t *xq, float xs,
                         const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                         float *yr, int o0, int o1, int in_dim, int add_to_out) {
    const int n_groups = in_dim / 32;
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const int8x16_t v8 = vdupq_n_s8(8);
    for (int o = o0; o < o1; o++) {
        const uint8_t *wr = w_q4 + (size_t)o * (size_t)(in_dim / 2);
        const uint16_t *sp = scales_f16 + (size_t)o * (size_t)n_groups;
        float sum = 0.0f;
        for (int g = 0; g < n_groups; g++) {
            int off = g * 32;
            uint8x16_t raw = vld1q_u8(wr + (size_t)g * 16u);
            int8x16_t wa = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), v8);
            int8x16_t wb = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
            int8x16_t xa = vld1q_s8(xq + off), xb = vld1q_s8(xq + off + 16);
            int32x4_t a = NEON_SDOT_S8(NEON_SDOT_S8(vdupq_n_s32(0), xa, wa), xb, wb);
            sum += (float)vaddvq_s32(a) * f16_to_f32(sp[g]);
        }
        float v = (b ? b[o] : 0.0f) + sum * xs;
        if (add_to_out) yr[o] += v; else yr[o] = v;
    }
}

#elif defined(VTTS_USE_AVX2)

/* x86_64 AVX2 32-lane INT8/INT4 microkernels (zero overflow: abs(w) in [0..128], sign(x,w) in [-127..127]) */
static inline int32_t avx2_hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline __m256i avx2_dot32_i8(__m256i acc, __m256i vx, __m256i vw, __m256i ones16) {
    __m256i aw = _mm256_abs_epi8(vw);
    __m256i sx = _mm256_sign_epi8(vx, vw);
    __m256i p16 = _mm256_maddubs_epi16(aw, sx);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
}

static inline float avx2_dot_fp32(const float *a, const float *b, int n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i)));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float sum = _mm_cvtss_f32(s);
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

static void linear_fp32_4rows(const float *x0, const float *x1, const float *x2, const float *x3,
                              const float *w, const float *b,
                              float *y0, float *y1, float *y2, float *y3,
                              int o0, int o1, int in_dim) {
    int o = o0;
    for (; o + 4 <= o1; o += 4) {
        const float *w0 = w + (size_t)(o + 0) * (size_t)in_dim;
        const float *w1 = w + (size_t)(o + 1) * (size_t)in_dim;
        const float *w2 = w + (size_t)(o + 2) * (size_t)in_dim;
        const float *w3 = w + (size_t)(o + 3) * (size_t)in_dim;
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
        __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps(), a22 = _mm256_setzero_ps(), a23 = _mm256_setzero_ps();
        __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps(), a32 = _mm256_setzero_ps(), a33 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= in_dim; i += 8) {
            __m256 vx0 = _mm256_loadu_ps(x0 + i);
            __m256 vx1 = _mm256_loadu_ps(x1 + i);
            __m256 vx2 = _mm256_loadu_ps(x2 + i);
            __m256 vx3 = _mm256_loadu_ps(x3 + i);
            __m256 vw = _mm256_loadu_ps(w0 + i);
            a00 = _mm256_add_ps(a00, _mm256_mul_ps(vx0, vw)); a10 = _mm256_add_ps(a10, _mm256_mul_ps(vx1, vw));
            a20 = _mm256_add_ps(a20, _mm256_mul_ps(vx2, vw)); a30 = _mm256_add_ps(a30, _mm256_mul_ps(vx3, vw));
            vw = _mm256_loadu_ps(w1 + i);
            a01 = _mm256_add_ps(a01, _mm256_mul_ps(vx0, vw)); a11 = _mm256_add_ps(a11, _mm256_mul_ps(vx1, vw));
            a21 = _mm256_add_ps(a21, _mm256_mul_ps(vx2, vw)); a31 = _mm256_add_ps(a31, _mm256_mul_ps(vx3, vw));
            vw = _mm256_loadu_ps(w2 + i);
            a02 = _mm256_add_ps(a02, _mm256_mul_ps(vx0, vw)); a12 = _mm256_add_ps(a12, _mm256_mul_ps(vx1, vw));
            a22 = _mm256_add_ps(a22, _mm256_mul_ps(vx2, vw)); a32 = _mm256_add_ps(a32, _mm256_mul_ps(vx3, vw));
            vw = _mm256_loadu_ps(w3 + i);
            a03 = _mm256_add_ps(a03, _mm256_mul_ps(vx0, vw)); a13 = _mm256_add_ps(a13, _mm256_mul_ps(vx1, vw));
            a23 = _mm256_add_ps(a23, _mm256_mul_ps(vx2, vw)); a33 = _mm256_add_ps(a33, _mm256_mul_ps(vx3, vw));
        }
        float s[4][4];
        __m256 t01 = _mm256_hadd_ps(a00, a01), t23 = _mm256_hadd_ps(a02, a03);
        __m256 sum0 = _mm256_hadd_ps(t01, t23);
        __m128 r0 = _mm_add_ps(_mm256_castps256_ps128(sum0), _mm256_extractf128_ps(sum0, 1));
        t01 = _mm256_hadd_ps(a10, a11); t23 = _mm256_hadd_ps(a12, a13);
        sum0 = _mm256_hadd_ps(t01, t23);
        __m128 r1 = _mm_add_ps(_mm256_castps256_ps128(sum0), _mm256_extractf128_ps(sum0, 1));
        t01 = _mm256_hadd_ps(a20, a21); t23 = _mm256_hadd_ps(a22, a23);
        sum0 = _mm256_hadd_ps(t01, t23);
        __m128 r2 = _mm_add_ps(_mm256_castps256_ps128(sum0), _mm256_extractf128_ps(sum0, 1));
        t01 = _mm256_hadd_ps(a30, a31); t23 = _mm256_hadd_ps(a32, a33);
        sum0 = _mm256_hadd_ps(t01, t23);
        __m128 r3 = _mm_add_ps(_mm256_castps256_ps128(sum0), _mm256_extractf128_ps(sum0, 1));
        _mm_storeu_ps(s[0], r0); _mm_storeu_ps(s[1], r1); _mm_storeu_ps(s[2], r2); _mm_storeu_ps(s[3], r3);
        for (; i < in_dim; i++) {
            float xv0 = x0[i], xv1 = x1[i], xv2 = x2[i], xv3 = x3[i];
            float wv0 = w0[i], wv1 = w1[i], wv2 = w2[i], wv3 = w3[i];
            s[0][0] += xv0 * wv0; s[0][1] += xv0 * wv1; s[0][2] += xv0 * wv2; s[0][3] += xv0 * wv3;
            s[1][0] += xv1 * wv0; s[1][1] += xv1 * wv1; s[1][2] += xv1 * wv2; s[1][3] += xv1 * wv3;
            s[2][0] += xv2 * wv0; s[2][1] += xv2 * wv1; s[2][2] += xv2 * wv2; s[2][3] += xv2 * wv3;
            s[3][0] += xv3 * wv0; s[3][1] += xv3 * wv1; s[3][2] += xv3 * wv2; s[3][3] += xv3 * wv3;
        }
        for (int c = 0; c < 4; c++) {
            float bo = b ? b[o + c] : 0.0f;
            y0[o + c] = bo + s[0][c]; y1[o + c] = bo + s[1][c];
            y2[o + c] = bo + s[2][c]; y3[o + c] = bo + s[3][c];
        }
    }
    for (; o < o1; o++) {
        const float *wr = w + (size_t)o * (size_t)in_dim;
        float bo = b ? b[o] : 0.0f;
        y0[o] = bo + avx2_dot_fp32(x0, wr, in_dim);
        y1[o] = bo + avx2_dot_fp32(x1, wr, in_dim);
        y2[o] = bo + avx2_dot_fp32(x2, wr, in_dim);
        y3[o] = bo + avx2_dot_fp32(x3, wr, in_dim);
    }
}

static void linear_fp32_range(const float *x, const float *w, const float *b, float *out,
                              int t0, int t1, int o0, int o1, int in_dim, int out_dim) {
    int t = t0;
    if (in_dim >= 32) {
        for (; t + 4 <= t1; t += 4) {
            linear_fp32_4rows(x + (size_t)(t + 0) * (size_t)in_dim,
                              x + (size_t)(t + 1) * (size_t)in_dim,
                              x + (size_t)(t + 2) * (size_t)in_dim,
                              x + (size_t)(t + 3) * (size_t)in_dim,
                              w, b,
                              out + (size_t)(t + 0) * (size_t)out_dim,
                              out + (size_t)(t + 1) * (size_t)out_dim,
                              out + (size_t)(t + 2) * (size_t)out_dim,
                              out + (size_t)(t + 3) * (size_t)out_dim,
                              o0, o1, in_dim);
        }
    }
    for (; t < t1; t++) {
        const float *xr = x + (size_t)t * (size_t)in_dim;
        float *yr = out + (size_t)t * (size_t)out_dim;
        for (int o = o0; o < o1; o++) {
            yr[o] = (b ? b[o] : 0.0f) + avx2_dot_fp32(xr, w + (size_t)o * (size_t)in_dim, in_dim);
        }
    }
}

static void q8_gemm_4rows(const int8_t *xq0, const int8_t *xq1, const int8_t *xq2, const int8_t *xq3,
                          float xs0, float xs1, float xs2, float xs3,
                          const int8_t *w_q8, const float *scales, const float *b,
                          float *y0, float *y1, float *y2, float *y3,
                          int o0, int o1, int in_dim, int add_to_out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    int o = o0;
    for (; o + 4 <= o1; o += 4) {
        const int8_t *w0 = w_q8 + (size_t)(o + 0) * (size_t)in_dim;
        const int8_t *w1 = w_q8 + (size_t)(o + 1) * (size_t)in_dim;
        const int8_t *w2 = w_q8 + (size_t)(o + 2) * (size_t)in_dim;
        const int8_t *w3 = w_q8 + (size_t)(o + 3) * (size_t)in_dim;
        __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256(), a02 = _mm256_setzero_si256(), a03 = _mm256_setzero_si256();
        __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256(), a12 = _mm256_setzero_si256(), a13 = _mm256_setzero_si256();
        __m256i a20 = _mm256_setzero_si256(), a21 = _mm256_setzero_si256(), a22 = _mm256_setzero_si256(), a23 = _mm256_setzero_si256();
        __m256i a30 = _mm256_setzero_si256(), a31 = _mm256_setzero_si256(), a32 = _mm256_setzero_si256(), a33 = _mm256_setzero_si256();
        int i = 0;
        for (; i + 32 <= in_dim; i += 32) {
            __m256i vx0 = _mm256_loadu_si256((const __m256i *)(xq0 + i));
            __m256i vx1 = _mm256_loadu_si256((const __m256i *)(xq1 + i));
            __m256i vx2 = _mm256_loadu_si256((const __m256i *)(xq2 + i));
            __m256i vx3 = _mm256_loadu_si256((const __m256i *)(xq3 + i));
            __m256i vw = _mm256_loadu_si256((const __m256i *)(w0 + i));
            a00 = avx2_dot32_i8(a00, vx0, vw, ones16); a10 = avx2_dot32_i8(a10, vx1, vw, ones16);
            a20 = avx2_dot32_i8(a20, vx2, vw, ones16); a30 = avx2_dot32_i8(a30, vx3, vw, ones16);
            vw = _mm256_loadu_si256((const __m256i *)(w1 + i));
            a01 = avx2_dot32_i8(a01, vx0, vw, ones16); a11 = avx2_dot32_i8(a11, vx1, vw, ones16);
            a21 = avx2_dot32_i8(a21, vx2, vw, ones16); a31 = avx2_dot32_i8(a31, vx3, vw, ones16);
            vw = _mm256_loadu_si256((const __m256i *)(w2 + i));
            a02 = avx2_dot32_i8(a02, vx0, vw, ones16); a12 = avx2_dot32_i8(a12, vx1, vw, ones16);
            a22 = avx2_dot32_i8(a22, vx2, vw, ones16); a32 = avx2_dot32_i8(a32, vx3, vw, ones16);
            vw = _mm256_loadu_si256((const __m256i *)(w3 + i));
            a03 = avx2_dot32_i8(a03, vx0, vw, ones16); a13 = avx2_dot32_i8(a13, vx1, vw, ones16);
            a23 = avx2_dot32_i8(a23, vx2, vw, ones16); a33 = avx2_dot32_i8(a33, vx3, vw, ones16);
        }
        int32_t s[4][4] = {
            {avx2_hsum_epi32(a00), avx2_hsum_epi32(a01), avx2_hsum_epi32(a02), avx2_hsum_epi32(a03)},
            {avx2_hsum_epi32(a10), avx2_hsum_epi32(a11), avx2_hsum_epi32(a12), avx2_hsum_epi32(a13)},
            {avx2_hsum_epi32(a20), avx2_hsum_epi32(a21), avx2_hsum_epi32(a22), avx2_hsum_epi32(a23)},
            {avx2_hsum_epi32(a30), avx2_hsum_epi32(a31), avx2_hsum_epi32(a32), avx2_hsum_epi32(a33)},
        };
        for (; i < in_dim; i++) {
            int32_t xv0 = xq0[i], xv1 = xq1[i], xv2 = xq2[i], xv3 = xq3[i];
            int32_t wv0 = w0[i], wv1 = w1[i], wv2 = w2[i], wv3 = w3[i];
            s[0][0] += xv0 * wv0; s[0][1] += xv0 * wv1; s[0][2] += xv0 * wv2; s[0][3] += xv0 * wv3;
            s[1][0] += xv1 * wv0; s[1][1] += xv1 * wv1; s[1][2] += xv1 * wv2; s[1][3] += xv1 * wv3;
            s[2][0] += xv2 * wv0; s[2][1] += xv2 * wv1; s[2][2] += xv2 * wv2; s[2][3] += xv2 * wv3;
            s[3][0] += xv3 * wv0; s[3][1] += xv3 * wv1; s[3][2] += xv3 * wv2; s[3][3] += xv3 * wv3;
        }
        for (int c = 0; c < 4; c++) {
            float sc = scales[o + c], bo = b ? b[o + c] : 0.0f;
            float v0 = bo + (float)s[0][c] * (xs0 * sc), v1 = bo + (float)s[1][c] * (xs1 * sc);
            float v2 = bo + (float)s[2][c] * (xs2 * sc), v3 = bo + (float)s[3][c] * (xs3 * sc);
            if (add_to_out) { y0[o+c] += v0; y1[o+c] += v1; y2[o+c] += v2; y3[o+c] += v3; }
            else            { y0[o+c]  = v0; y1[o+c]  = v1; y2[o+c]  = v2; y3[o+c]  = v3; }
        }
    }
    for (; o < o1; o++) {
        const int8_t *wr = w_q8 + (size_t)o * (size_t)in_dim;
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        int i = 0;
        for (; i + 32 <= in_dim; i += 32) {
            __m256i vw = _mm256_loadu_si256((const __m256i *)(wr + i));
            a0 = avx2_dot32_i8(a0, _mm256_loadu_si256((const __m256i *)(xq0 + i)), vw, ones16);
            a1 = avx2_dot32_i8(a1, _mm256_loadu_si256((const __m256i *)(xq1 + i)), vw, ones16);
            a2 = avx2_dot32_i8(a2, _mm256_loadu_si256((const __m256i *)(xq2 + i)), vw, ones16);
            a3 = avx2_dot32_i8(a3, _mm256_loadu_si256((const __m256i *)(xq3 + i)), vw, ones16);
        }
        int32_t s0 = avx2_hsum_epi32(a0), s1 = avx2_hsum_epi32(a1), s2 = avx2_hsum_epi32(a2), s3 = avx2_hsum_epi32(a3);
        for (; i < in_dim; i++) {
            int32_t wv = wr[i];
            s0 += xq0[i] * wv; s1 += xq1[i] * wv; s2 += xq2[i] * wv; s3 += xq3[i] * wv;
        }
        float sc = scales[o], bo = b ? b[o] : 0.0f;
        if (add_to_out) {
            y0[o] += bo + (float)s0 * (xs0 * sc); y1[o] += bo + (float)s1 * (xs1 * sc);
            y2[o] += bo + (float)s2 * (xs2 * sc); y3[o] += bo + (float)s3 * (xs3 * sc);
        } else {
            y0[o] = bo + (float)s0 * (xs0 * sc); y1[o] = bo + (float)s1 * (xs1 * sc);
            y2[o] = bo + (float)s2 * (xs2 * sc); y3[o] = bo + (float)s3 * (xs3 * sc);
        }
    }
}

static void q8_gemm_1row(const int8_t *xq, float xs,
                         const int8_t *w_q8, const float *scales, const float *b,
                         float *yr, int o0, int o1, int in_dim, int add_to_out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int o = o0; o < o1; o++) {
        const int8_t *wr = w_q8 + (size_t)o * (size_t)in_dim;
        __m256i acc = _mm256_setzero_si256();
        int i = 0;
        for (; i + 32 <= in_dim; i += 32) {
            acc = avx2_dot32_i8(acc, _mm256_loadu_si256((const __m256i *)(xq + i)),
                                _mm256_loadu_si256((const __m256i *)(wr + i)), ones16);
        }
        int32_t s = avx2_hsum_epi32(acc);
        for (; i < in_dim; i++) s += (int32_t)xq[i] * (int32_t)wr[i];
        float v = (b ? b[o] : 0.0f) + (float)s * (xs * scales[o]);
        if (add_to_out) yr[o] += v; else yr[o] = v;
    }
}

static inline __m256i avx2_unpack_q4_32(const uint8_t *gp) {
    __m128i raw = _mm_loadu_si128((const __m128i *)gp);
    __m128i mask = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_and_si128(raw, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    return _mm256_sub_epi8(w32, _mm256_set1_epi8(8));
}

static void q4_gemm_4rows(const int8_t *xq0, const int8_t *xq1, const int8_t *xq2, const int8_t *xq3,
                          float xs0, float xs1, float xs2, float xs3,
                          const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                          float *y0, float *y1, float *y2, float *y3,
                          int o0, int o1, int in_dim, int add_to_out) {
    const int n_groups = in_dim / 32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int o = o0; o < o1; o++) {
        const uint8_t *wr = w_q4 + (size_t)o * (size_t)(in_dim / 2);
        const uint16_t *sp = scales_f16 + (size_t)o * (size_t)n_groups;
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        for (int g = 0; g < n_groups; g++) {
            int off = g * 32;
            __m256i vw = avx2_unpack_q4_32(wr + (size_t)g * 16u);
            float sc = f16_to_f32(sp[g]);
            __m256i z0 = _mm256_setzero_si256();
            f0 += (float)avx2_hsum_epi32(avx2_dot32_i8(z0, _mm256_loadu_si256((const __m256i *)(xq0 + off)), vw, ones16)) * sc;
            f1 += (float)avx2_hsum_epi32(avx2_dot32_i8(z0, _mm256_loadu_si256((const __m256i *)(xq1 + off)), vw, ones16)) * sc;
            f2 += (float)avx2_hsum_epi32(avx2_dot32_i8(z0, _mm256_loadu_si256((const __m256i *)(xq2 + off)), vw, ones16)) * sc;
            f3 += (float)avx2_hsum_epi32(avx2_dot32_i8(z0, _mm256_loadu_si256((const __m256i *)(xq3 + off)), vw, ones16)) * sc;
        }
        float bo = b ? b[o] : 0.0f;
        if (add_to_out) {
            y0[o] += bo + f0 * xs0; y1[o] += bo + f1 * xs1; y2[o] += bo + f2 * xs2; y3[o] += bo + f3 * xs3;
        } else {
            y0[o] = bo + f0 * xs0; y1[o] = bo + f1 * xs1; y2[o] = bo + f2 * xs2; y3[o] = bo + f3 * xs3;
        }
    }
}

static void q4_gemm_1row(const int8_t *xq, float xs,
                         const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                         float *yr, int o0, int o1, int in_dim, int add_to_out) {
    const int n_groups = in_dim / 32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int o = o0; o < o1; o++) {
        const uint8_t *wr = w_q4 + (size_t)o * (size_t)(in_dim / 2);
        const uint16_t *sp = scales_f16 + (size_t)o * (size_t)n_groups;
        float sum = 0.0f;
        for (int g = 0; g < n_groups; g++) {
            __m256i vw = avx2_unpack_q4_32(wr + (size_t)g * 16u);
            __m256i vx = _mm256_loadu_si256((const __m256i *)(xq + g * 32));
            sum += (float)avx2_hsum_epi32(avx2_dot32_i8(_mm256_setzero_si256(), vx, vw, ones16)) * f16_to_f32(sp[g]);
        }
        float v = (b ? b[o] : 0.0f) + sum * xs;
        if (add_to_out) yr[o] += v; else yr[o] = v;
    }
}

#elif defined(VTTS_USE_WASM_SIMD)

/* WebAssembly SIMD128 16-lane INT8/INT4 microkernels (browser-native speed!) */
static inline int32_t wasm_hsum_i32(v128_t v) {
    return wasm_i32x4_extract_lane(v, 0) + wasm_i32x4_extract_lane(v, 1) +
           wasm_i32x4_extract_lane(v, 2) + wasm_i32x4_extract_lane(v, 3);
}

static inline v128_t wasm_dot16_i8(v128_t acc, v128_t vx, v128_t vw) {
    v128_t d0 = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(vx),  wasm_i16x8_extend_low_i8x16(vw));
    v128_t d1 = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(vx), wasm_i16x8_extend_high_i8x16(vw));
    return wasm_i32x4_add(acc, wasm_i32x4_add(d0, d1));
}

static void linear_fp32_1row(const float *xr, const float *w, const float *b, float *yr,
                             int o0, int o1, int in_dim) {
    for (int o = o0; o < o1; o++) {
        const float *wr = w + (size_t)o * (size_t)in_dim;
        v128_t acc = wasm_f32x4_splat(0.0f);
        int i = 0;
        for (; i + 4 <= in_dim; i += 4) {
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(xr + i), wasm_v128_load(wr + i)));
        }
        float sum = wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1) +
                    wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
        for (; i < in_dim; i++) sum += xr[i] * wr[i];
        yr[o] = (b ? b[o] : 0.0f) + sum;
    }
}

static void linear_fp32_4rows(const float *x0, const float *x1, const float *x2, const float *x3,
                              const float *w, const float *b,
                              float *y0, float *y1, float *y2, float *y3,
                              int o0, int o1, int in_dim) {
    linear_fp32_1row(x0, w, b, y0, o0, o1, in_dim);
    linear_fp32_1row(x1, w, b, y1, o0, o1, in_dim);
    linear_fp32_1row(x2, w, b, y2, o0, o1, in_dim);
    linear_fp32_1row(x3, w, b, y3, o0, o1, in_dim);
}

static void linear_fp32_range(const float *x, const float *w, const float *b, float *out,
                              int t0, int t1, int o0, int o1, int in_dim, int out_dim) {
    for (int t = t0; t < t1; t++) {
        linear_fp32_1row(x + (size_t)t * (size_t)in_dim, w, b, out + (size_t)t * (size_t)out_dim, o0, o1, in_dim);
    }
}

static void q8_gemm_4rows(const int8_t *xq0, const int8_t *xq1, const int8_t *xq2, const int8_t *xq3,
                          float xs0, float xs1, float xs2, float xs3,
                          const int8_t *w_q8, const float *scales, const float *b,
                          float *y0, float *y1, float *y2, float *y3,
                          int o0, int o1, int in_dim, int add_to_out) {
    for (int o = o0; o < o1; o++) {
        const int8_t *wr = w_q8 + (size_t)o * (size_t)in_dim;
        v128_t a0 = wasm_i32x4_splat(0), a1 = wasm_i32x4_splat(0), a2 = wasm_i32x4_splat(0), a3 = wasm_i32x4_splat(0);
        int i = 0;
        for (; i + 16 <= in_dim; i += 16) {
            v128_t vw = wasm_v128_load(wr + i);
            a0 = wasm_dot16_i8(a0, wasm_v128_load(xq0 + i), vw);
            a1 = wasm_dot16_i8(a1, wasm_v128_load(xq1 + i), vw);
            a2 = wasm_dot16_i8(a2, wasm_v128_load(xq2 + i), vw);
            a3 = wasm_dot16_i8(a3, wasm_v128_load(xq3 + i), vw);
        }
        int32_t s0 = wasm_hsum_i32(a0), s1 = wasm_hsum_i32(a1), s2 = wasm_hsum_i32(a2), s3 = wasm_hsum_i32(a3);
        for (; i < in_dim; i++) {
            int32_t wv = wr[i];
            s0 += xq0[i] * wv; s1 += xq1[i] * wv; s2 += xq2[i] * wv; s3 += xq3[i] * wv;
        }
        float sc = scales[o], bo = b ? b[o] : 0.0f;
        if (add_to_out) {
            y0[o] += bo + (float)s0 * (xs0 * sc); y1[o] += bo + (float)s1 * (xs1 * sc);
            y2[o] += bo + (float)s2 * (xs2 * sc); y3[o] += bo + (float)s3 * (xs3 * sc);
        } else {
            y0[o] = bo + (float)s0 * (xs0 * sc); y1[o] = bo + (float)s1 * (xs1 * sc);
            y2[o] = bo + (float)s2 * (xs2 * sc); y3[o] = bo + (float)s3 * (xs3 * sc);
        }
    }
}

static void q8_gemm_1row(const int8_t *xq, float xs,
                         const int8_t *w_q8, const float *scales, const float *b,
                         float *yr, int o0, int o1, int in_dim, int add_to_out) {
    for (int o = o0; o < o1; o++) {
        const int8_t *wr = w_q8 + (size_t)o * (size_t)in_dim;
        v128_t acc = wasm_i32x4_splat(0);
        int i = 0;
        for (; i + 16 <= in_dim; i += 16) {
            acc = wasm_dot16_i8(acc, wasm_v128_load(xq + i), wasm_v128_load(wr + i));
        }
        int32_t s = wasm_hsum_i32(acc);
        for (; i < in_dim; i++) s += (int32_t)xq[i] * (int32_t)wr[i];
        float v = (b ? b[o] : 0.0f) + (float)s * (xs * scales[o]);
        if (add_to_out) yr[o] += v; else yr[o] = v;
    }
}

static void q4_gemm_4rows(const int8_t *xq0, const int8_t *xq1, const int8_t *xq2, const int8_t *xq3,
                          float xs0, float xs1, float xs2, float xs3,
                          const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                          float *y0, float *y1, float *y2, float *y3,
                          int o0, int o1, int in_dim, int add_to_out) {
    const int n_groups = in_dim / 32;
    const v128_t mask0f = wasm_i8x16_splat(0x0F);
    const v128_t v8 = wasm_i8x16_splat(8);
    for (int o = o0; o < o1; o++) {
        const uint8_t *wr = w_q4 + (size_t)o * (size_t)(in_dim / 2);
        const uint16_t *sp = scales_f16 + (size_t)o * (size_t)n_groups;
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        for (int g = 0; g < n_groups; g++) {
            int off = g * 32;
            v128_t raw = wasm_v128_load(wr + (size_t)g * 16u);
            v128_t wa = wasm_i8x16_sub(wasm_v128_and(raw, mask0f), v8);
            v128_t wb = wasm_i8x16_sub(wasm_u8x16_shr(raw, 4), v8);
            float sc = f16_to_f32(sp[g]);
            v128_t z0 = wasm_i32x4_splat(0);
            f0 += (float)wasm_hsum_i32(wasm_dot16_i8(wasm_dot16_i8(z0, wasm_v128_load(xq0 + off), wa), wasm_v128_load(xq0 + off + 16), wb)) * sc;
            f1 += (float)wasm_hsum_i32(wasm_dot16_i8(wasm_dot16_i8(z0, wasm_v128_load(xq1 + off), wa), wasm_v128_load(xq1 + off + 16), wb)) * sc;
            f2 += (float)wasm_hsum_i32(wasm_dot16_i8(wasm_dot16_i8(z0, wasm_v128_load(xq2 + off), wa), wasm_v128_load(xq2 + off + 16), wb)) * sc;
            f3 += (float)wasm_hsum_i32(wasm_dot16_i8(wasm_dot16_i8(z0, wasm_v128_load(xq3 + off), wa), wasm_v128_load(xq3 + off + 16), wb)) * sc;
        }
        float bo = b ? b[o] : 0.0f;
        if (add_to_out) {
            y0[o] += bo + f0 * xs0; y1[o] += bo + f1 * xs1; y2[o] += bo + f2 * xs2; y3[o] += bo + f3 * xs3;
        } else {
            y0[o] = bo + f0 * xs0; y1[o] = bo + f1 * xs1; y2[o] = bo + f2 * xs2; y3[o] = bo + f3 * xs3;
        }
    }
}

static void q4_gemm_1row(const int8_t *xq, float xs,
                         const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                         float *yr, int o0, int o1, int in_dim, int add_to_out) {
    const int n_groups = in_dim / 32;
    const v128_t mask0f = wasm_i8x16_splat(0x0F);
    const v128_t v8 = wasm_i8x16_splat(8);
    for (int o = o0; o < o1; o++) {
        const uint8_t *wr = w_q4 + (size_t)o * (size_t)(in_dim / 2);
        const uint16_t *sp = scales_f16 + (size_t)o * (size_t)n_groups;
        float sum = 0.0f;
        for (int g = 0; g < n_groups; g++) {
            int off = g * 32;
            v128_t raw = wasm_v128_load(wr + (size_t)g * 16u);
            v128_t wa = wasm_i8x16_sub(wasm_v128_and(raw, mask0f), v8);
            v128_t wb = wasm_i8x16_sub(wasm_u8x16_shr(raw, 4), v8);
            v128_t a = wasm_dot16_i8(wasm_dot16_i8(wasm_i32x4_splat(0), wasm_v128_load(xq + off), wa),
                                     wasm_v128_load(xq + off + 16), wb);
            sum += (float)wasm_hsum_i32(a) * f16_to_f32(sp[g]);
        }
        float v = (b ? b[o] : 0.0f) + sum * xs;
        if (add_to_out) yr[o] += v; else yr[o] = v;
    }
}

#else

/* Portable / AVX2 / WASM-SIMD fallbacks sharing the exact same W8A8/W4A8 math */
static void linear_fp32_1row(const float *xr, const float *w, const float *b, float *yr,
                             int o0, int o1, int in_dim) {
    for (int o = o0; o < o1; o++) {
        const float *wr = w + (size_t)o * (size_t)in_dim;
        float acc = b ? b[o] : 0.0f;
        for (int i = 0; i < in_dim; i++) acc += xr[i] * wr[i];
        yr[o] = acc;
    }
}

static void linear_fp32_4rows(const float *x0, const float *x1, const float *x2, const float *x3,
                              const float *w, const float *b,
                              float *y0, float *y1, float *y2, float *y3,
                              int o0, int o1, int in_dim) {
    linear_fp32_1row(x0, w, b, y0, o0, o1, in_dim);
    linear_fp32_1row(x1, w, b, y1, o0, o1, in_dim);
    linear_fp32_1row(x2, w, b, y2, o0, o1, in_dim);
    linear_fp32_1row(x3, w, b, y3, o0, o1, in_dim);
}

static void linear_fp32_range(const float *x, const float *w, const float *b, float *out,
                              int t0, int t1, int o0, int o1, int in_dim, int out_dim) {
    for (int t = t0; t < t1; t++) {
        linear_fp32_1row(x + (size_t)t * (size_t)in_dim, w, b, out + (size_t)t * (size_t)out_dim, o0, o1, in_dim);
    }
}

static void q8_gemm_1row(const int8_t *xq, float xs,
                         const int8_t *w_q8, const float *scales, const float *b,
                         float *yr, int o0, int o1, int in_dim, int add_to_out) {
    for (int o = o0; o < o1; o++) {
        const int8_t *wr = w_q8 + (size_t)o * (size_t)in_dim;
        int32_t acc = 0;
        for (int i = 0; i < in_dim; i++) acc += (int32_t)xq[i] * (int32_t)wr[i];
        float v = (b ? b[o] : 0.0f) + (float)acc * (xs * scales[o]);
        if (add_to_out) yr[o] += v; else yr[o] = v;
    }
}

static void q8_gemm_4rows(const int8_t *xq0, const int8_t *xq1, const int8_t *xq2, const int8_t *xq3,
                          float xs0, float xs1, float xs2, float xs3,
                          const int8_t *w_q8, const float *scales, const float *b,
                          float *y0, float *y1, float *y2, float *y3,
                          int o0, int o1, int in_dim, int add_to_out) {
    q8_gemm_1row(xq0, xs0, w_q8, scales, b, y0, o0, o1, in_dim, add_to_out);
    q8_gemm_1row(xq1, xs1, w_q8, scales, b, y1, o0, o1, in_dim, add_to_out);
    q8_gemm_1row(xq2, xs2, w_q8, scales, b, y2, o0, o1, in_dim, add_to_out);
    q8_gemm_1row(xq3, xs3, w_q8, scales, b, y3, o0, o1, in_dim, add_to_out);
}

static void q4_gemm_1row(const int8_t *xq, float xs,
                         const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                         float *yr, int o0, int o1, int in_dim, int add_to_out) {
    int n_groups = in_dim / 32;
    for (int o = o0; o < o1; o++) {
        const uint8_t *wr = w_q4 + (size_t)o * (size_t)(in_dim / 2);
        const uint16_t *sp = scales_f16 + (size_t)o * (size_t)n_groups;
        float sum = 0.0f;
        for (int g = 0; g < n_groups; g++) {
            const uint8_t *gp = wr + (size_t)g * 16u;
            const int8_t *xp = xq + (size_t)g * 32u;
            int32_t acc = 0;
            for (int j = 0; j < 16; j++) {
                int32_t w_lo = (int32_t)(gp[j] & 0x0Fu) - 8;
                int32_t w_hi = (int32_t)(gp[j] >> 4) - 8;
                acc += (int32_t)xp[j] * w_lo + (int32_t)xp[j + 16] * w_hi;
            }
            sum += (float)acc * f16_to_f32(sp[g]);
        }
        float v = (b ? b[o] : 0.0f) + sum * xs;
        if (add_to_out) yr[o] += v; else yr[o] = v;
    }
}

static void q4_gemm_4rows(const int8_t *xq0, const int8_t *xq1, const int8_t *xq2, const int8_t *xq3,
                          float xs0, float xs1, float xs2, float xs3,
                          const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                          float *y0, float *y1, float *y2, float *y3,
                          int o0, int o1, int in_dim, int add_to_out) {
    q4_gemm_1row(xq0, xs0, w_q4, scales_f16, b, y0, o0, o1, in_dim, add_to_out);
    q4_gemm_1row(xq1, xs1, w_q4, scales_f16, b, y1, o0, o1, in_dim, add_to_out);
    q4_gemm_1row(xq2, xs2, w_q4, scales_f16, b, y2, o0, o1, in_dim, add_to_out);
    q4_gemm_1row(xq3, xs3, w_q4, scales_f16, b, y3, o0, o1, in_dim, add_to_out);
}

#endif

/* ---- Unified Range Runners (Linear + L1-Fused Conv1D) ---- */

static void linear_q8_range(const float *x, const int8_t *w_q8, const float *scales, const float *b,
                            float *out, int t0, int t1, int o0, int o1, int in_dim, int out_dim) {
    int8_t stack_buf[4 * 2048];
    int8_t *xq = (in_dim <= 2048) ? stack_buf : (int8_t *)malloc(4u * (size_t)in_dim);
    if (!xq) return;
    int t = t0;
    for (; t + 4 <= t1; t += 4) {
        int8_t *q0 = xq + 0u * (size_t)in_dim;
        int8_t *q1 = xq + 1u * (size_t)in_dim;
        int8_t *q2 = xq + 2u * (size_t)in_dim;
        int8_t *q3 = xq + 3u * (size_t)in_dim;
        float s0 = quantize_row_i8(x + (size_t)(t + 0) * (size_t)in_dim, q0, in_dim);
        float s1 = quantize_row_i8(x + (size_t)(t + 1) * (size_t)in_dim, q1, in_dim);
        float s2 = quantize_row_i8(x + (size_t)(t + 2) * (size_t)in_dim, q2, in_dim);
        float s3 = quantize_row_i8(x + (size_t)(t + 3) * (size_t)in_dim, q3, in_dim);
        q8_gemm_4rows(q0, q1, q2, q3, s0, s1, s2, s3, w_q8, scales, b,
                      out + (size_t)(t + 0) * (size_t)out_dim,
                      out + (size_t)(t + 1) * (size_t)out_dim,
                      out + (size_t)(t + 2) * (size_t)out_dim,
                      out + (size_t)(t + 3) * (size_t)out_dim,
                      o0, o1, in_dim, 0);
    }
    for (; t < t1; t++) {
        float s = quantize_row_i8(x + (size_t)t * (size_t)in_dim, xq, in_dim);
        q8_gemm_1row(xq, s, w_q8, scales, b, out + (size_t)t * (size_t)out_dim, o0, o1, in_dim, 0);
    }
    if (xq != stack_buf) free(xq);
}

static void linear_q4_range(const float *x, const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                            float *out, int t0, int t1, int o0, int o1, int in_dim, int out_dim) {
    int8_t stack_buf[4 * 2048];
    int8_t *xq = (in_dim <= 2048) ? stack_buf : (int8_t *)malloc(4u * (size_t)in_dim);
    if (!xq) return;
    int t = t0;
    for (; t + 4 <= t1; t += 4) {
        int8_t *q0 = xq + 0u * (size_t)in_dim;
        int8_t *q1 = xq + 1u * (size_t)in_dim;
        int8_t *q2 = xq + 2u * (size_t)in_dim;
        int8_t *q3 = xq + 3u * (size_t)in_dim;
        float s0 = quantize_row_i8(x + (size_t)(t + 0) * (size_t)in_dim, q0, in_dim);
        float s1 = quantize_row_i8(x + (size_t)(t + 1) * (size_t)in_dim, q1, in_dim);
        float s2 = quantize_row_i8(x + (size_t)(t + 2) * (size_t)in_dim, q2, in_dim);
        float s3 = quantize_row_i8(x + (size_t)(t + 3) * (size_t)in_dim, q3, in_dim);
        q4_gemm_4rows(q0, q1, q2, q3, s0, s1, s2, s3, w_q4, scales_f16, b,
                      out + (size_t)(t + 0) * (size_t)out_dim,
                      out + (size_t)(t + 1) * (size_t)out_dim,
                      out + (size_t)(t + 2) * (size_t)out_dim,
                      out + (size_t)(t + 3) * (size_t)out_dim,
                      o0, o1, in_dim, 0);
    }
    for (; t < t1; t++) {
        float s = quantize_row_i8(x + (size_t)t * (size_t)in_dim, xq, in_dim);
        q4_gemm_1row(xq, s, w_q4, scales_f16, b, out + (size_t)t * (size_t)out_dim, o0, o1, in_dim, 0);
    }
    if (xq != stack_buf) free(xq);
}

static void conv1d_fused_range(const float *x, int is_q4,
                               const int8_t *w_q8, const float *scales_q8,
                               const uint8_t *w_q4, const uint16_t *scales_f16,
                               const float *b, float *out,
                               int T, int t0, int t1, int in_c, int out_c,
                               int k, int dilation, float lrelu_slope, int add_to_out) {
    const int in_dim = k * in_c;
    int8_t stack_buf[4 * 2048];
    int8_t *xq = (in_dim <= 2048) ? stack_buf : (int8_t *)malloc(4u * (size_t)in_dim);
    if (!xq) return;
    int t = t0;
    for (; t + 4 <= t1; t += 4) {
        int8_t *q0 = xq + 0u * (size_t)in_dim;
        int8_t *q1 = xq + 1u * (size_t)in_dim;
        int8_t *q2 = xq + 2u * (size_t)in_dim;
        int8_t *q3 = xq + 3u * (size_t)in_dim;
        float s0 = gather_and_quantize_conv1d_row(x, T, in_c, k, dilation, t + 0, lrelu_slope, q0);
        float s1 = gather_and_quantize_conv1d_row(x, T, in_c, k, dilation, t + 1, lrelu_slope, q1);
        float s2 = gather_and_quantize_conv1d_row(x, T, in_c, k, dilation, t + 2, lrelu_slope, q2);
        float s3 = gather_and_quantize_conv1d_row(x, T, in_c, k, dilation, t + 3, lrelu_slope, q3);
        float *y0 = out + (size_t)(t + 0) * (size_t)out_c;
        float *y1 = out + (size_t)(t + 1) * (size_t)out_c;
        float *y2 = out + (size_t)(t + 2) * (size_t)out_c;
        float *y3 = out + (size_t)(t + 3) * (size_t)out_c;
        if (add_to_out == 2 && in_c == out_c) {
            /* Fused residual: out[t] = x[t] + conv(lrelu(x))[t] with zero extra memcpy pass */
            memcpy(y0, x + (size_t)(t + 0) * (size_t)out_c, (size_t)out_c * sizeof(float));
            memcpy(y1, x + (size_t)(t + 1) * (size_t)out_c, (size_t)out_c * sizeof(float));
            memcpy(y2, x + (size_t)(t + 2) * (size_t)out_c, (size_t)out_c * sizeof(float));
            memcpy(y3, x + (size_t)(t + 3) * (size_t)out_c, (size_t)out_c * sizeof(float));
        }
        int acc_mode = (add_to_out != 0);
        if (is_q4) {
            q4_gemm_4rows(q0, q1, q2, q3, s0, s1, s2, s3, w_q4, scales_f16, b, y0, y1, y2, y3, 0, out_c, in_dim, acc_mode);
        } else {
            q8_gemm_4rows(q0, q1, q2, q3, s0, s1, s2, s3, w_q8, scales_q8, b, y0, y1, y2, y3, 0, out_c, in_dim, acc_mode);
        }
    }
    for (; t < t1; t++) {
        float s = gather_and_quantize_conv1d_row(x, T, in_c, k, dilation, t, lrelu_slope, xq);
        float *yr = out + (size_t)t * (size_t)out_c;
        if (add_to_out == 2 && in_c == out_c) {
            memcpy(yr, x + (size_t)t * (size_t)out_c, (size_t)out_c * sizeof(float));
        }
        int acc_mode = (add_to_out != 0);
        if (is_q4) {
            q4_gemm_1row(xq, s, w_q4, scales_f16, b, yr, 0, out_c, in_dim, acc_mode);
        } else {
            q8_gemm_1row(xq, s, w_q8, scales_q8, b, yr, 0, out_c, in_dim, acc_mode);
        }
    }
    if (xq != stack_buf) free(xq);
}

static void conv1d_fp32_range(const float *x, const float *w, const float *b, float *out,
                              int T, int t0, int t1, int in_c, int out_c, int k, int dilation) {
    const int in_dim = k * in_c;
    const int pad = (k / 2) * dilation;
    const size_t row_bytes = (size_t)in_c * sizeof(float);
    float stack_col[4 * 512];
    float *col = (in_dim <= 512) ? stack_col : (float *)malloc(4u * (size_t)in_dim * sizeof(float));
    if (!col) return;
    for (int ts = t0; ts < t1; ts += 4) {
        int chunk = t1 - ts;
        if (chunk > 4) chunk = 4;
        for (int ti = 0; ti < chunk; ti++) {
            int t = ts + ti;
            float *dst = col + (size_t)ti * (size_t)in_dim;
            for (int ki = 0; ki < k; ki++) {
                int src_t = t + ki * dilation - pad;
                if (src_t >= 0 && src_t < T) {
                    memcpy(dst + (size_t)ki * (size_t)in_c, x + (size_t)src_t * (size_t)in_c, row_bytes);
                } else {
                    memset(dst + (size_t)ki * (size_t)in_c, 0, row_bytes);
                }
            }
        }
        if (chunk == 4 && in_dim >= 32) {
            linear_fp32_4rows(col + 0u * (size_t)in_dim,
                              col + 1u * (size_t)in_dim,
                              col + 2u * (size_t)in_dim,
                              col + 3u * (size_t)in_dim,
                              w, b,
                              out + (size_t)(ts + 0) * (size_t)out_c,
                              out + (size_t)(ts + 1) * (size_t)out_c,
                              out + (size_t)(ts + 2) * (size_t)out_c,
                              out + (size_t)(ts + 3) * (size_t)out_c,
                              0, out_c, in_dim);
        } else {
            linear_fp32_range(col, w, b, out + (size_t)ts * (size_t)out_c, 0, chunk, 0, out_c, in_dim, out_c);
        }
    }
    if (col != stack_col) free(col);
}

static void snake_f32_range(const float *src, float *dst, int t0, int t1, int C, const float *alpha) {
    float a_stack[256], inv_stack[256];
    float *a_buf = (C <= 256) ? a_stack : (float *)malloc((size_t)C * sizeof(float));
    float *inv_buf = (C <= 256) ? inv_stack : (float *)malloc((size_t)C * sizeof(float));
    if (!a_buf || !inv_buf) {
        if (a_buf != a_stack) free(a_buf);
        if (inv_buf != inv_stack) free(inv_buf);
        return;
    }
    for (int c = 0; c < C; c++) {
        float a = alpha[c];
        if (a < 1e-4f) a = 1e-4f;
        a_buf[c] = a;
        inv_buf[c] = 1.0f / a;
    }

#if defined(VTTS_USE_NEON) || defined(VTTS_USE_AVX2) || defined(VTTS_USE_WASM_SIMD)
    const float k2oPi = 0.636619772367581343f;
    const float kDP1  = 1.5703125f;
    const float kDP2  = 4.837512969970703125e-4f;
    const float kDP3  = 7.549789948768648e-8f;
    const float kS1   = -0.16666667f;
    const float kS2   =  0.0083333310f;
    const float kS3   = -0.00019840874f;
    const float kS4   =  2.7525562e-6f;
    const float kC1   = -0.5f;
    const float kC2   =  0.041666646f;
    const float kC3   = -0.0013888378f;
    const float kC4   =  2.4760495e-5f;
#endif

    for (int t = t0; t < t1; t++) {
        const float *sr = src + (size_t)t * (size_t)C;
        float *dr = dst + (size_t)t * (size_t)C;
        int c = 0;
#if defined(VTTS_USE_NEON)
        const float32x4_t v2opi = vdupq_n_f32(k2oPi);
        const float32x4_t vdp1 = vdupq_n_f32(kDP1), vdp2 = vdupq_n_f32(kDP2), vdp3 = vdupq_n_f32(kDP3);
        const float32x4_t vs1 = vdupq_n_f32(kS1), vs2 = vdupq_n_f32(kS2), vs3 = vdupq_n_f32(kS3), vs4 = vdupq_n_f32(kS4);
        const float32x4_t vc1 = vdupq_n_f32(kC1), vc2 = vdupq_n_f32(kC2), vc3 = vdupq_n_f32(kC3), vc4 = vdupq_n_f32(kC4);
        const float32x4_t vone = vdupq_n_f32(1.0f), vlim = vdupq_n_f32(2048.0f);
        const uint32x4_t uone = vdupq_n_u32(1u);
        for (; c + 4 <= C; c += 4) {
            float32x4_t vx = vld1q_f32(sr + c);
            float32x4_t va = vld1q_f32(a_buf + c);
            float32x4_t vinva = vld1q_f32(inv_buf + c);
            float32x4_t ang = vmulq_f32(vx, va);
            if (vmaxvq_u32(vcgtq_f32(vabsq_f32(ang), vlim)) != 0u) {
                for (int j = 0; j < 4; j++) {
                    float s = sinf(a_buf[c + j] * sr[c + j]);
                    dr[c + j] = sr[c + j] + (s * s) * inv_buf[c + j];
                }
                continue;
            }
            float32x4_t qf = vrndnq_f32(vmulq_f32(ang, v2opi));
            int32x4_t qi = vcvtq_s32_f32(qf);
            float32x4_t r = vfmsq_f32(vfmsq_f32(vfmsq_f32(ang, qf, vdp1), qf, vdp2), qf, vdp3);
            float32x4_t r2 = vmulq_f32(r, r);
            float32x4_t ps = vfmaq_f32(vs3, r2, vs4);
            ps = vfmaq_f32(vs2, r2, ps);
            ps = vfmaq_f32(vs1, r2, ps);
            ps = vfmaq_f32(r, vmulq_f32(r, r2), ps);
            float32x4_t pc = vfmaq_f32(vc3, r2, vc4);
            pc = vfmaq_f32(vc2, r2, pc);
            pc = vfmaq_f32(vc1, r2, pc);
            pc = vfmaq_f32(vone, r2, pc);
            uint32x4_t odd = vtstq_u32(vreinterpretq_u32_s32(qi), uone);
            float32x4_t poly = vbslq_f32(odd, pc, ps);
            float32x4_t s2 = vmulq_f32(poly, poly);
            vst1q_f32(dr + c, vfmaq_f32(vx, s2, vinva));
        }
#elif defined(VTTS_USE_AVX2)
        const __m256 v2opi = _mm256_set1_ps(k2oPi);
        const __m256 vdp1 = _mm256_set1_ps(kDP1), vdp2 = _mm256_set1_ps(kDP2), vdp3 = _mm256_set1_ps(kDP3);
        const __m256 vs1 = _mm256_set1_ps(kS1), vs2 = _mm256_set1_ps(kS2), vs3 = _mm256_set1_ps(kS3), vs4 = _mm256_set1_ps(kS4);
        const __m256 vc1 = _mm256_set1_ps(kC1), vc2 = _mm256_set1_ps(kC2), vc3 = _mm256_set1_ps(kC3), vc4 = _mm256_set1_ps(kC4);
        const __m256 vone = _mm256_set1_ps(1.0f), vlim = _mm256_set1_ps(2048.0f);
        const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        const __m256i ione = _mm256_set1_epi32(1), izero = _mm256_setzero_si256();
        for (; c + 8 <= C; c += 8) {
            __m256 vx = _mm256_loadu_ps(sr + c);
            __m256 va = _mm256_loadu_ps(a_buf + c);
            __m256 vinva = _mm256_loadu_ps(inv_buf + c);
            __m256 ang = _mm256_mul_ps(vx, va);
            if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(ang, vabs), vlim, _CMP_GT_OQ)) != 0) {
                for (int j = 0; j < 8; j++) {
                    float s = sinf(a_buf[c + j] * sr[c + j]);
                    dr[c + j] = sr[c + j] + (s * s) * inv_buf[c + j];
                }
                continue;
            }
            __m256 qf = _mm256_round_ps(_mm256_mul_ps(ang, v2opi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m256i qi = _mm256_cvtps_epi32(qf);
            __m256 r = _mm256_sub_ps(ang, _mm256_mul_ps(qf, vdp1));
            r = _mm256_sub_ps(r, _mm256_mul_ps(qf, vdp2));
            r = _mm256_sub_ps(r, _mm256_mul_ps(qf, vdp3));
            __m256 r2 = _mm256_mul_ps(r, r);
            __m256 ps = _mm256_add_ps(vs3, _mm256_mul_ps(r2, vs4));
            ps = _mm256_add_ps(vs2, _mm256_mul_ps(r2, ps));
            ps = _mm256_add_ps(vs1, _mm256_mul_ps(r2, ps));
            ps = _mm256_add_ps(r, _mm256_mul_ps(_mm256_mul_ps(r, r2), ps));
            __m256 pc = _mm256_add_ps(vc3, _mm256_mul_ps(r2, vc4));
            pc = _mm256_add_ps(vc2, _mm256_mul_ps(r2, pc));
            pc = _mm256_add_ps(vc1, _mm256_mul_ps(r2, pc));
            pc = _mm256_add_ps(vone, _mm256_mul_ps(r2, pc));
            __m256 odd = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_and_si256(qi, ione), izero));
            __m256 poly = _mm256_blendv_ps(ps, pc, odd);
            __m256 s2 = _mm256_mul_ps(poly, poly);
            _mm256_storeu_ps(dr + c, _mm256_add_ps(vx, _mm256_mul_ps(s2, vinva)));
        }
#elif defined(VTTS_USE_WASM_SIMD)
        const v128_t v2opi = wasm_f32x4_splat(k2oPi);
        const v128_t vdp1 = wasm_f32x4_splat(kDP1), vdp2 = wasm_f32x4_splat(kDP2), vdp3 = wasm_f32x4_splat(kDP3);
        const v128_t vs1 = wasm_f32x4_splat(kS1), vs2 = wasm_f32x4_splat(kS2), vs3 = wasm_f32x4_splat(kS3), vs4 = wasm_f32x4_splat(kS4);
        const v128_t vc1 = wasm_f32x4_splat(kC1), vc2 = wasm_f32x4_splat(kC2), vc3 = wasm_f32x4_splat(kC3), vc4 = wasm_f32x4_splat(kC4);
        const v128_t vone = wasm_f32x4_splat(1.0f), vlim = wasm_f32x4_splat(2048.0f);
        const v128_t ione = wasm_i32x4_splat(1), izero = wasm_i32x4_splat(0);
        for (; c + 4 <= C; c += 4) {
            v128_t vx = wasm_v128_load(sr + c);
            v128_t va = wasm_v128_load(a_buf + c);
            v128_t vinva = wasm_v128_load(inv_buf + c);
            v128_t ang = wasm_f32x4_mul(vx, va);
            if (wasm_v128_any_true(wasm_f32x4_gt(wasm_f32x4_abs(ang), vlim))) {
                for (int j = 0; j < 4; j++) {
                    float s = sinf(a_buf[c + j] * sr[c + j]);
                    dr[c + j] = sr[c + j] + (s * s) * inv_buf[c + j];
                }
                continue;
            }
            v128_t qf = wasm_f32x4_nearest(wasm_f32x4_mul(ang, v2opi));
            v128_t qi = wasm_i32x4_trunc_sat_f32x4(qf);
            v128_t r = wasm_f32x4_sub(ang, wasm_f32x4_mul(qf, vdp1));
            r = wasm_f32x4_sub(r, wasm_f32x4_mul(qf, vdp2));
            r = wasm_f32x4_sub(r, wasm_f32x4_mul(qf, vdp3));
            v128_t r2 = wasm_f32x4_mul(r, r);
            v128_t ps = wasm_f32x4_add(vs3, wasm_f32x4_mul(r2, vs4));
            ps = wasm_f32x4_add(vs2, wasm_f32x4_mul(r2, ps));
            ps = wasm_f32x4_add(vs1, wasm_f32x4_mul(r2, ps));
            ps = wasm_f32x4_add(r, wasm_f32x4_mul(wasm_f32x4_mul(r, r2), ps));
            v128_t pc = wasm_f32x4_add(vc3, wasm_f32x4_mul(r2, vc4));
            pc = wasm_f32x4_add(vc2, wasm_f32x4_mul(r2, pc));
            pc = wasm_f32x4_add(vc1, wasm_f32x4_mul(r2, pc));
            pc = wasm_f32x4_add(vone, wasm_f32x4_mul(r2, pc));
            v128_t odd = wasm_i32x4_gt(wasm_v128_and(qi, ione), izero);
            v128_t poly = wasm_v128_bitselect(pc, ps, odd);
            v128_t s2 = wasm_f32x4_mul(poly, poly);
            wasm_v128_store(dr + c, wasm_f32x4_add(vx, wasm_f32x4_mul(s2, vinva)));
        }
#endif
        for (; c < C; c++) {
            float s = sinf(a_buf[c] * sr[c]);
            dr[c] = sr[c] + (s * s) * inv_buf[c];
        }
    }

    if (a_buf != a_stack) free(a_buf);
    if (inv_buf != inv_stack) free(inv_buf);
}

/* ---- Optional Persistent POSIX Thread Pool (Zero External Deps) ---- */

#ifdef VTTS_USE_THREADS

#define VTTS_MAX_THREADS 8
#define VTTS_POOL_SPIN   4096

enum {
    JOB_LINEAR_FP32 = 0,
    JOB_LINEAR_Q8   = 1,
    JOB_LINEAR_Q4   = 2,
    JOB_CONV1D_Q8   = 3,
    JOB_CONV1D_Q4   = 4,
    JOB_CONV1D_FP32 = 5,
    JOB_SNAKE_F32   = 6,
    JOB_RANGE_FN    = 7
};

typedef struct {
    int kind;
    int split_out; /* 1 = split along out_dim when T is small */
    int active_threads;
    const float *x;
    const float *w_f32;
    const int8_t *w_q8;
    const uint8_t *w_q4;
    const float *scales;
    const uint16_t *scales_f16;
    const float *b;
    float *out;
    int T;
    int in_dim;
    int out_dim;
    int k;
    int dilation;
    float lrelu_slope;
    int add_to_out;
    VttsRangeFn range_fn;
    void *range_ctx;
} PoolJob;

static pthread_mutex_t g_dispatch_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_pool_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_pool_cv_go = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  g_pool_cv_done = PTHREAD_COND_INITIALIZER;
static pthread_t       g_workers[VTTS_MAX_THREADS];
static int             g_n_threads = 0;
static int             g_inited = 0;
static int             g_shutdown = 0;
static unsigned int    g_gen = 0;
static int             g_pending = 0;
static int             g_sleepers = 0;
static int             g_master_sleeping = 0;
static PoolJob         g_job;

static inline void cpu_spin_pause(void) {
#if defined(__GNUC__) || defined(__clang__)
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#endif
#endif
}

static inline void split_4row_tiles(int n, int tid, int nt, int *s0, int *s1) {
    int n_tiles = (n + 3) / 4;
    int a = ((n_tiles * tid) / nt) * 4;
    int b = (tid == nt - 1) ? n : ((n_tiles * (tid + 1)) / nt) * 4;
    if (a > n) a = n;
    if (b > n) b = n;
    *s0 = a;
    *s1 = b;
}

static void run_job_slice(int tid) {
    int nt = g_job.active_threads;
    if (tid >= nt) return;
    if (g_job.kind == JOB_RANGE_FN) {
        int N = g_job.T;
        int s0 = (N * tid) / nt;
        int s1 = (N * (tid + 1)) / nt;
        if (s0 < s1) g_job.range_fn(s0, s1, g_job.range_ctx);
        return;
    }
    if (g_job.kind == JOB_SNAKE_F32) {
        int T = g_job.T;
        int t0 = (T * tid) / nt;
        int t1 = (T * (tid + 1)) / nt;
        if (t0 < t1) snake_f32_range(g_job.x, g_job.out, t0, t1, g_job.in_dim, g_job.scales);
        return;
    }
    if (g_job.kind == JOB_CONV1D_FP32) {
        int t0, t1;
        split_4row_tiles(g_job.T, tid, nt, &t0, &t1);
        if (t0 < t1) {
            conv1d_fp32_range(g_job.x, g_job.w_f32, g_job.b, g_job.out,
                              g_job.T, t0, t1, g_job.in_dim, g_job.out_dim, g_job.k, g_job.dilation);
        }
        return;
    }
    if (g_job.kind == JOB_CONV1D_Q8 || g_job.kind == JOB_CONV1D_Q4) {
        int t0, t1;
        split_4row_tiles(g_job.T, tid, nt, &t0, &t1);
        if (t0 >= t1) return;
        conv1d_fused_range(g_job.x, g_job.kind == JOB_CONV1D_Q4,
                           g_job.w_q8, g_job.scales, g_job.w_q4, g_job.scales_f16,
                           g_job.b, g_job.out, g_job.T, t0, t1,
                           g_job.in_dim, g_job.out_dim, g_job.k, g_job.dilation,
                           g_job.lrelu_slope, g_job.add_to_out);
        return;
    }

    int t0 = 0, t1 = g_job.T, o0 = 0, o1 = g_job.out_dim;
    if (g_job.split_out) {
        split_4row_tiles(g_job.out_dim, tid, nt, &o0, &o1);
        if (o0 >= o1) return;
    } else {
        split_4row_tiles(g_job.T, tid, nt, &t0, &t1);
        if (t0 >= t1) return;
    }

    if (g_job.kind == JOB_LINEAR_Q8) {
        linear_q8_range(g_job.x, g_job.w_q8, g_job.scales, g_job.b, g_job.out, t0, t1, o0, o1, g_job.in_dim, g_job.out_dim);
    } else if (g_job.kind == JOB_LINEAR_Q4) {
        linear_q4_range(g_job.x, g_job.w_q4, g_job.scales_f16, g_job.b, g_job.out, t0, t1, o0, o1, g_job.in_dim, g_job.out_dim);
    } else {
        linear_fp32_range(g_job.x, g_job.w_f32, g_job.b, g_job.out, t0, t1, o0, o1, g_job.in_dim, g_job.out_dim);
    }
}

static void *pool_worker_fn(void *arg) {
    int tid = (int)(intptr_t)arg;
    unsigned int my_gen = 0;
    for (;;) {
#if defined(__GNUC__) || defined(__clang__)
        int got_work = 0;
        for (int spin = 0; spin < VTTS_POOL_SPIN; spin++) {
            if (__atomic_load_n(&g_shutdown, __ATOMIC_ACQUIRE)) return NULL;
            if (__atomic_load_n(&g_gen, __ATOMIC_ACQUIRE) != my_gen) {
                got_work = 1;
                break;
            }
            cpu_spin_pause();
        }
        if (!got_work) {
            pthread_mutex_lock(&g_pool_mtx);
            __atomic_fetch_add(&g_sleepers, 1, __ATOMIC_SEQ_CST);
            while (!__atomic_load_n(&g_shutdown, __ATOMIC_ACQUIRE) &&
                   __atomic_load_n(&g_gen, __ATOMIC_SEQ_CST) == my_gen) {
                pthread_cond_wait(&g_pool_cv_go, &g_pool_mtx);
            }
            __atomic_fetch_sub(&g_sleepers, 1, __ATOMIC_SEQ_CST);
            if (__atomic_load_n(&g_shutdown, __ATOMIC_ACQUIRE)) {
                pthread_mutex_unlock(&g_pool_mtx);
                return NULL;
            }
            pthread_mutex_unlock(&g_pool_mtx);
        }
        my_gen = __atomic_load_n(&g_gen, __ATOMIC_ACQUIRE);
        if (tid < g_job.active_threads) {
            run_job_slice(tid);
        }
        if (__atomic_sub_fetch(&g_pending, 1, __ATOMIC_SEQ_CST) == 0) {
            if (__atomic_load_n(&g_master_sleeping, __ATOMIC_SEQ_CST) != 0) {
                pthread_mutex_lock(&g_pool_mtx);
                pthread_cond_signal(&g_pool_cv_done);
                pthread_mutex_unlock(&g_pool_mtx);
            }
        }
#else
        pthread_mutex_lock(&g_pool_mtx);
        while (!g_shutdown && g_gen == my_gen) {
            pthread_cond_wait(&g_pool_cv_go, &g_pool_mtx);
        }
        if (g_shutdown) {
            pthread_mutex_unlock(&g_pool_mtx);
            return NULL;
        }
        my_gen = g_gen;
        pthread_mutex_unlock(&g_pool_mtx);

        if (tid < g_job.active_threads) {
            run_job_slice(tid);
        }
        pthread_mutex_lock(&g_pool_mtx);
        if (--g_pending == 0) {
            pthread_cond_signal(&g_pool_cv_done);
        }
        pthread_mutex_unlock(&g_pool_mtx);
#endif
    }
}

static void pool_shutdown_atexit(void) {
    if (!g_inited || g_n_threads <= 1) return;
    pthread_mutex_lock(&g_pool_mtx);
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&g_shutdown, 1, __ATOMIC_SEQ_CST);
#else
    g_shutdown = 1;
#endif
    pthread_cond_broadcast(&g_pool_cv_go);
    pthread_mutex_unlock(&g_pool_mtx);
    for (int i = 1; i < g_n_threads; i++) {
        pthread_join(g_workers[i], NULL);
    }
    g_inited = 0;
    g_n_threads = 0;
}

static void pool_ensure_init(void) {
    if (g_inited) return;
    g_inited = 1;
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int nt = (ncpu >= 4) ? 4 : (ncpu >= 1 ? (int)ncpu : 4);
    const char *env = getenv("VTTS_THREADS");
    if (env && env[0] != '\0') {
        int v = atoi(env);
        if (v >= 1 && v <= VTTS_MAX_THREADS) nt = v;
    }
    g_n_threads = nt;
    if (nt > 1) {
        for (int i = 1; i < nt; i++) {
            if (pthread_create(&g_workers[i], NULL, pool_worker_fn, (void *)(intptr_t)i) != 0) {
                g_n_threads = i;
                break;
            }
        }
        if (g_n_threads > 1) atexit(pool_shutdown_atexit);
    }
}

static void run_single_thread(const PoolJob *job) {
    if (job->kind == JOB_RANGE_FN) {
        job->range_fn(0, job->T, job->range_ctx);
    } else if (job->kind == JOB_SNAKE_F32) {
        snake_f32_range(job->x, job->out, 0, job->T, job->in_dim, job->scales);
    } else if (job->kind == JOB_CONV1D_FP32) {
        conv1d_fp32_range(job->x, job->w_f32, job->b, job->out, job->T, 0, job->T,
                          job->in_dim, job->out_dim, job->k, job->dilation);
    } else if (job->kind == JOB_CONV1D_Q8 || job->kind == JOB_CONV1D_Q4) {
        conv1d_fused_range(job->x, job->kind == JOB_CONV1D_Q4,
                           job->w_q8, job->scales, job->w_q4, job->scales_f16,
                           job->b, job->out, job->T, 0, job->T,
                           job->in_dim, job->out_dim, job->k, job->dilation,
                           job->lrelu_slope, job->add_to_out);
    } else if (job->kind == JOB_LINEAR_Q8) {
        linear_q8_range(job->x, job->w_q8, job->scales, job->b, job->out, 0, job->T, 0, job->out_dim, job->in_dim, job->out_dim);
    } else if (job->kind == JOB_LINEAR_Q4) {
        linear_q4_range(job->x, job->w_q4, job->scales_f16, job->b, job->out, 0, job->T, 0, job->out_dim, job->in_dim, job->out_dim);
    } else {
        linear_fp32_range(job->x, job->w_f32, job->b, job->out, 0, job->T, 0, job->out_dim, job->in_dim, job->out_dim);
    }
}

static void dispatch_pool_job(PoolJob *job, int nt_req) {
    pthread_mutex_lock(&g_dispatch_mtx);
    pool_ensure_init();
    int nt = (nt_req > 0 && nt_req < g_n_threads) ? nt_req : g_n_threads;
    if (nt <= 1) {
        pthread_mutex_unlock(&g_dispatch_mtx);
        run_single_thread(job);
        return;
    }
    job->active_threads = nt;

#if defined(__GNUC__) || defined(__clang__)
    g_job = *job;
    __atomic_store_n(&g_pending, g_n_threads - 1, __ATOMIC_RELEASE);
    unsigned int next_gen = __atomic_load_n(&g_gen, __ATOMIC_RELAXED) + 1u;
    __atomic_store_n(&g_gen, next_gen, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&g_sleepers, __ATOMIC_SEQ_CST) > 0) {
        pthread_mutex_lock(&g_pool_mtx);
        pthread_cond_broadcast(&g_pool_cv_go);
        pthread_mutex_unlock(&g_pool_mtx);
    }

    run_job_slice(0);

    for (int spin = 0; spin < VTTS_POOL_SPIN; spin++) {
        if (__atomic_load_n(&g_pending, __ATOMIC_ACQUIRE) == 0) {
            pthread_mutex_unlock(&g_dispatch_mtx);
            return;
        }
        cpu_spin_pause();
    }
    pthread_mutex_lock(&g_pool_mtx);
    __atomic_store_n(&g_master_sleeping, 1, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&g_pending, __ATOMIC_SEQ_CST) > 0) {
        pthread_cond_wait(&g_pool_cv_done, &g_pool_mtx);
    }
    __atomic_store_n(&g_master_sleeping, 0, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_pool_mtx);
#else
    pthread_mutex_lock(&g_pool_mtx);
    g_job = *job;
    g_pending = g_n_threads - 1;
    g_gen++;
    pthread_cond_broadcast(&g_pool_cv_go);
    pthread_mutex_unlock(&g_pool_mtx);

    run_job_slice(0);

    pthread_mutex_lock(&g_pool_mtx);
    while (g_pending > 0) {
        pthread_cond_wait(&g_pool_cv_done, &g_pool_mtx);
    }
    pthread_mutex_unlock(&g_pool_mtx);
#endif
    pthread_mutex_unlock(&g_dispatch_mtx);
}

static void dispatch_compute_job(PoolJob *job) {
    size_t work = (size_t)job->T * (size_t)job->in_dim * (size_t)job->out_dim;
    if (job->kind == JOB_CONV1D_Q8 || job->kind == JOB_CONV1D_Q4 || job->kind == JOB_CONV1D_FP32) {
        work *= (size_t)job->k;
    }
    if (work < 524288u || (job->T < 16 && !job->split_out)) {
        run_single_thread(job);
        return;
    }
    dispatch_pool_job(job, 0);
}

void vtts_parallel_for(int n_items, int min_per_thread, VttsRangeFn fn, void *ctx) {
    if (n_items <= 0 || !fn) return;
    if (min_per_thread < 1) min_per_thread = 1;
    int max_nt = n_items / min_per_thread;
    if (max_nt <= 1) {
        fn(0, n_items, ctx);
        return;
    }
    PoolJob job = {0};
    job.kind = JOB_RANGE_FN;
    job.T = n_items;
    job.range_fn = fn;
    job.range_ctx = ctx;
    dispatch_pool_job(&job, max_nt);
}

void vtts_linear_fp32(const float *x, const float *w, const float *b, float *out,
                      int T, int in_dim, int out_dim) {
    PoolJob job = {0};
    job.kind = JOB_LINEAR_FP32;
    job.split_out = (T < 32 && out_dim >= 64);
    job.x = x; job.w_f32 = w; job.b = b; job.out = out;
    job.T = T; job.in_dim = in_dim; job.out_dim = out_dim;
    dispatch_compute_job(&job);
}

void vtts_linear_q8(const float *x, const int8_t *w_q8, const float *scales, const float *b,
                    float *out, int T, int in_dim, int out_dim) {
    PoolJob job = {0};
    job.kind = JOB_LINEAR_Q8;
    job.split_out = (T < 32 && out_dim >= 64);
    job.x = x; job.w_q8 = w_q8; job.scales = scales; job.b = b; job.out = out;
    job.T = T; job.in_dim = in_dim; job.out_dim = out_dim;
    dispatch_compute_job(&job);
}

void vtts_linear_q4(const float *x, const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                    float *out, int T, int in_dim, int out_dim) {
    PoolJob job = {0};
    job.kind = JOB_LINEAR_Q4;
    job.split_out = (T < 32 && out_dim >= 64);
    job.x = x; job.w_q4 = w_q4; job.scales_f16 = scales_f16; job.b = b; job.out = out;
    job.T = T; job.in_dim = in_dim; job.out_dim = out_dim;
    dispatch_compute_job(&job);
}

void vtts_conv1d_fused_q8(const float *x, const int8_t *w_q8, const float *scales, const float *b,
                          float *out, int T, int in_c, int out_c, int k, int dilation,
                          float lrelu_slope, int add_to_out) {
    PoolJob job = {0};
    job.kind = JOB_CONV1D_Q8;
    job.x = x; job.w_q8 = w_q8; job.scales = scales; job.b = b; job.out = out;
    job.T = T; job.in_dim = in_c; job.out_dim = out_c;
    job.k = k; job.dilation = dilation; job.lrelu_slope = lrelu_slope; job.add_to_out = add_to_out;
    dispatch_compute_job(&job);
}

void vtts_conv1d_fused_q4(const float *x, const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                          float *out, int T, int in_c, int out_c, int k, int dilation,
                          float lrelu_slope, int add_to_out) {
    PoolJob job = {0};
    job.kind = JOB_CONV1D_Q4;
    job.x = x; job.w_q4 = w_q4; job.scales_f16 = scales_f16; job.b = b; job.out = out;
    job.T = T; job.in_dim = in_c; job.out_dim = out_c;
    job.k = k; job.dilation = dilation; job.lrelu_slope = lrelu_slope; job.add_to_out = add_to_out;
    dispatch_compute_job(&job);
}

void vtts_conv1d_fp32(const float *x, const float *w, const float *b, float *out,
                      int T, int in_c, int out_c, int k, int dilation) {
    PoolJob job = {0};
    job.kind = JOB_CONV1D_FP32;
    job.x = x; job.w_f32 = w; job.b = b; job.out = out;
    job.T = T; job.in_dim = in_c; job.out_dim = out_c;
    job.k = k; job.dilation = dilation;
    dispatch_compute_job(&job);
}

void vtts_snake_f32(const float *src, float *dst, int T, int C, const float *alpha) {
    if (T <= 0 || C <= 0) return;
    if ((size_t)T * (size_t)C < 16384u || T < 16) {
        snake_f32_range(src, dst, 0, T, C, alpha);
        return;
    }
    PoolJob job = {0};
    job.kind = JOB_SNAKE_F32;
    job.x = src; job.out = dst; job.scales = alpha;
    job.T = T; job.in_dim = C;
    dispatch_pool_job(&job, 0);
}

#else

void vtts_parallel_for(int n_items, int min_per_thread, VttsRangeFn fn, void *ctx) {
    (void)min_per_thread;
    if (n_items > 0 && fn) fn(0, n_items, ctx);
}

void vtts_linear_fp32(const float *x, const float *w, const float *b, float *out,
                      int T, int in_dim, int out_dim) {
    linear_fp32_range(x, w, b, out, 0, T, 0, out_dim, in_dim, out_dim);
}

void vtts_linear_q8(const float *x, const int8_t *w_q8, const float *scales, const float *b,
                    float *out, int T, int in_dim, int out_dim) {
    linear_q8_range(x, w_q8, scales, b, out, 0, T, 0, out_dim, in_dim, out_dim);
}

void vtts_linear_q4(const float *x, const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                    float *out, int T, int in_dim, int out_dim) {
    linear_q4_range(x, w_q4, scales_f16, b, out, 0, T, 0, out_dim, in_dim, out_dim);
}

void vtts_conv1d_fused_q8(const float *x, const int8_t *w_q8, const float *scales, const float *b,
                          float *out, int T, int in_c, int out_c, int k, int dilation,
                          float lrelu_slope, int add_to_out) {
    conv1d_fused_range(x, 0, w_q8, scales, NULL, NULL, b, out, T, 0, T, in_c, out_c, k, dilation, lrelu_slope, add_to_out);
}

void vtts_conv1d_fused_q4(const float *x, const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                          float *out, int T, int in_c, int out_c, int k, int dilation,
                          float lrelu_slope, int add_to_out) {
    conv1d_fused_range(x, 1, NULL, NULL, w_q4, scales_f16, b, out, T, 0, T, in_c, out_c, k, dilation, lrelu_slope, add_to_out);
}

void vtts_conv1d_fp32(const float *x, const float *w, const float *b, float *out,
                      int T, int in_c, int out_c, int k, int dilation) {
    conv1d_fp32_range(x, w, b, out, T, 0, T, in_c, out_c, k, dilation);
}

void vtts_snake_f32(const float *src, float *dst, int T, int C, const float *alpha) {
    snake_f32_range(src, dst, 0, T, C, alpha);
}

#endif
