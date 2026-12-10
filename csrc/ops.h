#ifndef VTTS_OPS_H
#define VTTS_OPS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Simple bump-pointer scratch arena (zero malloc inside layer loops). */
typedef struct {
    uint8_t *base;
    size_t   cap;
    size_t   used;
} VttsArena;

int    vtts_arena_init(VttsArena *a, size_t cap_bytes);
void   vtts_arena_free(VttsArena *a);
void   vtts_arena_reset(VttsArena *a);
size_t vtts_arena_mark(const VttsArena *a);
void   vtts_arena_restore(VttsArena *a, size_t mark);
float *vtts_arena_alloc_f32(VttsArena *a, size_t count);

/* Core tensor kernels (C99 scalar + NEON/AVX2/WASM-SIMD128 fast paths). */
void vtts_add_sinusoidal_pe(float *x, int L, int D);
void vtts_conv1d_dw(const float *x, const float *w, const float *b, float *out, int T, int D, int K);
void vtts_conv1d_dw_dilated(const float *x, const float *w, const float *b, float *out, int T, int D, int K, int dilation);
void vtts_layernorm_no_affine(float *x, int T, int D, float eps);
void vtts_layernorm_affine(float *x, const float *gamma, const float *beta, int T, int D, float eps);
void vtts_gelu_tanh_inplace(float *x, size_t n);
void vtts_add_inplace(float *dst, const float *src, size_t n);

void vtts_linear_fp32(const float *x, const float *w, const float *b, float *out, int T, int in_dim, int out_dim);
void vtts_linear_q8(const float *x, const int8_t *w_q8, const float *scales, const float *b,
                    float *out, int T, int in_dim, int out_dim);
void vtts_linear_q4(const float *x, const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                    float *out, int T, int in_dim, int out_dim);

/* Parallel L1-fused Conv1D (optional input leaky_relu + optional residual add) for Q8/Q4 weights. */
void vtts_conv1d_fused_q8(const float *x, const int8_t *w_q8, const float *scales, const float *b,
                          float *out, int T, int in_c, int out_c, int k, int dilation,
                          float lrelu_slope, int add_to_out);
void vtts_conv1d_fused_q4(const float *x, const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                          float *out, int T, int in_c, int out_c, int k, int dilation,
                          float lrelu_slope, int add_to_out);
void vtts_conv1d_fp32(const float *x, const float *w, const float *b, float *out,
                      int T, int in_c, int out_c, int k, int dilation);

/* Parallel SIMD Snake activation: dst[i] = src[i] + sin^2(a * src[i]) / a (src == dst allowed). */
void vtts_snake_f32(const float *src, float *dst, int T, int C, const float *alpha);

typedef void (*VttsRangeFn)(int start, int end, void *ctx);
void vtts_parallel_for(int n_items, int min_per_thread, VttsRangeFn fn, void *ctx);

/* Portable scalar reference implementations (used for SIMD parity tests). */
void vtts_linear_fp32_scalar(const float *x, const float *w, const float *b, float *out, int T, int in_dim, int out_dim);
void vtts_linear_q8_scalar(const float *x, const int8_t *w_q8, const float *scales, const float *b,
                           float *out, int T, int in_dim, int out_dim);
void vtts_linear_q4_scalar(const float *x, const uint8_t *w_q4, const uint16_t *scales_f16, const float *b,
                           float *out, int T, int in_dim, int out_dim);

const char *vtts_active_simd_name(void);

#ifdef __cplusplus
}
#endif

#endif /* VTTS_OPS_H */
