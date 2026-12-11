/*
 * Kernel SIMD-vs-Scalar parity tests, .vtts loader fuzz tests, and WAV edge-case tests.
 */
#include "../csrc/istft.h"
#include "../csrc/ops.h"
#include "../csrc/vtts.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng_state = 123456789u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static float randf(void) {
    return ((float)(xorshift32() & 0xFFFFu) / 32768.0f) - 1.0f;
}

static void test_simd_vs_scalar(void) {
    const int in_dims[]  = {1, 3, 7, 15, 16, 17, 31, 64, 192, 576};
    const int out_dims[] = {1, 5, 13, 192, 576, 1026};
    const int T = 7;

    float max_diff_f32 = 0.0f;
    float max_diff_q8  = 0.0f;
    float max_diff_q4  = 0.0f;

    for (size_t a = 0; a < sizeof(in_dims) / sizeof(in_dims[0]); a++) {
        for (size_t b = 0; b < sizeof(out_dims) / sizeof(out_dims[0]); b++) {
            int in_d = in_dims[a];
            int out_d = out_dims[b];
            if (in_d * out_d > 600000) continue;

            float  *x      = (float *)malloc((size_t)(T * in_d) * sizeof(float));
            float  *wf     = (float *)malloc((size_t)(out_d * in_d) * sizeof(float));
            int8_t *wq     = (int8_t *)malloc((size_t)(out_d * in_d));
            float  *scales = (float *)malloc((size_t)out_d * sizeof(float));
            float  *bias   = (float *)malloc((size_t)out_d * sizeof(float));
            float  *y_ref  = (float *)malloc((size_t)(T * out_d) * sizeof(float));
            float  *y_simd = (float *)malloc((size_t)(T * out_d) * sizeof(float));

            for (int i = 0; i < T * in_d; i++) x[i] = randf();
            for (int i = 0; i < out_d * in_d; i++) {
                wf[i] = randf();
                wq[i] = (int8_t)((int)(xorshift32() % 255u) - 127);
            }
            for (int i = 0; i < out_d; i++) {
                scales[i] = 0.005f + 0.02f * fabsf(randf());
                bias[i] = randf() * 0.1f;
            }

            vtts_linear_fp32_scalar(x, wf, bias, y_ref, T, in_d, out_d);
            vtts_linear_fp32(x, wf, bias, y_simd, T, in_d, out_d);
            for (int i = 0; i < T * out_d; i++) {
                float d = fabsf(y_ref[i] - y_simd[i]);
                if (d > max_diff_f32) max_diff_f32 = d;
            }

            vtts_linear_q8_scalar(x, wq, scales, bias, y_ref, T, in_d, out_d);
            vtts_linear_q8(x, wq, scales, bias, y_simd, T, in_d, out_d);
            for (int i = 0; i < T * out_d; i++) {
                float d = fabsf(y_ref[i] - y_simd[i]);
                if (d > max_diff_q8) max_diff_q8 = d;
            }

            if ((in_d % 32) == 0) {
                int ng = in_d / 32;
                uint8_t *wq4 = (uint8_t *)malloc((size_t)(out_d * (in_d / 2)));
                uint16_t *sc16 = (uint16_t *)malloc((size_t)(out_d * ng) * sizeof(uint16_t));
                for (int i = 0; i < out_d * (in_d / 2); i++) {
                    uint8_t lo = (uint8_t)(1u + (xorshift32() % 15u));
                    uint8_t hi = (uint8_t)(1u + (xorshift32() % 15u));
                    wq4[i] = (uint8_t)(lo | (hi << 4));
                }
                for (int i = 0; i < out_d * ng; i++) {
                    /* FP16 values around 0.005..0.05 (exp=8..11 -> bits 0x2000..0x2C00) */
                    sc16[i] = (uint16_t)(0x2400u + (xorshift32() & 0x07FFu));
                }
                vtts_linear_q4_scalar(x, wq4, sc16, bias, y_ref, T, in_d, out_d);
                vtts_linear_q4(x, wq4, sc16, bias, y_simd, T, in_d, out_d);
                for (int i = 0; i < T * out_d; i++) {
                    float d = fabsf(y_ref[i] - y_simd[i]);
                    if (d > max_diff_q4) max_diff_q4 = d;
                }
                free(wq4);
                free(sc16);
            }

            free(x); free(wf); free(wq); free(scales); free(bias); free(y_ref); free(y_simd);
        }
    }

    if (max_diff_f32 > 1e-4f || max_diff_q8 > 1e-4f || max_diff_q4 > 1e-4f) {
        fprintf(stderr, "[FAIL] SIMD vs Scalar mismatch: f32=%g q8=%g q4=%g\n", max_diff_f32, max_diff_q8, max_diff_q4);
        exit(1);
    }
    printf("[PASS] SIMD (%s) vs Scalar parity: max_diff_fp32=%.2e, max_diff_q8=%.2e, max_diff_q4=%.2e\n",
           vtts_active_simd_name(), max_diff_f32, max_diff_q8, max_diff_q4);
}

static void test_loader_fuzz(void) {
    /* 1. Empty / tiny / bad magic */
    uint8_t tiny[32];
    memset(tiny, 0, sizeof(tiny));
    if (vtts_load_buffer(NULL, 0) != NULL) exit(1);
    if (vtts_load_buffer(tiny, sizeof(tiny)) != NULL) exit(1);

    /* 2. Malformed headers with valid magic */
    uint8_t bad[256];
    for (int trial = 0; trial < 200; trial++) {
        for (size_t i = 0; i < sizeof(bad); i++) bad[i] = (uint8_t)(xorshift32() & 0xFFu);
        if (trial % 2 == 0) memcpy(bad, "VTTS", 4);
        VttsModel *m = vtts_load_buffer(bad, (size_t)(64 + (trial % 192)));
        if (m != NULL) {
            fprintf(stderr, "[FAIL] Loader accepted malformed fuzz buffer on trial %d\n", trial);
            vtts_free(m);
            exit(1);
        }
    }
    printf("[PASS] Binary .vtts loader fuzz test (200 malformed buffers cleanly rejected)\n");
}

static void test_wav_edge_cases(void) {
    float pcm[8] = {-2.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.5f, 0.123f};
    const char *path = "build/test_edge.wav";
    if (vtts_write_wav(path, pcm, 8, 22050) != 0) {
        fprintf(stderr, "[FAIL] vtts_write_wav failed\n");
        exit(1);
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) exit(1);
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fclose(fp);
    if (sz != 44 + 8 * 2) {
        fprintf(stderr, "[FAIL] Unexpected WAV size: %ld\n", sz);
        exit(1);
    }
    printf("[PASS] WAV writer edge-case test (44 + 16 = 60 bytes verified)\n");
}

static void test_snake_parity(void) {
    const int T = 64, C = 53;
    float *src = (float *)malloc((size_t)(T * C) * sizeof(float));
    float *dst = (float *)malloc((size_t)(T * C) * sizeof(float));
    float *alpha = (float *)malloc((size_t)C * sizeof(float));
    for (int c = 0; c < C; c++) alpha[c] = 0.05f + 15.0f * (0.5f + 0.5f * randf());
    for (int i = 0; i < T * C; i++) src[i] = randf() * 12.0f;
    vtts_snake_f32(src, dst, T, C, alpha);
    float max_diff = 0.0f;
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < C; c++) {
            float a = alpha[c] < 1e-4f ? 1e-4f : alpha[c];
            float v = src[t * C + c];
            float s = sinf(a * v);
            float ref = v + (s * s) / a;
            float d = fabsf(dst[t * C + c] - ref);
            if (d > max_diff) max_diff = d;
        }
    }
    free(src); free(dst); free(alpha);
    if (max_diff > 1e-4f) {
        fprintf(stderr, "[FAIL] Snake SIMD vs scalar mismatch: max_diff=%.2e\n", max_diff);
        exit(1);
    }
    printf("[PASS] Snake SIMD parity verified: max_diff=%.2e\n", max_diff);
}

static void test_fade_edges(void) {
    float buf[512];
    for (int i = 0; i < 512; i++) buf[i] = 1.0f;
    vtts_apply_fade(buf, 512, 22050, 8.0f);
    if (fabsf(buf[0]) > 1e-6f || fabsf(buf[511]) > 1e-6f || fabsf(buf[256] - 1.0f) > 1e-6f) {
        fprintf(stderr, "[FAIL] Fade edge check failed: b0=%g b256=%g b511=%g\n", buf[0], buf[256], buf[511]);
        exit(1);
    }
    /* Short buffer (< 2 * fade_len) must not overlap or NaN */
    float tiny[10];
    for (int i = 0; i < 10; i++) tiny[i] = 1.0f;
    vtts_apply_fade(tiny, 10, 22050, 8.0f);
    if (fabsf(tiny[0]) > 1e-6f || fabsf(tiny[9]) > 1e-6f || tiny[5] <= 0.8f) {
        fprintf(stderr, "[FAIL] Short fade check failed\n");
        exit(1);
    }
    printf("[PASS] Raised-cosine fade test (8ms @ 22050Hz + short buffer verified)\n");
}

int main(void) {
    test_simd_vs_scalar();
    test_snake_parity();
    test_loader_fuzz();
    test_wav_edge_cases();
    test_fade_edges();
    return 0;
}
