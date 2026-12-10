/*
 * Pure C99 Radix-2 Cooley-Tukey iSTFT with periodic Hann window & overlap-add.
 * Exact numerical parity with torch.istft(..., center=True) and numpy.fft.irfft.
 */
#include "istft.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int vtts_istft_init(VttsIstftPlan *plan, int n_fft, int hop_length) {
    memset(plan, 0, sizeof(*plan));
    if (n_fft <= 0 || (n_fft & (n_fft - 1)) != 0 || hop_length <= 0) {
        return -1; /* n_fft must be a power of 2 */
    }
    plan->n_fft = n_fft;
    plan->hop_length = hop_length;
    plan->n_bins = n_fft / 2 + 1;

    plan->bitrev = (int *)malloc((size_t)n_fft * sizeof(int));
    plan->tw_cos = (float *)malloc((size_t)(n_fft / 2) * sizeof(float));
    plan->tw_sin = (float *)malloc((size_t)(n_fft / 2) * sizeof(float));
    plan->window = (float *)malloc((size_t)n_fft * sizeof(float));
    if (!plan->bitrev || !plan->tw_cos || !plan->tw_sin || !plan->window) {
        vtts_istft_free(plan);
        return -1;
    }

    int log2n = 0;
    for (int tmp = n_fft; tmp > 1; tmp >>= 1) log2n++;

    for (int i = 0; i < n_fft; i++) {
        int rev = 0;
        int x = i;
        for (int b = 0; b < log2n; b++) {
            rev = (rev << 1) | (x & 1);
            x >>= 1;
        }
        plan->bitrev[i] = rev;
    }

    /* Twiddles for IFFT: exp(+2*pi*i * k / N) */
    for (int k = 0; k < n_fft / 2; k++) {
        double ang = (2.0 * M_PI * (double)k) / (double)n_fft;
        plan->tw_cos[k] = (float)cos(ang);
        plan->tw_sin[k] = (float)sin(ang);
    }

    /* Periodic Hann window: 0.5 - 0.5 * cos(2*pi*n / N) */
    for (int n = 0; n < n_fft; n++) {
        double ang = (2.0 * M_PI * (double)n) / (double)n_fft;
        plan->window[n] = (float)(0.5 - 0.5 * cos(ang));
    }

    return 0;
}

void vtts_istft_free(VttsIstftPlan *plan) {
    free(plan->bitrev);
    free(plan->tw_cos);
    free(plan->tw_sin);
    free(plan->window);
    memset(plan, 0, sizeof(*plan));
}

/* In-place Radix-2 Cooley-Tukey IFFT (scaled by 1/N). */
static void ifft_radix2(const VttsIstftPlan *plan, float *re, float *im) {
    const int N = plan->n_fft;

    for (int i = 0; i < N; i++) {
        int j = plan->bitrev[i];
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }

    for (int len = 2; len <= N; len <<= 1) {
        int half = len >> 1;
        int step = N / len;
        for (int i = 0; i < N; i += len) {
            for (int k = 0; k < half; k++) {
                float wr = plan->tw_cos[k * step];
                float wi = plan->tw_sin[k * step];
                int u = i + k;
                int v = u + half;

                float vr = re[v] * wr - im[v] * wi;
                float vi = re[v] * wi + im[v] * wr;

                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] = re[u] + vr;
                im[u] = im[u] + vi;
            }
        }
    }

    const float inv_n = 1.0f / (float)N;
    for (int i = 0; i < N; i++) {
        re[i] *= inv_n;
    }
}

int vtts_istft_from_vocos_head(const VttsIstftPlan *plan,
                               const float *head_out,
                               int T,
                               float *out_pcm,
                               float *work_re,
                               float *work_im,
                               float *work_full_y,
                               float *work_full_w) {
    if (!plan || !head_out || T <= 0 || !out_pcm) return -1;

    const int N = plan->n_fft;
    const int hop = plan->hop_length;
    const int n_bins = plan->n_bins;
    const int full_len = N + (T - 1) * hop;

    memset(work_full_y, 0, (size_t)full_len * sizeof(float));
    memset(work_full_w, 0, (size_t)full_len * sizeof(float));

    for (int t = 0; t < T; t++) {
        const float *mag_raw = head_out + (size_t)t * (size_t)(2 * n_bins);
        const float *phs_raw = mag_raw + n_bins;

        /* Fill positive frequencies [0 .. N/2] */
        for (int k = 0; k < n_bins; k++) {
            float m = mag_raw[k];
            if (m < -10.0f) m = -10.0f;
            if (m > 6.0f)   m = 6.0f;
            float mag = expf(m);
            float p = phs_raw[k];
            work_re[k] = mag * cosf(p);
            work_im[k] = mag * sinf(p);
        }
        /* Hermitian symmetry for real signal: X[N-k] = conj(X[k]) */
        work_im[0] = 0.0f;
        work_im[N / 2] = 0.0f;
        for (int k = 1; k < N / 2; k++) {
            work_re[N - k] =  work_re[k];
            work_im[N - k] = -work_im[k];
        }

        ifft_radix2(plan, work_re, work_im);

        int start = t * hop;
        for (int n = 0; n < N; n++) {
            float w = plan->window[n];
            work_full_y[start + n] += work_re[n] * w;
            work_full_w[start + n] += w * w;
        }
    }

    int pad = N / 2;
    int out_len = full_len - 2 * pad;
    if (out_len <= 0) return 0;

    for (int i = 0; i < out_len; i++) {
        float ws = work_full_w[pad + i];
        out_pcm[i] = (ws > 1e-8f) ? (work_full_y[pad + i] / ws) : 0.0f;
    }
    return out_len;
}
