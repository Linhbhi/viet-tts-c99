#ifndef VTTS_ISTFT_H
#define VTTS_ISTFT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int n_fft;
    int hop_length;
    int n_bins;
    int *bitrev;
    float *tw_cos; /* size n_fft / 2 */
    float *tw_sin; /* size n_fft / 2 */
    float *window; /* periodic Hann window, size n_fft */
} VttsIstftPlan;

int  vtts_istft_init(VttsIstftPlan *plan, int n_fft, int hop_length);
void vtts_istft_free(VttsIstftPlan *plan);

/**
 * Convert Vocos head output [T, 2 * n_bins] (mag_raw || phase_raw) directly to
 * cropped center=True PCM float waveform.
 *
 * out_pcm must have capacity at least (T - 1) * hop_length (or n_fft if T == 1).
 * Returns number of output PCM samples, or -1 on error.
 */
int vtts_istft_from_vocos_head(const VttsIstftPlan *plan,
                               const float *head_out,
                               int T,
                               float *out_pcm,
                               float *work_re,      /* size n_fft */
                               float *work_im,      /* size n_fft */
                               float *work_full_y,  /* size n_fft + (T - 1) * hop_length */
                               float *work_full_w); /* size n_fft + (T - 1) * hop_length */

#ifdef __cplusplus
}
#endif

#endif /* VTTS_ISTFT_H */
