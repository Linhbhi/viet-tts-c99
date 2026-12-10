#define _POSIX_C_SOURCE 200809L
/*
 * VietTTS-C99 CLI: synthesize Vietnamese text directly to WAV (and optional RTF benchmark).
 */
#include "ops.h"
#include "vtts.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void apply_hpf_biquad(float *x, int n, float sr, float fc_hz) {
    if (!x || n <= 0 || fc_hz <= 0.0f || fc_hz >= 0.45f * sr) return;
    double w0 = 2.0 * 3.14159265358979323846 * (double)fc_hz / (double)sr;
    double cw = cos(w0), sw = sin(w0);
    double alpha = sw / 1.4142135623730951; /* Butterworth Q = 1/sqrt(2) */
    double a0 = 1.0 + alpha;
    double b0 = ((1.0 + cw) * 0.5) / a0;
    double b1 = (-(1.0 + cw)) / a0;
    double b2 = ((1.0 + cw) * 0.5) / a0;
    double a1 = (-2.0 * cw) / a0;
    double a2 = (1.0 - alpha) / a0;
    double x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0;
    for (int i = 0; i < n; i++) {
        double x0 = (double)x[i];
        double y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1; x1 = x0; y2 = y1; y1 = y0;
        x[i] = (float)y0;
    }
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void usage(const char *prog) {
    fprintf(stderr, "Usage: %s <model.vtts> <vietnamese_text> [-o out.wav] [-s|--speaker 0..4] [--speed 1.0] [--noise-scale 0.45] [--noise-w 0.25] [--space-scale 0.35] [--raw-timing] [--hpf 0] [--raw out.f32]\n", prog);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        usage(argv[0]);
        return 1;
    }

    const char *model_path = argv[1];
    const char *text = argv[2];
    const char *wav_path = "out.wav";
    const char *raw_path = NULL;
    float speed = 1.0f;
    float noise_scale = -1.0f;
    float noise_w = -1.0f;
    float space_scale = -1.0f;
    int raw_timing = 0;
    int speaker_id = 0;
    float hpf_hz = 0.0f;

    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            wav_path = argv[++i];
        } else if ((strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--speaker") == 0) && i + 1 < argc) {
            speaker_id = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--speed") == 0 && i + 1 < argc) {
            speed = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--noise-scale") == 0 && i + 1 < argc) {
            noise_scale = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--noise-w") == 0 && i + 1 < argc) {
            noise_w = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--space-scale") == 0 && i + 1 < argc) {
            space_scale = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--raw-timing") == 0) {
            raw_timing = 1;
        } else if (strcmp(argv[i], "--hpf") == 0 && i + 1 < argc) {
            hpf_hz = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--raw") == 0 && i + 1 < argc) {
            raw_path = argv[++i];
        } else {
            usage(argv[0]);
            return 1;
        }
    }

    double t0 = now_sec();
    VttsModel *model = vtts_load_file(model_path);
    double t1 = now_sec();
    if (!model) {
        fprintf(stderr, "Error: failed to load model %s\n", model_path);
        return 1;
    }

    VttsInfo info = vtts_get_info(model);
    if (noise_scale >= 0.0f || noise_w >= 0.0f) {
        vtts_set_noise_scales(model, noise_scale, noise_w);
    }
    if (raw_timing) {
        vtts_set_flow(model, 0, -1.0f);
    } else if (space_scale >= 0.0f) {
        vtts_set_flow(model, 1, space_scale);
    }
    vtts_set_speaker(model, speaker_id);
    float *pcm = NULL;
    int n_samples = 0;

    double t2 = now_sec();
    int rc = vtts_synthesize_text(model, text, speed, &pcm, &n_samples);
    if (rc == 0 && pcm && n_samples > 0 && hpf_hz > 0.0f) {
        apply_hpf_biquad(pcm, n_samples, (float)info.sample_rate, hpf_hz);
    }
    double t3 = now_sec();

    if (rc != 0 || !pcm || n_samples <= 0) {
        fprintf(stderr, "Error: synthesis failed\n");
        vtts_free(model);
        return 1;
    }

    if (wav_path && strcmp(wav_path, "-") != 0) {
        if (vtts_write_wav(wav_path, pcm, n_samples, (int)info.sample_rate) != 0) {
            fprintf(stderr, "Error: failed to write WAV %s\n", wav_path);
            free(pcm);
            vtts_free(model);
            return 1;
        }
    }

    if (raw_path) {
        FILE *rf = fopen(raw_path, "wb");
        if (rf) {
            fwrite(pcm, sizeof(float), (size_t)n_samples, rf);
            fclose(rf);
        }
    }

    double audio_sec = (double)n_samples / (double)info.sample_rate;
    double synth_sec = t3 - t2;
    double rtf = (audio_sec > 0.0) ? (synth_sec / audio_sec) : 0.0;
    printf("[vtts] simd=%s | load=%.2f ms | synth=%.2f ms | audio=%.2f s (%d samples @ %u Hz) | RTF=%.4f (%.1fx realtime)\n",
           vtts_active_simd_name(),
           (t1 - t0) * 1000.0,
           synth_sec * 1000.0,
           audio_sec,
           n_samples,
           info.sample_rate,
           rtf,
           (rtf > 0.0) ? (1.0 / rtf) : 0.0);

    free(pcm);
    vtts_free(model);
    return 0;
}
