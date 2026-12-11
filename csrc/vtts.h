#ifndef VTTS_H
#define VTTS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VttsModel VttsModel;

typedef struct {
    uint32_t sample_rate;
    uint32_t n_fft;
    uint32_t hop_length;
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t d_ff;
    uint32_t n_enc_blocks;
    uint32_t n_dec_blocks;
    uint32_t quant_type;
} VttsInfo;

/** Load a .vtts binary file via mmap (POSIX) or fread fallback. */
VttsModel *vtts_load_file(const char *path);

/** Load a .vtts model directly from an in-memory buffer (zero-copy, ideal for WASM). */
VttsModel *vtts_load_buffer(const uint8_t *data, size_t size);

/** Free all resources associated with the model. */
void vtts_free(VttsModel *model);

/** Inspect loaded model metadata. */
VttsInfo vtts_get_info(const VttsModel *model);

/**
 * Note on concurrency: setters (vtts_set_speaker, vtts_set_flow)
 * mutate the VttsModel handle and must not race with synthesis on the same handle.
 * Parallel kernel execution inside synthesis is serialized safely across threads.
 */

/**
 * Configure natural Vietnamese punctuation pauses and pause scaling (enabled by default).
 * space_scale scales tiered punctuation pauses (negative value leaves the scale unchanged).
 */
void vtts_set_flow(VttsModel *model, int enable, float space_scale);

/** Select speaker ID for multi-speaker models (v8: 0=Ngoc Lan, 1=Minh Anh, 2=Quang Huy, 3=Thu Ha, 4=Yen Nhi). */
void vtts_set_speaker(VttsModel *model, int speaker_id);

/** Synthesize PCM float32 audio ([-1, 1]) from pre-tokenized phoneme IDs. Caller frees *out_pcm. */
int vtts_synthesize_ids(const VttsModel *model,
                        const int32_t *token_ids,
                        int n_tokens,
                        float speed,
                        float **out_pcm,
                        int *out_samples);

/** Synthesize PCM float32 audio directly from a UTF-8 Vietnamese string. Caller frees *out_pcm. */
int vtts_synthesize_text(const VttsModel *model,
                         const char *utf8_text,
                         float speed,
                         float **out_pcm,
                         int *out_samples);

/** Write float32 PCM audio to a standard 16-bit mono WAV file. */
int vtts_write_wav(const char *path, const float *pcm, int n_samples, int sample_rate);

/** Apply raised-cosine fade-in and fade-out (e.g. 8.0 ms) to a PCM buffer in-place. */
void vtts_apply_fade(float *pcm, int n_samples, int sample_rate, float fade_ms);

#ifdef __cplusplus
}
#endif

#endif /* VTTS_H */
