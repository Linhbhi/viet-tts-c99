/*
 * WebAssembly (Emscripten / wasm32) glue for VietTTS-C99.
 * Zero external dependencies — loads .vtts directly from an ArrayBuffer in browser memory.
 */
#include "../csrc/vtts.h"

#include <stdint.h>
#include <stdlib.h>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define VTTS_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define VTTS_EXPORT
#endif

static VttsModel *g_model = NULL;
static uint8_t   *g_model_buf = NULL;
static float     *g_last_pcm = NULL;
static int        g_last_samples = 0;

VTTS_EXPORT uint8_t *vtts_wasm_alloc(size_t n_bytes) {
    return (uint8_t *)malloc(n_bytes);
}

VTTS_EXPORT void vtts_wasm_free(void *ptr) {
    free(ptr);
}

VTTS_EXPORT int vtts_wasm_init(uint8_t *buf, size_t size) {
    if (g_model) { vtts_free(g_model); g_model = NULL; }
    if (g_model_buf) { free(g_model_buf); g_model_buf = NULL; }
    g_model_buf = buf;
    g_model = vtts_load_buffer(g_model_buf, size);
    if (!g_model) {
        free(g_model_buf);
        g_model_buf = NULL;
        return -1;
    }
    return 0;
}

VTTS_EXPORT void vtts_wasm_set_speaker(int speaker_id) {
    if (g_model) {
        vtts_set_speaker(g_model, speaker_id);
    }
}

VTTS_EXPORT int vtts_wasm_sample_rate(void) {
    if (!g_model) return 0;
    return (int)vtts_get_info(g_model).sample_rate;
}

VTTS_EXPORT int vtts_wasm_synthesize(const char *utf8_text, float speed) {
    if (!g_model) return -1;
    if (g_last_pcm) { free(g_last_pcm); g_last_pcm = NULL; g_last_samples = 0; }
    int rc = vtts_synthesize_text(g_model, utf8_text, speed, &g_last_pcm, &g_last_samples);
    return (rc == 0) ? g_last_samples : -1;
}

VTTS_EXPORT const float *vtts_wasm_pcm_ptr(void) {
    return g_last_pcm;
}
