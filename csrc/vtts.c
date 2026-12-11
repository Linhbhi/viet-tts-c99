/*
 * VietTTS-C99 v8/v9 Pure C99 Inference Engine
 * Zero external dependencies beyond libc & libm (plus optional POSIX pthreads).
 *
 * Pipeline:
 *   UTF-8 Vietnamese -> Rounded-Nucleus Phonemic G2P ->
 *   Dual-Rate Acoustic ConvNeXt (+ v9 Token Self-Attention) + Duration Head ->
 *   MB-iSTFTNet + BigVGAN Snake (+ v9 Harmonic NSF) + 62-tap PQMF ->
 *   22.05 kHz Studio PCM WAV
 */
#define _POSIX_C_SOURCE 200809L

#include "g2p_vi.h"
#include "ops.h"
#include "vtts.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(VTTS_NO_MMAP) && (defined(__unix__) || defined(__APPLE__))
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define VTTS_HAVE_MMAP 1
#else
#define VTTS_HAVE_MMAP 0
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifndef VTTS_MIN_PHONEME_FRAMES
#define VTTS_MIN_PHONEME_FRAMES 2
#endif

#ifndef VTTS_DEFAULT_FADE_MS
#define VTTS_DEFAULT_FADE_MS 8.0f
#endif

#define VTTS_DTYPE_FP32       0u
#define VTTS_DTYPE_INT8_PERCH 1u
#define VTTS_DTYPE_INT4_G32   2u

typedef struct {
    const void *data;
    const float *scales;
    const uint16_t *scales_f16;
    uint32_t dtype;
    uint32_t ndims;
    uint32_t shape[3];
} TensorView;

typedef struct {
    TensorView dw_w, dw_b, ln_g, ln_b;
    TensorView p1_w, p1_b, p2_w, p2_b;
    TensorView gm;
} ConvNeXtWeights;

typedef struct {
    TensorView dw_w, dw_b, ln_g, ln_b, pw_w, pw_b;
} DurBlockWeights;

typedef struct {
    TensorView n1_g, n1_b;
    TensorView qkv_w, qkv_b, o_w, o_b;
    TensorView n2_g, n2_b;
    TensorView f1_w, f1_b, f2_w, f2_b;
} TokAttnWeights;

struct VttsModel {
    const uint8_t *buf;
    size_t buf_size;
    int is_mmap;
    int owns_buf;

    uint32_t version, quant_type;
    uint32_t sample_rate, hop_length, n_vocab;
    uint32_t inter_ch, hidden_ch, n_heads;
    uint32_t up_init_ch;
    uint32_t ups[3];
    uint32_t subbands, istft_n_fft, istft_hop, pqmf_taps;
    uint32_t n_speakers, tok_layers, tok_attn_layers, frm_layers;
    int speaker_id;
    float length_scale;
    int natural_flow;
    float pause_scale;

    /* v8/v9 Dual-Rate Acoustic ConvNeXt (+ v9 Token Self-Attention) + Duration Head */
    TensorView v8_emb_w, v8_spk_w;
    ConvNeXtWeights v8_tk[6];
    TokAttnWeights v9_ta[4];
    DurBlockWeights v8_du[2];
    TensorView v8_du_out_w, v8_du_out_b;
    TensorView v8_ph_w, v8_ph_b;
    ConvNeXtWeights v8_fr[8];
    TensorView v8_ln_g, v8_ln_b, v8_out_w, v8_out_b;

    /* Generator (v8 MB-iSTFTNet + Snake, v9 Harmonic NSF + Snake) */
    TensorView dc_pre_w, dc_pre_b, dc_spk_w;
    TensorView dc_sh_w, dc_sh_b, dc_s0_w, dc_s0_b, dc_s1_w, dc_s1_b;
    TensorView dc_ua[2];
    TensorView dc_up_w[2], dc_up_b[2];
    TensorView dc_ra[6][2];
    TensorView dc_rb_w[6][2], dc_rb_b[6][2];
    TensorView dc_pa;
    TensorView dc_post_w, dc_post_b;
    TensorView dc_pqmf_g;
};

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t read_u64_le(const uint8_t *p) {
    return (uint64_t)read_u32_le(p) | ((uint64_t)read_u32_le(p + 4) << 32);
}

static float read_f32_le(const uint8_t *p) {
    uint32_t u = read_u32_le(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

typedef struct {
    char name[28];
    TensorView view;
} DirEntry;

static int find_tensor(const DirEntry *dir, uint32_t n_tensors, const char *name,
                       uint32_t exp_ndims, uint32_t s0, uint32_t s1, TensorView *out) {
    for (uint32_t i = 0; i < n_tensors; i++) {
        if (strcmp(dir[i].name, name) == 0) {
            const TensorView *v = &dir[i].view;
            if (v->ndims != exp_ndims || v->shape[0] != s0) return -1;
            if (exp_ndims >= 2 && v->shape[1] != s1) return -1;
            *out = *v;
            return 0;
        }
    }
    return -1;
}

static int parse_and_bind(VttsModel *m) {
    if (m->buf_size < 64u) return -1;
    if (memcmp(m->buf, "VTTS", 4) != 0) return -1;

    m->version     = read_u32_le(m->buf + 4);
    m->quant_type  = read_u32_le(m->buf + 8);
    m->sample_rate = read_u32_le(m->buf + 12);
    m->hop_length  = read_u32_le(m->buf + 16);
    m->n_vocab     = read_u32_le(m->buf + 20);
    uint32_t u5    = read_u32_le(m->buf + 24);
    uint32_t u6    = read_u32_le(m->buf + 28);
    uint32_t u7    = read_u32_le(m->buf + 32);
    uint32_t u8    = read_u32_le(m->buf + 36);
    uint32_t n_tensors = read_u32_le(m->buf + 40);
    uint32_t u10       = read_u32_le(m->buf + 44);
    m->length_scale  = read_f32_le(m->buf + 56);
    m->natural_flow  = 1;
    m->pause_scale   = 1.0f;

    m->inter_ch      = u5 & 0xFFFFu;
    m->hidden_ch     = (u5 >> 16) & 0xFFFFu;
    m->up_init_ch    = u7 & 0xFFFFu;
    m->ups[0]        = u8 & 0xFFu;
    m->ups[1]        = (u8 >> 8) & 0xFFu;
    m->ups[2]        = (u8 >> 16) & 0xFFu;
    m->subbands      = u10 & 0xFFu;
    m->istft_n_fft   = (u10 >> 8) & 0xFFu;
    m->istft_hop     = (u10 >> 16) & 0xFFu;
    m->pqmf_taps     = (u10 >> 24) & 0xFFu;

    if (m->version != 8u && m->version != 9u) return -1;
    if (m->sample_rate == 0 || m->hop_length == 0 || m->n_vocab != 256u) return -1;
    m->n_speakers = u6 & 0xFFFFu;
    m->tok_layers = (u6 >> 16) & 0xFFu;
    m->frm_layers = (u6 >> 24) & 0xFFu;
    m->tok_attn_layers = (m->version == 9u) ? ((u7 >> 16) & 0xFFu) : 0u;
    m->n_heads         = (m->version == 9u) ? ((u7 >> 24) & 0xFFu) : 1u;
    if (m->version == 8u && m->inter_ch != 192u) return -1;
    if (m->version == 9u && m->inter_ch != 80u) return -1;
    if (m->hidden_ch < 32u || m->hidden_ch > 256u) return -1;
    if (m->n_speakers == 0u || m->n_speakers > 64u) return -1;
    if (m->tok_layers == 0u || m->tok_layers > 6u || m->frm_layers == 0u || m->frm_layers > 8u) return -1;
    if (m->tok_attn_layers > 4u) return -1;
    if (m->tok_attn_layers > 0u && (m->n_heads == 0u || (m->hidden_ch % m->n_heads) != 0u)) return -1;
    if (m->up_init_ch < 64u || m->up_init_ch > 256u || (m->up_init_ch % 4u) != 0u) return -1;
    if (m->ups[0] != 4u || m->ups[1] != 4u || m->ups[2] != 0u) return -1;
    if (m->subbands != 4u || m->istft_n_fft != 16u || m->istft_hop != 4u || m->pqmf_taps != 62u) return -1;
    if (n_tensors == 0 || n_tensors > 2048u) return -1;

    size_t dir_bytes = (size_t)n_tensors * 64u;
    if (64u + dir_bytes > m->buf_size) return -1;

    DirEntry *dir = (DirEntry *)calloc(n_tensors, sizeof(DirEntry));
    if (!dir) return -1;

    for (uint32_t i = 0; i < n_tensors; i++) {
        const uint8_t *e = m->buf + 64u + (size_t)i * 64u;
        memcpy(dir[i].name, e, 27);
        dir[i].name[27] = '\0';

        uint32_t dtype    = read_u32_le(e + 28);
        uint32_t ndims    = read_u32_le(e + 32);
        uint32_t s0       = read_u32_le(e + 36);
        uint32_t s1       = read_u32_le(e + 40);
        uint32_t s2       = read_u32_le(e + 44);
        uint64_t data_off = read_u64_le(e + 48);
        uint64_t sc_off   = read_u64_le(e + 56);

        if (ndims < 1 || ndims > 3 || s0 == 0 || s1 == 0 || s2 == 0) { free(dir); return -1; }
        uint64_t count = (uint64_t)s0 * (uint64_t)s1 * (uint64_t)s2;
        if (count > ((uint64_t)1u << 28)) { free(dir); return -1; }

        if (dtype == VTTS_DTYPE_FP32) {
            uint64_t nbytes = count * 4u;
            if (data_off < 64u + dir_bytes || (data_off & 3u) != 0u ||
                data_off > m->buf_size || nbytes > m->buf_size - data_off) {
                free(dir);
                return -1;
            }
            dir[i].view.data = m->buf + data_off;
            dir[i].view.scales = NULL;
            dir[i].view.scales_f16 = NULL;
        } else if (dtype == VTTS_DTYPE_INT8_PERCH) {
            uint64_t nbytes = count;
            uint64_t sbytes = (uint64_t)s0 * 4u;
            if (ndims != 2 || data_off < 64u + dir_bytes || sc_off < 64u + dir_bytes ||
                (sc_off & 3u) != 0u || data_off > m->buf_size || nbytes > m->buf_size - data_off ||
                sc_off > m->buf_size || sbytes > m->buf_size - sc_off) {
                free(dir);
                return -1;
            }
            dir[i].view.data = m->buf + data_off;
            dir[i].view.scales = (const float *)(m->buf + sc_off);
            dir[i].view.scales_f16 = NULL;
        } else if (dtype == VTTS_DTYPE_INT4_G32) {
            if (ndims != 2 || (s1 % 32u) != 0u) { free(dir); return -1; }
            uint64_t nbytes = (uint64_t)s0 * (uint64_t)(s1 / 2u);
            uint64_t sbytes = (uint64_t)s0 * (uint64_t)(s1 / 32u) * 2u;
            if (data_off < 64u + dir_bytes || sc_off < 64u + dir_bytes ||
                (sc_off & 1u) != 0u || data_off > m->buf_size || nbytes > m->buf_size - data_off ||
                sc_off > m->buf_size || sbytes > m->buf_size - sc_off) {
                free(dir);
                return -1;
            }
            dir[i].view.data = m->buf + data_off;
            dir[i].view.scales = NULL;
            dir[i].view.scales_f16 = (const uint16_t *)(m->buf + sc_off);
        } else {
            free(dir);
            return -1;
        }
        dir[i].view.dtype = dtype;
        dir[i].view.ndims = ndims;
        dir[i].view.shape[0] = s0;
        dir[i].view.shape[1] = s1;
        dir[i].view.shape[2] = s2;
    }

    char nm[32];
#define BIND(dst, name_str, nd, d0, d1) \
    do { if (find_tensor(dir, n_tensors, (name_str), (nd), (d0), (d1), &(dst)) != 0) { free(dir); return -1; } } while (0)

    const uint32_t Da = m->hidden_ch;
    const uint32_t ZC = m->inter_ch; /* 192 (v8) or 80 (v9 mel) */
    const uint32_t OUTC = (m->version == 9u) ? (ZC + 2u) : ZC;
    const uint32_t DC0 = m->up_init_ch;
    const uint32_t DC1 = DC0 / 2u;
    const uint32_t DC2 = DC0 / 4u;
    BIND(m->v8_emb_w, "ac.emb.w", 2, 256, Da);
    BIND(m->v8_spk_w, "ac.spk.w", 2, m->n_speakers, Da);
    for (uint32_t i = 0; i < m->tok_layers; i++) {
        snprintf(nm, sizeof(nm), "tk.%u.dw.w", i); BIND(m->v8_tk[i].dw_w, nm, 2, Da, 5);
        snprintf(nm, sizeof(nm), "tk.%u.dw.b", i); BIND(m->v8_tk[i].dw_b, nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "tk.%u.ln.g", i); BIND(m->v8_tk[i].ln_g, nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "tk.%u.ln.b", i); BIND(m->v8_tk[i].ln_b, nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "tk.%u.p1.w", i); BIND(m->v8_tk[i].p1_w, nm, 2, 2u * Da, Da);
        snprintf(nm, sizeof(nm), "tk.%u.p1.b", i); BIND(m->v8_tk[i].p1_b, nm, 1, 2u * Da, 1);
        snprintf(nm, sizeof(nm), "tk.%u.p2.w", i); BIND(m->v8_tk[i].p2_w, nm, 2, Da, 2u * Da);
        snprintf(nm, sizeof(nm), "tk.%u.p2.b", i); BIND(m->v8_tk[i].p2_b, nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "tk.%u.gm",   i); BIND(m->v8_tk[i].gm,   nm, 1, Da, 1);
    }
    for (uint32_t i = 0; i < m->tok_attn_layers; i++) {
        snprintf(nm, sizeof(nm), "ta.%u.n1.g",  i); BIND(m->v9_ta[i].n1_g,  nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "ta.%u.n1.b",  i); BIND(m->v9_ta[i].n1_b,  nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "ta.%u.qkv.w", i); BIND(m->v9_ta[i].qkv_w, nm, 2, 3u * Da, Da);
        snprintf(nm, sizeof(nm), "ta.%u.qkv.b", i); BIND(m->v9_ta[i].qkv_b, nm, 1, 3u * Da, 1);
        snprintf(nm, sizeof(nm), "ta.%u.o.w",   i); BIND(m->v9_ta[i].o_w,   nm, 2, Da, Da);
        snprintf(nm, sizeof(nm), "ta.%u.o.b",   i); BIND(m->v9_ta[i].o_b,   nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "ta.%u.n2.g",  i); BIND(m->v9_ta[i].n2_g,  nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "ta.%u.n2.b",  i); BIND(m->v9_ta[i].n2_b,  nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "ta.%u.f1.w",  i); BIND(m->v9_ta[i].f1_w,  nm, 2, 2u * Da, Da);
        snprintf(nm, sizeof(nm), "ta.%u.f1.b",  i); BIND(m->v9_ta[i].f1_b,  nm, 1, 2u * Da, 1);
        snprintf(nm, sizeof(nm), "ta.%u.f2.w",  i); BIND(m->v9_ta[i].f2_w,  nm, 2, Da, 2u * Da);
        snprintf(nm, sizeof(nm), "ta.%u.f2.b",  i); BIND(m->v9_ta[i].f2_b,  nm, 1, Da, 1);
    }
    for (int i = 0; i < 2; i++) {
        snprintf(nm, sizeof(nm), "du.%d.dw.w", i); BIND(m->v8_du[i].dw_w, nm, 2, Da, 3);
        snprintf(nm, sizeof(nm), "du.%d.dw.b", i); BIND(m->v8_du[i].dw_b, nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "du.%d.ln.g", i); BIND(m->v8_du[i].ln_g, nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "du.%d.ln.b", i); BIND(m->v8_du[i].ln_b, nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "du.%d.pw.w", i); BIND(m->v8_du[i].pw_w, nm, 2, Da, Da);
        snprintf(nm, sizeof(nm), "du.%d.pw.b", i); BIND(m->v8_du[i].pw_b, nm, 1, Da, 1);
    }
    BIND(m->v8_du_out_w, "du.out.w", 2, 1, Da);
    BIND(m->v8_du_out_b, "du.out.b", 1, 1, 1);
    BIND(m->v8_ph_w,     "ac.ph.w",  2, Da, 4);
    BIND(m->v8_ph_b,     "ac.ph.b",  1, Da, 1);
    for (uint32_t i = 0; i < m->frm_layers; i++) {
        snprintf(nm, sizeof(nm), "fr.%u.dw.w", i); BIND(m->v8_fr[i].dw_w, nm, 2, Da, 7);
        snprintf(nm, sizeof(nm), "fr.%u.dw.b", i); BIND(m->v8_fr[i].dw_b, nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "fr.%u.ln.g", i); BIND(m->v8_fr[i].ln_g, nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "fr.%u.ln.b", i); BIND(m->v8_fr[i].ln_b, nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "fr.%u.p1.w", i); BIND(m->v8_fr[i].p1_w, nm, 2, 2u * Da, Da);
        snprintf(nm, sizeof(nm), "fr.%u.p1.b", i); BIND(m->v8_fr[i].p1_b, nm, 1, 2u * Da, 1);
        snprintf(nm, sizeof(nm), "fr.%u.p2.w", i); BIND(m->v8_fr[i].p2_w, nm, 2, Da, 2u * Da);
        snprintf(nm, sizeof(nm), "fr.%u.p2.b", i); BIND(m->v8_fr[i].p2_b, nm, 1, Da, 1);
        snprintf(nm, sizeof(nm), "fr.%u.gm",   i); BIND(m->v8_fr[i].gm,   nm, 1, Da, 1);
    }
    BIND(m->v8_ln_g,  "ac.ln.g",  1, Da, 1);
    BIND(m->v8_ln_b,  "ac.ln.b",  1, Da, 1);
    BIND(m->v8_out_w, "ac.out.w", 2, OUTC, Da);
    BIND(m->v8_out_b, "ac.out.b", 1, OUTC, 1);

    BIND(m->dc_pre_w, "dc.pre.w", 2, DC0, ZC * 7u);
    BIND(m->dc_pre_b, "dc.pre.b", 1, DC0, 1);
    BIND(m->dc_spk_w, "dc.spk.w", 2, m->n_speakers, DC0);
    if (m->version == 9u) {
        BIND(m->dc_sh_w, "dc.sh.w", 2, 1, 8);
        BIND(m->dc_sh_b, "dc.sh.b", 1, 1, 1);
        BIND(m->dc_s0_w, "dc.s0.w", 2, DC1, 2u * 32u);
        BIND(m->dc_s0_b, "dc.s0.b", 1, DC1, 1);
        BIND(m->dc_s1_w, "dc.s1.w", 2, DC2, 2u * 8u);
        BIND(m->dc_s1_b, "dc.s1.b", 1, DC2, 1);
    }
    static const uint32_t k_rb_k8[3] = {3, 5, 7};
    uint32_t up_ic8[2] = {DC0, DC1};
    uint32_t up_oc8[2] = {DC1, DC2};
    for (int u = 0; u < 2; u++) {
        snprintf(nm, sizeof(nm), "dc.ua.%d", u);   BIND(m->dc_ua[u],   nm, 1, up_ic8[u], 1);
        snprintf(nm, sizeof(nm), "dc.up.%d.w", u); BIND(m->dc_up_w[u], nm, 2, 8u * up_oc8[u], up_ic8[u]);
        snprintf(nm, sizeof(nm), "dc.up.%d.b", u); BIND(m->dc_up_b[u], nm, 1, up_oc8[u], 1);
        for (int j = 0; j < 3; j++) {
            int r = u * 3 + j;
            for (int c = 0; c < 2; c++) {
                snprintf(nm, sizeof(nm), "dc.ra.%d.%d", r, c);   BIND(m->dc_ra[r][c],   nm, 1, up_oc8[u], 1);
                snprintf(nm, sizeof(nm), "dc.rb.%d.%d.w", r, c); BIND(m->dc_rb_w[r][c], nm, 2, up_oc8[u], k_rb_k8[j] * up_oc8[u]);
                snprintf(nm, sizeof(nm), "dc.rb.%d.%d.b", r, c); BIND(m->dc_rb_b[r][c], nm, 1, up_oc8[u], 1);
            }
        }
    }
    uint32_t post_oc = m->subbands * (m->istft_n_fft + 2u);
    BIND(m->dc_pa,     "dc.pa",     1, DC2, 1);
    BIND(m->dc_post_w, "dc.post.w", 2, post_oc, DC2 * 7u);
    BIND(m->dc_post_b, "dc.post.b", 1, post_oc, 1);
    BIND(m->dc_pqmf_g, "dc.pqmf.g", 2, m->subbands, m->pqmf_taps + 1u);

#undef BIND

    free(dir);
    return 0;
}

VttsModel *vtts_load_buffer(const uint8_t *data, size_t size) {
    if (!data || size < 64u) return NULL;
    VttsModel *m = (VttsModel *)calloc(1, sizeof(VttsModel));
    if (!m) return NULL;
    m->buf = data;
    m->buf_size = size;
    if (parse_and_bind(m) != 0) { vtts_free(m); return NULL; }
    return m;
}

VttsModel *vtts_load_file(const char *path) {
    if (!path) return NULL;
    VttsModel *m = (VttsModel *)calloc(1, sizeof(VttsModel));
    if (!m) return NULL;
#if VTTS_HAVE_MMAP
    int fd = open(path, O_RDONLY);
    if (fd < 0) { free(m); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) { close(fd); free(m); return NULL; }
    void *mapped = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) { free(m); return NULL; }
    m->buf = (const uint8_t *)mapped;
    m->buf_size = (size_t)st.st_size;
    m->is_mmap = 1;
#else
    FILE *fp = fopen(path, "rb");
    if (!fp) { free(m); return NULL; }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); free(m); return NULL; }
    long sz = ftell(fp);
    if (sz < 64) { fclose(fp); free(m); return NULL; }
    rewind(fp);
    uint8_t *mem = (uint8_t *)malloc((size_t)sz);
    if (!mem) { fclose(fp); free(m); return NULL; }
    if (fread(mem, 1, (size_t)sz, fp) != (size_t)sz) { free(mem); fclose(fp); free(m); return NULL; }
    fclose(fp);
    m->buf = mem;
    m->buf_size = (size_t)sz;
    m->owns_buf = 1;
#endif
    if (parse_and_bind(m) != 0) { vtts_free(m); return NULL; }
    return m;
}

void vtts_free(VttsModel *m) {
    if (!m) return;
#if VTTS_HAVE_MMAP
    if (m->is_mmap && m->buf) munmap((void *)m->buf, m->buf_size);
#endif
    if (m->owns_buf && m->buf) free((void *)m->buf);
    free(m);
}

VttsInfo vtts_get_info(const VttsModel *m) {
    VttsInfo info;
    memset(&info, 0, sizeof(info));
    if (!m) return info;
    info.sample_rate  = m->sample_rate;
    info.n_fft        = m->istft_n_fft;
    info.hop_length   = m->hop_length;
    info.vocab_size   = m->n_vocab;
    info.d_model      = m->hidden_ch;
    info.d_ff         = m->hidden_ch * 2u;
    info.n_enc_blocks = m->tok_layers;
    info.n_dec_blocks = m->frm_layers;
    info.quant_type   = m->quant_type;
    return info;
}

void vtts_set_flow(VttsModel *m, int enable, float space_scale) {
    if (!m) return;
    m->natural_flow = enable ? 1 : 0;
    if (space_scale >= 0.0f) {
        float clamped = (space_scale > 4.0f) ? 4.0f : space_scale;
        m->pause_scale = clamped;
    }
}

void vtts_set_speaker(VttsModel *m, int speaker_id) {
    if (!m) return;
    if (speaker_id < 0) speaker_id = 0;
    if (m->n_speakers > 0u && (uint32_t)speaker_id >= m->n_speakers) {
        speaker_id = (int)m->n_speakers - 1;
    }
    m->speaker_id = speaker_id;
}

static int is_speech_token(int32_t tid) {
    return tid != VTTS_TOK_PAD &&
           tid != VTTS_TOK_BOS &&
           tid != VTTS_TOK_EOS &&
           tid != VTTS_TOK_SP &&
           tid != VTTS_TOK_COMMA &&
           tid != VTTS_TOK_PERIOD;
}

void vtts_apply_fade(float *pcm, int n_samples, int sample_rate, float fade_ms) {
    if (!pcm || n_samples <= 1 || sample_rate <= 0 || fade_ms <= 0.0f) return;
    int fade_len = (int)floorf((float)sample_rate * fade_ms * 0.001f + 0.5f);
    if (fade_len > n_samples / 2) fade_len = n_samples / 2;
    if (fade_len <= 0) return;

    const float pi_over_n = (float)M_PI / (float)fade_len;
    for (int i = 0; i < fade_len; i++) {
        float gain = 0.5f * (1.0f - cosf(pi_over_n * (float)i));
        pcm[i] *= gain;
        pcm[n_samples - 1 - i] *= gain;
    }
}

/* ---- Inference Primitives ---- */

static void run_linear_tv(const float *x, const TensorView *w, const TensorView *b,
                          float *out, int T, int in_dim, int out_dim) {
    const float *bias = b ? (const float *)b->data : NULL;
    if (w->dtype == VTTS_DTYPE_INT8_PERCH) {
        vtts_linear_q8(x, (const int8_t *)w->data, w->scales, bias, out, T, in_dim, out_dim);
    } else if (w->dtype == VTTS_DTYPE_INT4_G32) {
        vtts_linear_q4(x, (const uint8_t *)w->data, w->scales_f16, bias, out, T, in_dim, out_dim);
    } else {
        vtts_linear_fp32(x, (const float *)w->data, bias, out, T, in_dim, out_dim);
    }
}

/* Cache-friendly chunked im2col Conv1D (uses L1-fused parallel path for Q8/Q4/FP32) */
static void run_conv1d_chunked(const float *x, const TensorView *w, const TensorView *b,
                               float *out, int T, int in_c, int out_c, int k, int dilation,
                               float *col_buf, int max_chunk) {
    const float *bias = b ? (const float *)b->data : NULL;
    if (w->dtype == VTTS_DTYPE_INT8_PERCH) {
        vtts_conv1d_fused_q8(x, (const int8_t *)w->data, w->scales, bias, out, T, in_c, out_c, k, dilation, 0.0f, 0);
        return;
    }
    if (w->dtype == VTTS_DTYPE_INT4_G32) {
        vtts_conv1d_fused_q4(x, (const uint8_t *)w->data, w->scales_f16, bias, out, T, in_c, out_c, k, dilation, 0.0f, 0);
        return;
    }
    if (w->dtype == VTTS_DTYPE_FP32) {
        vtts_conv1d_fp32(x, (const float *)w->data, bias, out, T, in_c, out_c, k, dilation);
        return;
    }
    const int pad = (k / 2) * dilation;
    const size_t row_bytes = (size_t)in_c * sizeof(float);
    for (int t0 = 0; t0 < T; t0 += max_chunk) {
        int chunk = T - t0;
        if (chunk > max_chunk) chunk = max_chunk;
        for (int ti = 0; ti < chunk; ti++) {
            int t = t0 + ti;
            float *dst = col_buf + (size_t)ti * (size_t)(k * in_c);
            for (int ki = 0; ki < k; ki++) {
                int src_t = t + ki * dilation - pad;
                if (src_t >= 0 && src_t < T) {
                    memcpy(dst + (size_t)ki * (size_t)in_c, x + (size_t)src_t * (size_t)in_c, row_bytes);
                } else {
                    memset(dst + (size_t)ki * (size_t)in_c, 0, row_bytes);
                }
            }
        }
        run_linear_tv(col_buf, w, b, out + (size_t)t0 * (size_t)out_c, chunk, k * in_c, out_c);
    }
}

/* Cache-friendly chunked ConvTranspose1D (stride=u, k=2u, pad=u/2) via scatter-GEMM */
static void run_convt1d_chunked(const float *x, const TensorView *w, const TensorView *b,
                                float *out, int T_in, int in_c, int out_c, int stride, int k,
                                float *col_buf, int max_chunk) {
    const int pad = (k - stride) / 2;
    const int T_out = (T_in - 1) * stride - 2 * pad + k;
    const float *bias = (const float *)b->data;
    for (int t = 0; t < T_out; t++) {
        memcpy(out + (size_t)t * (size_t)out_c, bias, (size_t)out_c * sizeof(float));
    }
    for (int t0 = 0; t0 < T_in; t0 += max_chunk) {
        int chunk = T_in - t0;
        if (chunk > max_chunk) chunk = max_chunk;
        run_linear_tv(x + (size_t)t0 * (size_t)in_c, w, NULL, col_buf, chunk, in_c, k * out_c);
        for (int ti = 0; ti < chunk; ti++) {
            int t = t0 + ti;
            const float *src_frame = col_buf + (size_t)ti * (size_t)(k * out_c);
            for (int ki = 0; ki < k; ki++) {
                int pos = t * stride + ki - pad;
                if (pos >= 0 && pos < T_out) {
                    float *dst = out + (size_t)pos * (size_t)out_c;
                    const float *src = src_frame + (size_t)ki * (size_t)out_c;
                    for (int o = 0; o < out_c; o++) dst[o] += src[o];
                }
            }
        }
    }
}

static void gelu_exact_inplace(float *x, size_t n) {
    const float inv_sqrt2 = 0.7071067811865475f;
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
    }
}

/* ---- 4. Small-Frame iSTFT (n_fft=16, hop=4) + Polyphase 4-Band PQMF Synthesis ---- */
typedef struct {
    const float *post;
    int F;
    int subbands;
    int n_fft;
    int hop;
    int n_bins;
    int ch_stride;
    int sub_len;
    int full_len;
    int pad_stft;
    const float (*cos_t)[17];
    const float (*sin_t)[17];
    const float *env;
    float *ola_all;
    float *sub_wavs;
} IstftSubbandCtx;

static void istft_subband_range(int b0, int b1, void *vctx) {
    const IstftSubbandCtx *ctx = (const IstftSubbandCtx *)vctx;
    const int F = ctx->F;
    const int n_fft = ctx->n_fft;
    const int hop = ctx->hop;
    const int n_bins = ctx->n_bins;
    const int row_stride = ctx->subbands * ctx->ch_stride;
    const int sub_len = ctx->sub_len;
    const int full_len = ctx->full_len;
    const int pad_stft = ctx->pad_stft;
    const float *env = ctx->env;

    for (int b = b0; b < b1; b++) {
        float *ola = ctx->ola_all + (size_t)b * (size_t)full_len;
        memset(ola, 0, (size_t)full_len * sizeof(float));
        int base_c = b * ctx->ch_stride;
        for (int t = 0; t < F; t++) {
            const float *row = ctx->post + (size_t)t * (size_t)row_stride + (size_t)base_c;
            float re[17], im[17];
            for (int k = 0; k < n_bins; k++) {
                float xm = row[k];
                if (xm < -10.0f) xm = -10.0f;
                if (xm >   6.0f) xm =   6.0f;
                float mag = expf(xm);
                float phs = (float)M_PI * sinf(row[n_bins + k]);
                re[k] = mag * cosf(phs);
                im[k] = mag * sinf(phs);
            }
            float *ola_t = ola + (size_t)(t * hop);
            for (int n = 0; n < n_fft; n++) {
                float acc = 0.0f;
                for (int k = 0; k < n_bins; k++) {
                    acc += ctx->cos_t[n][k] * re[k] - ctx->sin_t[n][k] * im[k];
                }
                ola_t[n] += acc;
            }
        }
        float *dst = ctx->sub_wavs + (size_t)b * (size_t)sub_len;
        for (int i = 0; i < sub_len; i++) {
            float e = env[pad_stft + i];
            dst[i] = ola[pad_stft + i] / (e > 1e-8f ? e : 1e-8f);
        }
    }
}

typedef struct {
    const float *sub_wavs;
    int sub_len;
    float coef[4][4][16];
    float *pcm_out;
} Pqmf4Ctx;

static inline float clamp_pcm(float v) {
    if (v >  1.0f) return  1.0f;
    if (v < -1.0f) return -1.0f;
    return v;
}

static void pqmf4_range(int q0, int q1, void *vctx) {
    const Pqmf4Ctx *ctx = (const Pqmf4Ctx *)vctx;
    const int sub_len = ctx->sub_len;
    const float *sb0 = ctx->sub_wavs + (size_t)0 * (size_t)sub_len;
    const float *sb1 = ctx->sub_wavs + (size_t)1 * (size_t)sub_len;
    const float *sb2 = ctx->sub_wavs + (size_t)2 * (size_t)sub_len;
    const float *sb3 = ctx->sub_wavs + (size_t)3 * (size_t)sub_len;
    float *out = ctx->pcm_out;

    int q = q0;
    int safe_lo = (q0 < 7) ? 7 : q0;
    if (safe_lo > q1) safe_lo = q1;
    for (; q < safe_lo; q++) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int j = 0; j < 16; j++) {
            int idx = q - 7 + j;
            if (idx >= 0 && idx < sub_len) {
                float s0 = sb0[idx], s1 = sb1[idx], s2 = sb2[idx], s3 = sb3[idx];
                a0 += s0 * ctx->coef[0][0][j] + s1 * ctx->coef[0][1][j] + s2 * ctx->coef[0][2][j] + s3 * ctx->coef[0][3][j];
                a1 += s0 * ctx->coef[1][0][j] + s1 * ctx->coef[1][1][j] + s2 * ctx->coef[1][2][j] + s3 * ctx->coef[1][3][j];
                a2 += s0 * ctx->coef[2][0][j] + s1 * ctx->coef[2][1][j] + s2 * ctx->coef[2][2][j] + s3 * ctx->coef[2][3][j];
                a3 += s0 * ctx->coef[3][0][j] + s1 * ctx->coef[3][1][j] + s2 * ctx->coef[3][2][j] + s3 * ctx->coef[3][3][j];
            }
        }
        out[4 * q + 0] = clamp_pcm(a0);
        out[4 * q + 1] = clamp_pcm(a1);
        out[4 * q + 2] = clamp_pcm(a2);
        out[4 * q + 3] = clamp_pcm(a3);
    }

    int safe_hi = sub_len - 8;
    if (safe_hi < safe_lo) safe_hi = safe_lo;
    if (safe_hi > q1) safe_hi = q1;
    for (; q < safe_hi; q++) {
        const float *p0 = sb0 + (q - 7);
        const float *p1 = sb1 + (q - 7);
        const float *p2 = sb2 + (q - 7);
        const float *p3 = sb3 + (q - 7);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int j = 0; j < 16; j++) {
            float s0 = p0[j], s1 = p1[j], s2 = p2[j], s3 = p3[j];
            a0 += s0 * ctx->coef[0][0][j] + s1 * ctx->coef[0][1][j] + s2 * ctx->coef[0][2][j] + s3 * ctx->coef[0][3][j];
            a1 += s0 * ctx->coef[1][0][j] + s1 * ctx->coef[1][1][j] + s2 * ctx->coef[1][2][j] + s3 * ctx->coef[1][3][j];
            a2 += s0 * ctx->coef[2][0][j] + s1 * ctx->coef[2][1][j] + s2 * ctx->coef[2][2][j] + s3 * ctx->coef[2][3][j];
            a3 += s0 * ctx->coef[3][0][j] + s1 * ctx->coef[3][1][j] + s2 * ctx->coef[3][2][j] + s3 * ctx->coef[3][3][j];
        }
        out[4 * q + 0] = clamp_pcm(a0);
        out[4 * q + 1] = clamp_pcm(a1);
        out[4 * q + 2] = clamp_pcm(a2);
        out[4 * q + 3] = clamp_pcm(a3);
    }

    for (; q < q1; q++) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int j = 0; j < 16; j++) {
            int idx = q - 7 + j;
            if (idx >= 0 && idx < sub_len) {
                float s0 = sb0[idx], s1 = sb1[idx], s2 = sb2[idx], s3 = sb3[idx];
                a0 += s0 * ctx->coef[0][0][j] + s1 * ctx->coef[0][1][j] + s2 * ctx->coef[0][2][j] + s3 * ctx->coef[0][3][j];
                a1 += s0 * ctx->coef[1][0][j] + s1 * ctx->coef[1][1][j] + s2 * ctx->coef[1][2][j] + s3 * ctx->coef[1][3][j];
                a2 += s0 * ctx->coef[2][0][j] + s1 * ctx->coef[2][1][j] + s2 * ctx->coef[2][2][j] + s3 * ctx->coef[2][3][j];
                a3 += s0 * ctx->coef[3][0][j] + s1 * ctx->coef[3][1][j] + s2 * ctx->coef[3][2][j] + s3 * ctx->coef[3][3][j];
            }
        }
        out[4 * q + 0] = clamp_pcm(a0);
        out[4 * q + 1] = clamp_pcm(a1);
        out[4 * q + 2] = clamp_pcm(a2);
        out[4 * q + 3] = clamp_pcm(a3);
    }
}

static int run_mb_istft_pqmf_v7(const float *post, int F, const float *pqmf_g,
                                 int subbands, int n_fft, int hop, int pqmf_taps,
                                 float *pcm_out) {
    const int n_bins = n_fft / 2 + 1; /* 9 */
    const int ch_stride = n_fft + 2;  /* 18 */
    const int sub_len = (F - 1) * hop;
    const int full_len = sub_len + n_fft;
    const int pad_stft = n_fft / 2;

    float win[32], win_sq[32];
    float cos_t[32][17], sin_t[32][17];
    for (int n = 0; n < n_fft; n++) {
        win[n] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * (float)n / (float)n_fft);
        win_sq[n] = win[n] * win[n];
        for (int k = 0; k < n_bins; k++) {
            float sc = (k == 0 || k == n_bins - 1) ? (1.0f / (float)n_fft) : (2.0f / (float)n_fft);
            float ang = 2.0f * (float)M_PI * (float)(k * n) / (float)n_fft;
            cos_t[n][k] = sc * cosf(ang) * win[n];
            sin_t[n][k] = sc * sinf(ang) * win[n];
        }
    }

    float *sub_wavs = (float *)malloc((size_t)subbands * (size_t)sub_len * sizeof(float));
    float *ola_all = (float *)malloc((size_t)subbands * (size_t)full_len * sizeof(float));
    float *env = (float *)malloc((size_t)full_len * sizeof(float));
    if (!sub_wavs || !ola_all || !env) {
        free(sub_wavs); free(ola_all); free(env);
        return -1;
    }

    /* Compute window-squared envelope once (identical for all subbands) */
    memset(env, 0, (size_t)full_len * sizeof(float));
    for (int t = 0; t < F; t++) {
        int pos = t * hop;
        for (int n = 0; n < n_fft; n++) env[pos + n] += win_sq[n];
    }

    IstftSubbandCtx ictx = {
        post, F, subbands, n_fft, hop, n_bins, ch_stride, sub_len, full_len, pad_stft,
        cos_t, sin_t, env, ola_all, sub_wavs
    };
    vtts_parallel_for(subbands, (F >= 256) ? 1 : subbands, istft_subband_range, &ictx);

    free(ola_all);
    free(env);

    /* Polyphase 4-band PQMF synthesis (matches F.conv1d / correlate with pqmf_g[k], zero-insert stride=K, scale=K) */
    const int K = subbands;
    const int M1 = pqmf_taps + 1; /* 63 */
    const int pad = pqmf_taps / 2; /* 31 */
    const float fK = (float)K;
    if (K == 4 && pqmf_taps == 62) {
        Pqmf4Ctx pctx;
        pctx.sub_wavs = sub_wavs;
        pctx.sub_len = sub_len;
        pctx.pcm_out = pcm_out;
        for (int r = 0; r < 4; r++) {
            for (int b = 0; b < 4; b++) {
                const float *gk = pqmf_g + (size_t)b * (size_t)M1;
                for (int j = 0; j < 16; j++) {
                    int m = (3 - r) + 4 * j;
                    pctx.coef[r][b][j] = (m < M1) ? (gk[m] * fK) : 0.0f;
                }
            }
        }
        vtts_parallel_for(sub_len, 256, pqmf4_range, &pctx);
        free(sub_wavs);
        return 0;
    }

    const int T_out = sub_len * K;
    for (int t = 0; t < T_out; t++) {
        int rem = (pad - t) % K;
        if (rem < 0) rem += K;
        float acc = 0.0f;
        for (int b = 0; b < K; b++) {
            const float *sb = sub_wavs + (size_t)b * (size_t)sub_len;
            const float *gk = pqmf_g + (size_t)b * (size_t)M1;
            for (int m = rem; m < M1; m += K) {
                int idx = (t - pad + m) / K;
                if (idx >= 0 && idx < sub_len) {
                    acc += sb[idx] * gk[m];
                }
            }
        }
        pcm_out[t] = clamp_pcm(acc * fK);
    }
    free(sub_wavs);
    return 0;
}

/* ---- 4b. BigVGAN Snake Activation & v8 Forward Path (5-Speaker Dual-Rate ConvNeXt + MB-iSTFTNet) ---- */
static void snake_inplace(float *x, int T, int C, const float *alpha) {
    vtts_snake_f32(x, x, T, C, alpha);
}

static void snake_copy(const float *src, float *dst, int T, int C, const float *alpha) {
    vtts_snake_f32(src, dst, T, C, alpha);
}

static void run_convnext_block(float *x, const ConvNeXtWeights *ly, int T, int D, int K,
                               float *buf_d, float *buf_2d) {
    vtts_conv1d_dw_dilated(x, (const float *)ly->dw_w.data, (const float *)ly->dw_b.data, buf_d, T, D, K, 1);
    vtts_layernorm_affine(buf_d, (const float *)ly->ln_g.data, (const float *)ly->ln_b.data, T, D, 1e-5f);
    run_linear_tv(buf_d, &ly->p1_w, &ly->p1_b, buf_2d, T, D, 2 * D);
    gelu_exact_inplace(buf_2d, (size_t)T * (size_t)(2 * D));
    run_linear_tv(buf_2d, &ly->p2_w, &ly->p2_b, buf_d, T, 2 * D, D);
    const float *gm = (const float *)ly->gm.data;
    for (int t = 0; t < T; t++) {
        float *xr = x + (size_t)t * (size_t)D;
        const float *br = buf_d + (size_t)t * (size_t)D;
        for (int d = 0; d < D; d++) xr[d] += br[d] * gm[d];
    }
}

static void add_sinusoidal_pe_v9(float *x, int L, int D) {
    int half = D / 2;
    float c = -logf(10000.0f) / (float)half;
    for (int i = 0; i < L; i++) {
        float *row = x + (size_t)i * (size_t)D;
        for (int k = 0; k < half; k++) {
            float ang = (float)i * expf((float)k * c);
            row[2 * k]     += sinf(ang);
            row[2 * k + 1] += cosf(ang);
        }
    }
}

static int run_tok_attn_block_v9(float *x, const TokAttnWeights *ly, int L, int D, int n_heads,
                                 float *tmp_d, float *tmp_2d) {
    const int hd = D / n_heads;
    const float scale = 1.0f / sqrtf((float)hd);
    float *qkv = (float *)malloc((size_t)L * (size_t)(3 * D) * sizeof(float));
    float *att = (float *)malloc((size_t)L * (size_t)D * sizeof(float));
    float *sc  = (float *)malloc((size_t)L * sizeof(float));
    if (!qkv || !att || !sc) { free(qkv); free(att); free(sc); return -1; }

    memcpy(tmp_d, x, (size_t)L * (size_t)D * sizeof(float));
    vtts_layernorm_affine(tmp_d, (const float *)ly->n1_g.data, (const float *)ly->n1_b.data, L, D, 1e-5f);
    run_linear_tv(tmp_d, &ly->qkv_w, &ly->qkv_b, qkv, L, D, 3 * D);

    for (int h = 0; h < n_heads; h++) {
        for (int i = 0; i < L; i++) {
            const float *qi = qkv + (size_t)i * (size_t)(3 * D) + (size_t)h * (size_t)hd;
            float mx = -1e30f;
            for (int j = 0; j < L; j++) {
                const float *kj = qkv + (size_t)j * (size_t)(3 * D) + (size_t)D + (size_t)h * (size_t)hd;
                float dot = 0.0f;
                for (int d = 0; d < hd; d++) dot += qi[d] * kj[d];
                dot *= scale;
                sc[j] = dot;
                if (dot > mx) mx = dot;
            }
            float sum = 0.0f;
            for (int j = 0; j < L; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
            float inv = 1.0f / (sum + 1e-12f);
            float *out = att + (size_t)i * (size_t)D + (size_t)h * (size_t)hd;
            memset(out, 0, (size_t)hd * sizeof(float));
            for (int j = 0; j < L; j++) {
                float w = sc[j] * inv;
                const float *vj = qkv + (size_t)j * (size_t)(3 * D) + (size_t)(2 * D) + (size_t)h * (size_t)hd;
                for (int d = 0; d < hd; d++) out[d] += w * vj[d];
            }
        }
    }
    run_linear_tv(att, &ly->o_w, &ly->o_b, tmp_d, L, D, D);
    vtts_add_inplace(x, tmp_d, (size_t)L * (size_t)D);
    free(qkv); free(att); free(sc);

    memcpy(tmp_d, x, (size_t)L * (size_t)D * sizeof(float));
    vtts_layernorm_affine(tmp_d, (const float *)ly->n2_g.data, (const float *)ly->n2_b.data, L, D, 1e-5f);
    run_linear_tv(tmp_d, &ly->f1_w, &ly->f1_b, tmp_2d, L, D, 2 * D);
    gelu_exact_inplace(tmp_2d, (size_t)L * (size_t)(2 * D));
    run_linear_tv(tmp_2d, &ly->f2_w, &ly->f2_b, tmp_d, L, 2 * D, D);
    vtts_add_inplace(x, tmp_d, (size_t)L * (size_t)D);
    return 0;
}

static void run_conv1d_strided_v9(const float *x, const TensorView *w, const TensorView *b,
                                  float *out, int T_in, int C_in, int C_out,
                                  int K, int stride, int pad, float *col) {
    int T_out = (T_in + 2 * pad - K) / stride + 1;
    int col_w = C_in * K;
    for (int t = 0; t < T_out; t++) {
        float *row = col + (size_t)t * (size_t)col_w;
        int base = t * stride - pad;
        for (int k = 0; k < K; k++) {
            int idx = base + k;
            if (idx >= 0 && idx < T_in) {
                memcpy(row + (size_t)k * (size_t)C_in, x + (size_t)idx * (size_t)C_in, (size_t)C_in * sizeof(float));
            } else {
                memset(row + (size_t)k * (size_t)C_in, 0, (size_t)C_in * sizeof(float));
            }
        }
    }
    run_linear_tv(col, w, b, out, T_out, col_w, C_out);
}

static int build_harmonic_sources_v9(const VttsModel *m, const float *f0_hz, const float *uv, int T,
                                     float **out_s0, float **out_s1) {
    const int N_sub = T * 64;
    const double fs_sub = (double)m->sample_rate / 4.0;
    const float nyq_safe = (float)(0.47 * fs_sub);
    const float *sh_w = (const float *)m->dc_sh_w.data;
    const float sh_b = ((const float *)m->dc_sh_b.data)[0];

    float *src_64 = (float *)malloc((size_t)N_sub * 2u * sizeof(float));
    const int C1 = (int)(m->up_init_ch / 2u);
    const int C2 = (int)(m->up_init_ch / 4u);
    float *s0 = (float *)malloc((size_t)(T * 4) * (size_t)C1 * sizeof(float));
    float *s1 = (float *)malloc((size_t)(T * 16) * (size_t)C2 * sizeof(float));
    size_t col_max = (size_t)(T * 16) * (size_t)(2 * 32);
    float *col = (float *)malloc(col_max * sizeof(float));
    if (!src_64 || !s0 || !s1 || !col) {
        free(src_64); free(s0); free(s1); free(col);
        return -1;
    }

    double phi = 0.0;
    const double two_pi = 2.0 * M_PI;
    for (int n = 0; n < N_sub; n++) {
        double idx = ((double)n + 0.5) / 64.0 - 0.5;
        if (idx < 0.0) idx = 0.0;
        if (idx > (double)(T - 1)) idx = (double)(T - 1);
        int i0 = (int)floor(idx);
        int i1 = (i0 + 1 < T) ? (i0 + 1) : (T - 1);
        float frac = (float)(idx - (double)i0);
        float f0 = (1.0f - frac) * f0_hz[i0] + frac * f0_hz[i1];
        float uv_i = ((1.0f - frac) * uv[i0] + frac * uv[i1]) > 0.5f ? 1.0f : 0.0f;

        phi += two_pi * (double)f0 / fs_sub;
        phi = fmod(phi, two_pi);
        float acc = sh_b;
        for (int k = 1; k <= 8; k++) {
            if ((float)k * f0 < nyq_safe && uv_i > 0.5f) {
                double kp = fmod((double)k * phi, two_pi);
                acc += sh_w[k - 1] * (float)sin(kp);
            }
        }
        src_64[2 * n]     = tanhf(acc);
        src_64[2 * n + 1] = uv_i;
    }

    run_conv1d_strided_v9(src_64, &m->dc_s0_w, &m->dc_s0_b, s0, N_sub, 2, C1, 32, 16, 8, col);
    run_conv1d_strided_v9(src_64, &m->dc_s1_w, &m->dc_s1_b, s1, N_sub, 2, C2, 8, 4, 2, col);
    free(src_64);
    free(col);
    *out_s0 = s0;
    *out_s1 = s1;
    return 0;
}

static int synthesize_ids_v8(const VttsModel *m,
                             const int32_t *token_ids,
                             int L,
                             float speed,
                             float **out_pcm,
                             int *out_samples) {
    const int is_v9 = (m->version == 9u);
    const int Da = (int)m->hidden_ch;
    const int ZC = (int)m->inter_ch; /* 192 (v8) or 80 (v9 mel) */
    const int OUTC = is_v9 ? (ZC + 2) : ZC;
    int sid = m->speaker_id;
    if (sid < 0) sid = 0;
    if ((uint32_t)sid >= m->n_speakers) sid = (int)m->n_speakers - 1;

    float *h_tok  = (float *)malloc((size_t)L * (size_t)Da * sizeof(float));
    float *dh     = (float *)malloc((size_t)L * (size_t)Da * sizeof(float));
    float *tmp_d  = (float *)malloc((size_t)L * (size_t)Da * sizeof(float));
    float *tmp_2d = (float *)malloc((size_t)L * (size_t)(2 * Da) * sizeof(float));
    float *logw   = (float *)malloc((size_t)L * sizeof(float));
    int32_t *w_int = (int32_t *)malloc((size_t)L * sizeof(int32_t));
    if (!h_tok || !dh || !tmp_d || !tmp_2d || !logw || !w_int) {
        free(h_tok); free(dh); free(tmp_d); free(tmp_2d); free(logw); free(w_int);
        return -1;
    }

    const float *emb_tok = (const float *)m->v8_emb_w.data;
    const float *spk_ac  = (const float *)m->v8_spk_w.data + (size_t)sid * (size_t)Da;
    for (int i = 0; i < L; i++) {
        int32_t tid = token_ids[i];
        if (tid < 0 || tid >= (int32_t)m->n_vocab) tid = 6;
        const float *et = emb_tok + (size_t)tid * (size_t)Da;
        float *dst = h_tok + (size_t)i * (size_t)Da;
        for (int d = 0; d < Da; d++) dst[d] = et[d] + spk_ac[d];
    }
    for (uint32_t i = 0; i < m->tok_layers; i++) {
        run_convnext_block(h_tok, &m->v8_tk[i], L, Da, 5, tmp_d, tmp_2d);
    }
    if (m->tok_attn_layers > 0u) {
        add_sinusoidal_pe_v9(h_tok, L, Da);
        for (uint32_t i = 0; i < m->tok_attn_layers; i++) {
            if (run_tok_attn_block_v9(h_tok, &m->v9_ta[i], L, Da, (int)m->n_heads, tmp_d, tmp_2d) != 0) {
                free(h_tok); free(dh); free(tmp_d); free(tmp_2d); free(logw); free(w_int);
                return -1;
            }
        }
    }

    memcpy(dh, h_tok, (size_t)L * (size_t)Da * sizeof(float));
    for (int i = 0; i < 2; i++) {
        vtts_conv1d_dw_dilated(dh, (const float *)m->v8_du[i].dw_w.data, (const float *)m->v8_du[i].dw_b.data, tmp_d, L, Da, 3, 1);
        vtts_layernorm_affine(tmp_d, (const float *)m->v8_du[i].ln_g.data, (const float *)m->v8_du[i].ln_b.data, L, Da, 1e-5f);
        gelu_exact_inplace(tmp_d, (size_t)L * (size_t)Da);
        run_linear_tv(tmp_d, &m->v8_du[i].pw_w, &m->v8_du[i].pw_b, tmp_2d, L, Da, Da);
        vtts_add_inplace(dh, tmp_2d, (size_t)L * (size_t)Da);
    }
    run_linear_tv(dh, &m->v8_du_out_w, &m->v8_du_out_b, logw, L, Da, 1);
    free(dh); free(tmp_d); free(tmp_2d);

    float lscale = m->length_scale / ((speed < 0.25f) ? 0.25f : speed);
    int T = 0;
    for (int i = 0; i < L; i++) {
        float lw = logw[i];
        if (lw < -6.0f) lw = -6.0f;
        if (lw >  5.0f) lw =  5.0f;
        int d = (int)floorf(expf(lw) * lscale + 0.5f);
        int32_t tid = token_ids[i];
        if (m->natural_flow) {
            if (tid == VTTS_TOK_COMMA || tid == VTTS_TOK_PERIOD) {
                int is_repeat = (i > 0 && (token_ids[i - 1] == VTTS_TOK_COMMA || token_ids[i - 1] == VTTS_TOK_PERIOD));
                if (is_repeat) {
                    d = 1;
                } else {
                    int has_more_speech = 0;
                    for (int j = i + 1; j < L; j++) {
                        int32_t nt = token_ids[j];
                        if (nt != VTTS_TOK_COMMA && nt != VTTS_TOK_PERIOD &&
                            nt != VTTS_TOK_EOS && nt != VTTS_TOK_PAD) {
                            has_more_speech = 1;
                            break;
                        }
                    }
                    int target = has_more_speech
                        ? (int)floorf(((tid == VTTS_TOK_PERIOD) ? 38.0f : 20.0f) * lscale + 0.5f)
                        : (int)floorf(6.0f * lscale + 0.5f);
                    if (target < 1) target = 1;
                    if (d < target) d = target;
                }
            }
        }
        int min_d = is_speech_token(tid) ? VTTS_MIN_PHONEME_FRAMES : 1;
        if (d < min_d) d = min_d;
        if (d > 128) d = 128;
        w_int[i] = d;
        T += d;
    }
    free(logw);

    float *h_frm  = (float *)malloc((size_t)T * (size_t)Da * sizeof(float));
    float *ph_in  = (float *)malloc((size_t)T * 4u * sizeof(float));
    float *f_td   = (float *)malloc((size_t)T * (size_t)Da * sizeof(float));
    float *f_t2d  = (float *)malloc((size_t)T * (size_t)(2 * Da) * sizeof(float));
    float *out_ac = (float *)malloc((size_t)T * (size_t)OUTC * sizeof(float));
    if (!h_frm || !ph_in || !f_td || !f_t2d || !out_ac) {
        free(h_tok); free(w_int); free(h_frm); free(ph_in); free(f_td); free(f_t2d); free(out_ac);
        return -1;
    }

    int cur = 0;
    for (int i = 0; i < L; i++) {
        int dur = w_int[i];
        const float *src = h_tok + (size_t)i * (size_t)Da;
        for (int k = 0; k < dur; k++) {
            float pos = ((float)k + 0.5f) / (float)dur;
            float *pr = ph_in + (size_t)(cur + k) * 4u;
            pr[0] = pos;
            pr[1] = 1.0f - pos;
            pr[2] = sinf((float)M_PI * pos);
            pr[3] = cosf((float)M_PI * pos);
            float *dst = h_frm + (size_t)(cur + k) * (size_t)Da;
            for (int d = 0; d < Da; d++) dst[d] = src[d] + spk_ac[d];
        }
        cur += dur;
    }
    free(h_tok);
    free(w_int);

    run_linear_tv(ph_in, &m->v8_ph_w, &m->v8_ph_b, f_td, T, 4, Da);
    free(ph_in);
    vtts_add_inplace(h_frm, f_td, (size_t)T * (size_t)Da);

    for (uint32_t i = 0; i < m->frm_layers; i++) {
        run_convnext_block(h_frm, &m->v8_fr[i], T, Da, 7, f_td, f_t2d);
    }
    vtts_layernorm_affine(h_frm, (const float *)m->v8_ln_g.data, (const float *)m->v8_ln_b.data, T, Da, 1e-5f);
    run_linear_tv(h_frm, &m->v8_out_w, &m->v8_out_b, out_ac, T, Da, OUTC);
    free(h_frm); free(f_td); free(f_t2d);

    float *z_buf = out_ac;
    float *src_feats[2] = {NULL, NULL};
    if (is_v9) {
        z_buf = (float *)malloc((size_t)T * (size_t)ZC * sizeof(float));
        float *f0_hz = (float *)malloc((size_t)T * sizeof(float));
        float *uv    = (float *)malloc((size_t)T * sizeof(float));
        if (!z_buf || !f0_hz || !uv) {
            free(z_buf); free(f0_hz); free(uv); free(out_ac);
            return -1;
        }
        for (int t = 0; t < T; t++) {
            const float *r = out_ac + (size_t)t * (size_t)OUTC;
            memcpy(z_buf + (size_t)t * (size_t)ZC, r, (size_t)ZC * sizeof(float));
            float lf = r[ZC];
            if (lf < 3.8f) lf = 3.8f;
            if (lf > 6.4f) lf = 6.4f;
            float f0 = expf(lf);
            if (f0 < 50.0f) f0 = 50.0f;
            if (f0 > 550.0f) f0 = 550.0f;
            f0_hz[t] = f0;
            uv[t] = (r[ZC + 1] > 0.0f) ? 1.0f : 0.0f;
        }
        free(out_ac);
        int rc_src = build_harmonic_sources_v9(m, f0_hz, uv, T, &src_feats[0], &src_feats[1]);
        free(f0_hz); free(uv);
        if (rc_src != 0) { free(z_buf); return -1; }
    }

    int cur_T = T;
    int cur_C = (int)m->up_init_ch;
    float *h   = (float *)malloc((size_t)cur_T * (size_t)cur_C * sizeof(float));
    float *col = (float *)malloc(2097152u * sizeof(float));
    if (!h || !col) { free(h); free(col); free(z_buf); free(src_feats[0]); free(src_feats[1]); return -1; }

    int ch_pre = 2097152 / (ZC * 7);
    run_conv1d_chunked(z_buf, &m->dc_pre_w, &m->dc_pre_b, h, cur_T, ZC, cur_C, 7, 1, col, ch_pre);
    free(z_buf);

    const float *spk_dc = (const float *)m->dc_spk_w.data + (size_t)sid * (size_t)cur_C;
    for (int t = 0; t < cur_T; t++) {
        float *hr = h + (size_t)t * (size_t)cur_C;
        for (int c = 0; c < cur_C; c++) hr[c] += spk_dc[c];
    }

    static const int k_rb_k[3] = {3, 5, 7};
    static const int k_rb_dil[2] = {1, 3};
    for (int u = 0; u < 2; u++) {
        snake_inplace(h, cur_T, cur_C, (const float *)m->dc_ua[u].data);
        int next_C = cur_C / 2;
        int next_T = cur_T * 4;
        float *h_up = (float *)malloc((size_t)next_T * (size_t)next_C * sizeof(float));
        if (!h_up) { free(h); free(col); free(src_feats[0]); free(src_feats[1]); return -1; }
        int ch_up = 2097152 / (8 * next_C);
        if (ch_up < 1) ch_up = 1;
        run_convt1d_chunked(h, &m->dc_up_w[u], &m->dc_up_b[u], h_up, cur_T, cur_C, next_C, 4, 8, col, ch_up);
        free(h);
        if (src_feats[u]) {
            vtts_add_inplace(h_up, src_feats[u], (size_t)next_T * (size_t)next_C);
            free(src_feats[u]);
            src_feats[u] = NULL;
        }

        size_t n_elem = (size_t)next_T * (size_t)next_C;
        float *xs  = (float *)calloc(n_elem, sizeof(float));
        float *rb  = (float *)malloc(n_elem * sizeof(float));
        float *xt1 = (float *)malloc(n_elem * sizeof(float));
        float *xt2 = (float *)malloc(n_elem * sizeof(float));
        if (!xs || !rb || !xt1 || !xt2) {
            free(xs); free(rb); free(xt1); free(xt2); free(h_up); free(col);
            return -1;
        }
        for (int j = 0; j < 3; j++) {
            int r = u * 3 + j;
            int rk = k_rb_k[j];
            int ch_rb = 2097152 / (rk * next_C);
            if (ch_rb < 1) ch_rb = 1;
            memcpy(rb, h_up, n_elem * sizeof(float));
            for (int c = 0; c < 2; c++) {
                snake_copy(rb, xt1, next_T, next_C, (const float *)m->dc_ra[r][c].data);
                const TensorView *rw = &m->dc_rb_w[r][c];
                const float *bv = (const float *)m->dc_rb_b[r][c].data;
                if (rw->dtype == VTTS_DTYPE_INT8_PERCH) {
                    vtts_conv1d_fused_q8(xt1, (const int8_t *)rw->data, rw->scales, bv,
                                         xt2, next_T, next_C, next_C, rk, k_rb_dil[c], 0.0f, 0);
                } else if (rw->dtype == VTTS_DTYPE_INT4_G32) {
                    vtts_conv1d_fused_q4(xt1, (const uint8_t *)rw->data, rw->scales_f16, bv,
                                         xt2, next_T, next_C, next_C, rk, k_rb_dil[c], 0.0f, 0);
                } else {
                    run_conv1d_chunked(xt1, rw, &m->dc_rb_b[r][c], xt2, next_T, next_C, next_C, rk, k_rb_dil[c], col, ch_rb);
                }
                vtts_add_inplace(rb, xt2, n_elem);
            }
            vtts_add_inplace(xs, rb, n_elem);
        }
        free(rb); free(xt1); free(xt2); free(h_up);
        const float inv3 = 1.0f / 3.0f;
        for (size_t i = 0; i < n_elem; i++) xs[i] *= inv3;
        h = xs;
        cur_T = next_T;
        cur_C = next_C;
    }

    snake_inplace(h, cur_T, cur_C, (const float *)m->dc_pa.data);
    int F_pad = cur_T + 1;
    int post_oc = (int)(m->subbands * (m->istft_n_fft + 2u));
    int out_len = cur_T * (int)m->istft_hop * (int)m->subbands;
    float *h_pad = (float *)malloc((size_t)F_pad * (size_t)cur_C * sizeof(float));
    float *post  = (float *)malloc((size_t)F_pad * (size_t)post_oc * sizeof(float));
    float *pcm   = (float *)malloc((size_t)out_len * sizeof(float));
    if (!h_pad || !post || !pcm) {
        free(h_pad); free(post); free(pcm); free(h); free(col);
        return -1;
    }
    const float *ref0 = (cur_T > 1) ? (h + (size_t)cur_C) : h;
    memcpy(h_pad, ref0, (size_t)cur_C * sizeof(float));
    memcpy(h_pad + (size_t)cur_C, h, (size_t)cur_T * (size_t)cur_C * sizeof(float));
    free(h);

    int ch_post = 2097152 / (cur_C * 7);
    run_conv1d_chunked(h_pad, &m->dc_post_w, &m->dc_post_b, post, F_pad, cur_C, post_oc, 7, 1, col, ch_post);
    free(h_pad);
    free(col);

    int rc_pqmf = run_mb_istft_pqmf_v7(post, F_pad, (const float *)m->dc_pqmf_g.data,
                                       (int)m->subbands, (int)m->istft_n_fft, (int)m->istft_hop, (int)m->pqmf_taps, pcm);
    free(post);
    if (rc_pqmf != 0) { free(pcm); return -1; }
    vtts_apply_fade(pcm, out_len, (int)m->sample_rate, VTTS_DEFAULT_FADE_MS);
    *out_pcm = pcm;
    *out_samples = out_len;
    return 0;
}

int vtts_synthesize_ids(const VttsModel *m,
                        const int32_t *token_ids,
                        int n_tokens,
                        float speed,
                        float **out_pcm,
                        int *out_samples) {
    if (!m || !token_ids || n_tokens <= 0 || !out_pcm || !out_samples) return -1;
    *out_pcm = NULL;
    *out_samples = 0;
    return synthesize_ids_v8(m, token_ids, n_tokens, speed, out_pcm, out_samples);
}

static int synthesize_single_text_chunk(const VttsModel *m,
                                      const char *utf8_text,
                                      float speed,
                                      float **out_pcm,
                                      int *out_samples) {
    int cap = (int)strlen(utf8_text) * 16 + 256;
    int32_t *ids = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    if (!ids) return -1;
    int n_ids = vtts_text_to_ids_v7(utf8_text, ids, cap, 0);
    if (n_ids <= 0) { free(ids); return -1; }
    int rc = vtts_synthesize_ids(m, ids, n_ids, speed, out_pcm, out_samples);
    free(ids);
    return rc;
}

static size_t utf8_next_cp(const char *s, uint32_t *out_cp) {
    const unsigned char *u = (const unsigned char *)s;
    if (u[0] == 0) { *out_cp = 0; return 0; }
    if (u[0] < 0x80u) { *out_cp = u[0]; return 1; }
    if ((u[0] & 0xE0u) == 0xC0u && (u[1] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(u[0] & 0x1Fu) << 6) | (uint32_t)(u[1] & 0x3Fu);
        return 2;
    }
    if ((u[0] & 0xF0u) == 0xE0u && (u[1] & 0xC0u) == 0x80u && (u[2] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(u[0] & 0x0Fu) << 12) | ((uint32_t)(u[1] & 0x3Fu) << 6) | (uint32_t)(u[2] & 0x3Fu);
        return 3;
    }
    if ((u[0] & 0xF8u) == 0xF0u && (u[1] & 0xC0u) == 0x80u && (u[2] & 0xC0u) == 0x80u && (u[3] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(u[0] & 0x07u) << 18) | ((uint32_t)(u[1] & 0x3Fu) << 12) |
                  ((uint32_t)(u[2] & 0x3Fu) << 6)  | (uint32_t)(u[3] & 0x3Fu);
        return 4;
    }
    *out_cp = 0xFFFDu;
    return 1;
}

static float delimiter_pause_ms(uint32_t cp) {
    switch (cp) {
        case ',':  return 140.0f;
        case ';':  return 200.0f;
        case ':':  return 260.0f;
        case '.':  return 340.0f;
        case '!':
        case '?':  return 380.0f;
        case '\n': return 450.0f;
        default:   return 0.0f;
    }
}

static int chunk_has_speakable_content(const char *s, size_t len) {
    size_t pos = 0;
    while (pos < len) {
        uint32_t cp = 0;
        size_t adv = utf8_next_cp(s + pos, &cp);
        if (adv == 0 || pos + adv > len) break;
        pos += adv;
        if (cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' ||
            cp == ',' || cp == ';'  || cp == ':'  || cp == '.'  || cp == '!' || cp == '?' ||
            cp == '-' || cp == '/'  || cp == '('  || cp == ')'  || cp == '"' || cp == '\'' ||
            cp == 0x201Cu || cp == 0x201Du || cp == 0x2018u || cp == 0x2019u ||
            cp == 0x2013u || cp == 0x2014u) {
            continue;
        }
        return 1;
    }
    return 0;
}

typedef struct {
    float *pcm;
    int n_samples;
    int pause_samples;
} VttsChunkAudio;

int vtts_synthesize_text(const VttsModel *m,
                         const char *utf8_text,
                         float speed,
                         float **out_pcm,
                         int *out_samples) {
    if (!m || !utf8_text || !out_pcm || !out_samples) return -1;
    *out_pcm = NULL;
    *out_samples = 0;

    if (!m->natural_flow) {
        return synthesize_single_text_chunk(m, utf8_text, speed, out_pcm, out_samples);
    }

    size_t text_len = strlen(utf8_text);
    size_t cap_chunks = 8u;
    size_t n_chunks = 0u;
    VttsChunkAudio *chunks = (VttsChunkAudio *)calloc(cap_chunks, sizeof(VttsChunkAudio));
    if (!chunks) return -1;

    size_t chunk_start = 0u;
    size_t pos = 0u;
    uint32_t prev_cp = 0u;
    float pending_pause_ms = 0.0f;

    while (pos <= text_len) {
        uint32_t cp = 0u;
        size_t adv = (pos < text_len) ? utf8_next_cp(utf8_text + pos, &cp) : 0u;
        float delim_ms = (adv > 0u) ? delimiter_pause_ms(cp) : 0.0f;

        /* Do not split numbers on decimal commas or thousands/decimal periods (e.g. 25,5% or 150.000đ) */
        if ((cp == ',' || cp == '.') && prev_cp >= '0' && prev_cp <= '9') {
            uint32_t next_cp = 0u;
            if (pos + adv < text_len) utf8_next_cp(utf8_text + pos + adv, &next_cp);
            if (next_cp >= '0' && next_cp <= '9') delim_ms = 0.0f;
        }

        if (adv == 0u || delim_ms > 0.0f) {
            size_t seg_len = pos - chunk_start;
            if (chunk_has_speakable_content(utf8_text + chunk_start, seg_len)) {
                char *sub = (char *)malloc(seg_len + 1u);
                if (!sub) {
                    for (size_t k = 0; k < n_chunks; k++) free(chunks[k].pcm);
                    free(chunks);
                    return -1;
                }
                memcpy(sub, utf8_text + chunk_start, seg_len);
                sub[seg_len] = '\0';

                float *c_pcm = NULL;
                int c_samples = 0;
                int rc = synthesize_single_text_chunk(m, sub, speed, &c_pcm, &c_samples);
                free(sub);
                if (rc != 0 || !c_pcm || c_samples <= 0) {
                    free(c_pcm);
                    for (size_t k = 0; k < n_chunks; k++) free(chunks[k].pcm);
                    free(chunks);
                    return -1;
                }

                if (n_chunks > 0u && pending_pause_ms > 0.0f) {
                    float scaled_ms = pending_pause_ms * m->pause_scale;
                    int p_samp = (int)floorf((float)m->sample_rate * scaled_ms * 0.001f + 0.5f);
                    if (p_samp < 0) p_samp = 0;
                    chunks[n_chunks - 1u].pause_samples = p_samp;
                }

                if (n_chunks == cap_chunks) {
                    size_t new_cap = cap_chunks * 2u;
                    VttsChunkAudio *tmp = (VttsChunkAudio *)realloc(chunks, new_cap * sizeof(VttsChunkAudio));
                    if (!tmp) {
                        free(c_pcm);
                        for (size_t k = 0; k < n_chunks; k++) free(chunks[k].pcm);
                        free(chunks);
                        return -1;
                    }
                    chunks = tmp;
                    cap_chunks = new_cap;
                }
                chunks[n_chunks].pcm = c_pcm;
                chunks[n_chunks].n_samples = c_samples;
                chunks[n_chunks].pause_samples = 0;
                n_chunks++;
                pending_pause_ms = delim_ms;
            } else if (n_chunks > 0u && delim_ms > pending_pause_ms) {
                pending_pause_ms = delim_ms;
            }

            if (adv == 0u) break;
            pos += adv;
            chunk_start = pos;
            prev_cp = cp;
            continue;
        }

        pos += adv;
        prev_cp = cp;
    }

    if (n_chunks == 0u) {
        free(chunks);
        return synthesize_single_text_chunk(m, utf8_text, speed, out_pcm, out_samples);
    }

    if (n_chunks == 1u) {
        *out_pcm = chunks[0].pcm;
        *out_samples = chunks[0].n_samples;
        free(chunks);
        return 0;
    }

    size_t total_samples = 0u;
    for (size_t k = 0; k < n_chunks; k++) {
        total_samples += (size_t)chunks[k].n_samples + (size_t)chunks[k].pause_samples;
    }
    float *combined = (float *)calloc(total_samples, sizeof(float));
    if (!combined) {
        for (size_t k = 0; k < n_chunks; k++) free(chunks[k].pcm);
        free(chunks);
        return -1;
    }

    size_t offset = 0u;
    for (size_t k = 0; k < n_chunks; k++) {
        memcpy(combined + offset, chunks[k].pcm, (size_t)chunks[k].n_samples * sizeof(float));
        offset += (size_t)chunks[k].n_samples + (size_t)chunks[k].pause_samples;
        free(chunks[k].pcm);
    }
    free(chunks);

    *out_pcm = combined;
    *out_samples = (int)total_samples;
    return 0;
}

static void put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

int vtts_write_wav(const char *path, const float *pcm, int n_samples, int sample_rate) {
    if (!path || !pcm || n_samples <= 0 || sample_rate <= 0) return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;

    uint32_t data_bytes = (uint32_t)n_samples * 2u;
    uint8_t hdr[44];
    memcpy(hdr + 0, "RIFF", 4);
    put_u32_le(hdr + 4, 36u + data_bytes);
    memcpy(hdr + 8, "WAVE", 4);
    memcpy(hdr + 12, "fmt ", 4);
    put_u32_le(hdr + 16, 16u);
    put_u16_le(hdr + 20, 1u);
    put_u16_le(hdr + 22, 1u);
    put_u32_le(hdr + 24, (uint32_t)sample_rate);
    put_u32_le(hdr + 28, (uint32_t)sample_rate * 2u);
    put_u16_le(hdr + 32, 2u);
    put_u16_le(hdr + 34, 16u);
    memcpy(hdr + 36, "data", 4);
    put_u32_le(hdr + 40, data_bytes);

    if (fwrite(hdr, 1, 44, fp) != 44) { fclose(fp); return -1; }

    int16_t chunk[1024];
    int i = 0;
    while (i < n_samples) {
        int batch = n_samples - i;
        if (batch > 1024) batch = 1024;
        for (int k = 0; k < batch; k++) {
            float v = pcm[i + k];
            if (v >  1.0f) v =  1.0f;
            if (v < -1.0f) v = -1.0f;
            chunk[k] = (int16_t)(v * 32767.0f);
        }
        if (fwrite(chunk, sizeof(int16_t), (size_t)batch, fp) != (size_t)batch) {
            fclose(fp);
            return -1;
        }
        i += batch;
    }

    fclose(fp);
    return 0;
}
