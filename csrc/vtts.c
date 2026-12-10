/*
 * VietTTS-C99 v5 ("Piper VITS Medium") Pure C99 Inference Engine
 * Zero external dependencies beyond libc & libm (plus optional POSIX pthreads).
 *
 * Pipeline:
 *   UTF-8 Vietnamese -> Tone-Attached Phonemic G2P v5 (with VITS blank=0) ->
 *   TextEncoder (6x Rel-Pos Transformer, d=192, ff=768, h=2) ->
 *   StochasticDurationPredictor (DDSConv + RQS Spline Reverse Flow) ->
 *   ResidualCouplingBlock (4x WaveNet Affine Coupling Reverse Flow) ->
 *   HiFi-GAN Generator (ups=[8,8,4], 256->128->64->32->1, ResBlock2) ->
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
    TensorView q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b;
    TensorView rk_w, rv_w;
    TensorView n1_g, n1_b;
    TensorView f1_w, f1_b, f2_w, f2_b;
    TensorView n2_g, n2_b;
} EncLayerWeights;

typedef struct {
    TensorView dw_w, dw_b, n1_g, n1_b;
    TensorView pw_w, pw_b, n2_g, n2_b;
} DDSLayerWeights;

typedef struct {
    TensorView pre_w, pre_b;
    DDSLayerWeights c[3];
    TensorView proj_w, proj_b;
} ConvFlowWeights;

typedef struct {
    TensorView pre_w, pre_b;
    TensorView in_w[4], in_b[4];
    TensorView rs_w[4], rs_b[4];
    TensorView post_w, post_b;
} FlowLayerWeights;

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
    uint32_t inter_ch, hidden_ch, filter_ch, n_heads, n_layers;
    uint32_t up_init_ch, n_flows, wn_layers;
    uint32_t ups[3], resblock_type;
    uint32_t subbands, istft_n_fft, istft_hop, pqmf_taps;
    uint32_t n_speakers, tok_layers, tok_attn_layers, frm_layers;
    int speaker_id;
    float noise_scale, length_scale, noise_scale_w;
    int natural_flow;
    float space_scale;

    /* 1. TextEncoder (v5/v6/v7) */
    TensorView ep_emb_w;
    EncLayerWeights ep[6];
    TensorView ep_proj_w, ep_proj_b;

    /* 2. StochasticDurationPredictor (v5/v6/v7) */
    TensorView dp_pre_w, dp_pre_b;
    DDSLayerWeights dp_c[3];
    TensorView dp_proj_w, dp_proj_b;
    TensorView dp_aff_m, dp_aff_ls;
    ConvFlowWeights dp_f[3];

    /* 3. ResidualCouplingBlock (v5/v6/v7) */
    FlowLayerWeights fl[4];

    /* 3b. v8/v9 Dual-Rate Acoustic ConvNeXt (+ v9 Token Self-Attention) + Duration Head */
    TensorView v8_emb_w, v8_spk_w;
    ConvNeXtWeights v8_tk[6];
    TokAttnWeights v9_ta[4];
    DurBlockWeights v8_du[2];
    TensorView v8_du_out_w, v8_du_out_b;
    TensorView v8_ph_w, v8_ph_b;
    ConvNeXtWeights v8_fr[8];
    TensorView v8_ln_g, v8_ln_b, v8_out_w, v8_out_b;

    /* 4. Generator (v5/v6 HiFi-GAN, v7 MB-iSTFTNet, v8 Snake, v9 Harmonic NSF + Snake) */
    TensorView dc_pre_w, dc_pre_b, dc_spk_w;
    TensorView dc_sh_w, dc_sh_b, dc_s0_w, dc_s0_b, dc_s1_w, dc_s1_b;
    TensorView dc_ua[2];
    TensorView dc_up_w[3], dc_up_b[3];
    TensorView dc_ra[6][2];
    TensorView dc_rb_w[9][2], dc_rb_b[9][2];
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
    m->noise_scale   = read_f32_le(m->buf + 52);
    m->length_scale  = read_f32_le(m->buf + 56);
    m->noise_scale_w = read_f32_le(m->buf + 60);
    m->natural_flow  = (m->version >= 6u) ? 1 : 0;
    m->space_scale   = 0.35f;

    m->inter_ch      = u5 & 0xFFFFu;
    m->hidden_ch     = (u5 >> 16) & 0xFFFFu;
    m->filter_ch     = u6 & 0xFFFFu;
    m->n_heads       = (u6 >> 16) & 0xFFu;
    m->n_layers      = (u6 >> 24) & 0xFFu;
    m->up_init_ch    = u7 & 0xFFFFu;
    m->n_flows       = (u7 >> 16) & 0xFFu;
    m->wn_layers     = (u7 >> 24) & 0xFFu;
    m->ups[0]        = u8 & 0xFFu;
    m->ups[1]        = (u8 >> 8) & 0xFFu;
    m->ups[2]        = (u8 >> 16) & 0xFFu;
    m->resblock_type = (u8 >> 24) & 0xFFu;
    m->subbands      = u10 & 0xFFu;
    m->istft_n_fft   = (u10 >> 8) & 0xFFu;
    m->istft_hop     = (u10 >> 16) & 0xFFu;
    m->pqmf_taps     = (u10 >> 24) & 0xFFu;

    if (m->version != 5u && m->version != 6u && m->version != 7u && m->version != 8u && m->version != 9u) return -1;
    if (m->sample_rate == 0 || m->hop_length == 0 || m->n_vocab != 256u) return -1;
    if (m->version == 8u || m->version == 9u) {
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
    } else {
        m->n_speakers = 1u;
        if (m->n_heads != 2u || m->n_layers != 6u || m->n_flows != 4u || m->resblock_type != 2u) return -1;
        if (m->version == 7u) {
            if (m->inter_ch != 128u || m->hidden_ch != 128u || m->filter_ch != 384u) return -1;
            if (m->up_init_ch != 192u || m->wn_layers != 3u) return -1;
            if (m->ups[0] != 4u || m->ups[1] != 4u || m->ups[2] != 0u) return -1;
            if (m->subbands != 4u || m->istft_n_fft != 16u || m->istft_hop != 4u || m->pqmf_taps != 62u) return -1;
        } else {
            if (m->inter_ch != 192u || m->hidden_ch != 192u || m->filter_ch != 768u) return -1;
            if (m->up_init_ch != 256u || m->wn_layers != 4u) return -1;
            if (m->ups[0] != 8u || m->ups[1] != 8u || m->ups[2] != 4u) return -1;
        }
    }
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
            if (data_off > m->buf_size || nbytes > m->buf_size - data_off) { free(dir); return -1; }
            dir[i].view.data = m->buf + data_off;
            dir[i].view.scales = NULL;
            dir[i].view.scales_f16 = NULL;
        } else if (dtype == VTTS_DTYPE_INT8_PERCH) {
            uint64_t nbytes = count;
            uint64_t sbytes = (uint64_t)s0 * 4u;
            if (ndims != 2 || data_off > m->buf_size || nbytes > m->buf_size - data_off ||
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
            if (data_off > m->buf_size || nbytes > m->buf_size - data_off ||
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

    const uint32_t D = m->inter_ch;
    const uint32_t F = m->filter_ch;
    const uint32_t HD = D / m->n_heads;
    const uint32_t HALF = D / 2u;
    const int WN = (int)m->wn_layers;

    char nm[32];
#define BIND(dst, name_str, nd, d0, d1) \
    do { if (find_tensor(dir, n_tensors, (name_str), (nd), (d0), (d1), &(dst)) != 0) { free(dir); return -1; } } while (0)
#define BIND_DDS(arr, pfx) \
    do { \
        for (int _l = 0; _l < 3; _l++) { \
            snprintf(nm, sizeof(nm), "%s.%d.dw.w", (pfx), _l); BIND((arr)[_l].dw_w, nm, 2, D, 3); \
            snprintf(nm, sizeof(nm), "%s.%d.dw.b", (pfx), _l); BIND((arr)[_l].dw_b, nm, 1, D, 1); \
            snprintf(nm, sizeof(nm), "%s.%d.n1.g", (pfx), _l); BIND((arr)[_l].n1_g, nm, 1, D, 1); \
            snprintf(nm, sizeof(nm), "%s.%d.n1.b", (pfx), _l); BIND((arr)[_l].n1_b, nm, 1, D, 1); \
            snprintf(nm, sizeof(nm), "%s.%d.pw.w", (pfx), _l); BIND((arr)[_l].pw_w, nm, 2, D, D); \
            snprintf(nm, sizeof(nm), "%s.%d.pw.b", (pfx), _l); BIND((arr)[_l].pw_b, nm, 1, D, 1); \
            snprintf(nm, sizeof(nm), "%s.%d.n2.g", (pfx), _l); BIND((arr)[_l].n2_g, nm, 1, D, 1); \
            snprintf(nm, sizeof(nm), "%s.%d.n2.b", (pfx), _l); BIND((arr)[_l].n2_b, nm, 1, D, 1); \
        } \
    } while (0)

    if (m->version == 8u || m->version == 9u) {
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
        free(dir);
        return 0;
    }

    /* 1. TextEncoder */
    BIND(m->ep_emb_w, "ep.emb.w", 2, 256, D);
    for (int i = 0; i < 6; i++) {
        snprintf(nm, sizeof(nm), "ep.%d.q.w", i);  BIND(m->ep[i].q_w,  nm, 2, D, D);
        snprintf(nm, sizeof(nm), "ep.%d.q.b", i);  BIND(m->ep[i].q_b,  nm, 1, D, 1);
        snprintf(nm, sizeof(nm), "ep.%d.k.w", i);  BIND(m->ep[i].k_w,  nm, 2, D, D);
        snprintf(nm, sizeof(nm), "ep.%d.k.b", i);  BIND(m->ep[i].k_b,  nm, 1, D, 1);
        snprintf(nm, sizeof(nm), "ep.%d.v.w", i);  BIND(m->ep[i].v_w,  nm, 2, D, D);
        snprintf(nm, sizeof(nm), "ep.%d.v.b", i);  BIND(m->ep[i].v_b,  nm, 1, D, 1);
        snprintf(nm, sizeof(nm), "ep.%d.o.w", i);  BIND(m->ep[i].o_w,  nm, 2, D, D);
        snprintf(nm, sizeof(nm), "ep.%d.o.b", i);  BIND(m->ep[i].o_b,  nm, 1, D, 1);
        snprintf(nm, sizeof(nm), "ep.%d.rk.w", i); BIND(m->ep[i].rk_w, nm, 2, 9, HD);
        snprintf(nm, sizeof(nm), "ep.%d.rv.w", i); BIND(m->ep[i].rv_w, nm, 2, 9, HD);
        snprintf(nm, sizeof(nm), "ep.%d.n1.g", i); BIND(m->ep[i].n1_g, nm, 1, D, 1);
        snprintf(nm, sizeof(nm), "ep.%d.n1.b", i); BIND(m->ep[i].n1_b, nm, 1, D, 1);
        snprintf(nm, sizeof(nm), "ep.%d.f1.w", i); BIND(m->ep[i].f1_w, nm, 2, F, D * 3u);
        snprintf(nm, sizeof(nm), "ep.%d.f1.b", i); BIND(m->ep[i].f1_b, nm, 1, F, 1);
        snprintf(nm, sizeof(nm), "ep.%d.f2.w", i); BIND(m->ep[i].f2_w, nm, 2, D, F * 3u);
        snprintf(nm, sizeof(nm), "ep.%d.f2.b", i); BIND(m->ep[i].f2_b, nm, 1, D, 1);
        snprintf(nm, sizeof(nm), "ep.%d.n2.g", i); BIND(m->ep[i].n2_g, nm, 1, D, 1);
        snprintf(nm, sizeof(nm), "ep.%d.n2.b", i); BIND(m->ep[i].n2_b, nm, 1, D, 1);
    }
    BIND(m->ep_proj_w, "ep.proj.w", 2, 2u * D, D);
    BIND(m->ep_proj_b, "ep.proj.b", 1, 2u * D, 1);

    /* 2. SDP */
    BIND(m->dp_pre_w, "dp.pre.w", 2, D, D);
    BIND(m->dp_pre_b, "dp.pre.b", 1, D, 1);
    BIND_DDS(m->dp_c, "dp.c");
    BIND(m->dp_proj_w, "dp.proj.w", 2, D, D);
    BIND(m->dp_proj_b, "dp.proj.b", 1, D, 1);
    BIND(m->dp_aff_m,  "dp.aff.m",  1, 2, 1);
    BIND(m->dp_aff_ls, "dp.aff.ls", 1, 2, 1);
    for (int s = 0; s < 3; s++) {
        char pfx[16];
        snprintf(nm, sizeof(nm), "dp.f%d.pre.w", s);  BIND(m->dp_f[s].pre_w,  nm, 2, D, 1);
        snprintf(nm, sizeof(nm), "dp.f%d.pre.b", s);  BIND(m->dp_f[s].pre_b,  nm, 1, D, 1);
        snprintf(pfx, sizeof(pfx), "dp.f%d.c", s);    BIND_DDS(m->dp_f[s].c, pfx);
        snprintf(nm, sizeof(nm), "dp.f%d.proj.w", s); BIND(m->dp_f[s].proj_w, nm, 2, 29, D);
        snprintf(nm, sizeof(nm), "dp.f%d.proj.b", s); BIND(m->dp_f[s].proj_b, nm, 1, 29, 1);
    }

    /* 3. ResidualCouplingBlock */
    for (int s = 0; s < 4; s++) {
        snprintf(nm, sizeof(nm), "fl.%d.pre.w", s); BIND(m->fl[s].pre_w, nm, 2, D, HALF);
        snprintf(nm, sizeof(nm), "fl.%d.pre.b", s); BIND(m->fl[s].pre_b, nm, 1, D, 1);
        for (int l = 0; l < WN; l++) {
            uint32_t rso = (l < WN - 1) ? (2u * D) : D;
            snprintf(nm, sizeof(nm), "fl.%d.in.%d.w", s, l); BIND(m->fl[s].in_w[l], nm, 2, 2u * D, 5u * D);
            snprintf(nm, sizeof(nm), "fl.%d.in.%d.b", s, l); BIND(m->fl[s].in_b[l], nm, 1, 2u * D, 1);
            snprintf(nm, sizeof(nm), "fl.%d.rs.%d.w", s, l); BIND(m->fl[s].rs_w[l], nm, 2, rso, D);
            snprintf(nm, sizeof(nm), "fl.%d.rs.%d.b", s, l); BIND(m->fl[s].rs_b[l], nm, 1, rso, 1);
        }
        snprintf(nm, sizeof(nm), "fl.%d.post.w", s); BIND(m->fl[s].post_w, nm, 2, HALF, D);
        snprintf(nm, sizeof(nm), "fl.%d.post.b", s); BIND(m->fl[s].post_b, nm, 1, HALF, 1);
    }

    /* 4. Generator (v5/v6 HiFi-GAN or v7 MB-iSTFTNet) */
    BIND(m->dc_pre_w, "dc.pre.w", 2, m->up_init_ch, D * 7u);
    BIND(m->dc_pre_b, "dc.pre.b", 1, m->up_init_ch, 1);
    static const uint32_t k_rb_k[3] = {3, 5, 7};
    if (m->version == 7u) {
        static const uint32_t k_up_ic7[2] = {192, 96};
        static const uint32_t k_up_oc7[2] = {96, 48};
        static const uint32_t k_up_k7[2]  = {8, 8};
        for (int u = 0; u < 2; u++) {
            snprintf(nm, sizeof(nm), "dc.up.%d.w", u); BIND(m->dc_up_w[u], nm, 2, k_up_k7[u] * k_up_oc7[u], k_up_ic7[u]);
            snprintf(nm, sizeof(nm), "dc.up.%d.b", u); BIND(m->dc_up_b[u], nm, 1, k_up_oc7[u], 1);
            for (int j = 0; j < 3; j++) {
                int r = u * 3 + j;
                for (int c = 0; c < 2; c++) {
                    snprintf(nm, sizeof(nm), "dc.rb.%d.%d.w", r, c); BIND(m->dc_rb_w[r][c], nm, 2, k_up_oc7[u], k_rb_k[j] * k_up_oc7[u]);
                    snprintf(nm, sizeof(nm), "dc.rb.%d.%d.b", r, c); BIND(m->dc_rb_b[r][c], nm, 1, k_up_oc7[u], 1);
                }
            }
        }
        uint32_t post_oc = m->subbands * (m->istft_n_fft + 2u);
        BIND(m->dc_post_w, "dc.post.w", 2, post_oc, 48u * 7u);
        BIND(m->dc_post_b, "dc.post.b", 1, post_oc, 1);
        BIND(m->dc_pqmf_g, "dc.pqmf.g", 2, m->subbands, m->pqmf_taps + 1u);
    } else {
        static const uint32_t k_up_ic[3] = {256, 128, 64};
        static const uint32_t k_up_oc[3] = {128, 64, 32};
        static const uint32_t k_up_k[3]  = {16, 16, 8};
        for (int u = 0; u < 3; u++) {
            snprintf(nm, sizeof(nm), "dc.up.%d.w", u); BIND(m->dc_up_w[u], nm, 2, k_up_k[u] * k_up_oc[u], k_up_ic[u]);
            snprintf(nm, sizeof(nm), "dc.up.%d.b", u); BIND(m->dc_up_b[u], nm, 1, k_up_oc[u], 1);
            for (int j = 0; j < 3; j++) {
                int r = u * 3 + j;
                for (int c = 0; c < 2; c++) {
                    snprintf(nm, sizeof(nm), "dc.rb.%d.%d.w", r, c); BIND(m->dc_rb_w[r][c], nm, 2, k_up_oc[u], k_rb_k[j] * k_up_oc[u]);
                    snprintf(nm, sizeof(nm), "dc.rb.%d.%d.b", r, c); BIND(m->dc_rb_b[r][c], nm, 1, k_up_oc[u], 1);
                }
            }
        }
        BIND(m->dc_post_w, "dc.post.w", 2, 1, 32 * 7);
    }

#undef BIND
#undef BIND_DDS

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
    info.n_fft        = 1024u;
    info.hop_length   = m->hop_length;
    info.vocab_size   = m->n_vocab;
    info.d_model      = m->hidden_ch;
    info.d_ff         = m->filter_ch;
    info.n_enc_blocks = m->n_layers;
    info.n_dec_blocks = 3u;
    info.quant_type   = m->quant_type;
    return info;
}

void vtts_set_noise_scales(VttsModel *m, float noise_scale, float noise_scale_w) {
    if (!m) return;
    if (noise_scale >= 0.0f) m->noise_scale = noise_scale;
    if (noise_scale_w >= 0.0f) m->noise_scale_w = noise_scale_w;
}

void vtts_set_flow(VttsModel *m, int enable, float space_scale) {
    if (!m) return;
    m->natural_flow = enable ? 1 : 0;
    if (space_scale >= 0.0f) {
        m->space_scale = (space_scale > 1.0f) ? 1.0f : space_scale;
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

static void leaky_relu_copy(const float *src, float *dst, size_t n, float slope) {
    for (size_t i = 0; i < n; i++) {
        float v = src[i];
        dst[i] = (v > 0.0f) ? v : (slope * v);
    }
}

static void leaky_relu_inplace(float *x, size_t n, float slope) {
    for (size_t i = 0; i < n; i++) {
        if (x[i] < 0.0f) x[i] *= slope;
    }
}

static void fill_deterministic_gaussian(float *out, int n, float temp) {
    uint32_t state = 123456789u;
    int i = 0;
    while (i < n) {
        state ^= state << 13; state ^= state >> 17; state ^= state << 5;
        double u1 = ((double)state + 1.0) / 4294967296.0;
        state ^= state << 13; state ^= state >> 17; state ^= state << 5;
        double u2 = ((double)state + 1.0) / 4294967296.0;
        double r = sqrt(-2.0 * log(u1)) * (double)temp;
        double th = 2.0 * M_PI * u2;
        out[i] = (float)(r * cos(th));
        if (i + 1 < n) out[i + 1] = (float)(r * sin(th));
        i += 2;
    }
}

/* ---- 1. Relative-Position Self-Attention (TextEncoder) ---- */
static void run_rel_self_attn(const float *x, const EncLayerWeights *ly, int L, int D,
                              float *q, float *k, float *v, float *attn_out, float *out, float *scores) {
    const int H = 2, hd = D / 2, W = 4;
    const float inv_s = 1.0f / sqrtf((float)hd);
    const float *rk = (const float *)ly->rk_w.data; /* [9, hd] */
    const float *rv = (const float *)ly->rv_w.data; /* [9, hd] */

    run_linear_tv(x, &ly->q_w, &ly->q_b, q, L, D, D);
    run_linear_tv(x, &ly->k_w, &ly->k_b, k, L, D, D);
    run_linear_tv(x, &ly->v_w, &ly->v_b, v, L, D, D);

    for (int h = 0; h < H; h++) {
        int h_off = h * hd;
        for (int i = 0; i < L; i++) {
            const float *qi = q + (size_t)i * (size_t)D + (size_t)h_off;
            float max_s = -1e30f;
            for (int j = 0; j < L; j++) {
                const float *kj = k + (size_t)j * (size_t)D + (size_t)h_off;
                int r = j - i + W;
                float dot = 0.0f;
                if (r >= 0 && r <= 2 * W) {
                    const float *rkr = rk + (size_t)r * (size_t)hd;
                    for (int d = 0; d < hd; d++) dot += qi[d] * (kj[d] + rkr[d]);
                } else {
                    for (int d = 0; d < hd; d++) dot += qi[d] * kj[d];
                }
                dot *= inv_s;
                scores[j] = dot;
                if (dot > max_s) max_s = dot;
            }
            float sum_e = 0.0f;
            for (int j = 0; j < L; j++) {
                scores[j] = expf(scores[j] - max_s);
                sum_e += scores[j];
            }
            float inv_sum = 1.0f / sum_e;
            float *oih = attn_out + (size_t)i * (size_t)D + (size_t)h_off;
            for (int d = 0; d < hd; d++) oih[d] = 0.0f;
            for (int j = 0; j < L; j++) {
                float w = scores[j] * inv_sum;
                const float *vj = v + (size_t)j * (size_t)D + (size_t)h_off;
                int r = j - i + W;
                if (r >= 0 && r <= 2 * W) {
                    const float *rvr = rv + (size_t)r * (size_t)hd;
                    for (int d = 0; d < hd; d++) oih[d] += w * (vj[d] + rvr[d]);
                } else {
                    for (int d = 0; d < hd; d++) oih[d] += w * vj[d];
                }
            }
        }
    }
    run_linear_tv(attn_out, &ly->o_w, &ly->o_b, out, L, D, D);
}

/* ---- 2. DDSConv + RQS Inverse (SDP) ---- */
static void run_dds_conv(float *x, const float *g, const DDSLayerWeights *c, int L, int D, float *buf1, float *buf2) {
    if (g) vtts_add_inplace(x, g, (size_t)L * (size_t)D);
    static const int dils[3] = {1, 3, 9};
    for (int l = 0; l < 3; l++) {
        vtts_conv1d_dw_dilated(x, (const float *)c[l].dw_w.data, (const float *)c[l].dw_b.data, buf1, L, D, 3, dils[l]);
        vtts_layernorm_affine(buf1, (const float *)c[l].n1_g.data, (const float *)c[l].n1_b.data, L, D, 1e-5f);
        gelu_exact_inplace(buf1, (size_t)L * (size_t)D);
        run_linear_tv(buf1, &c[l].pw_w, &c[l].pw_b, buf2, L, D, D);
        vtts_layernorm_affine(buf2, (const float *)c[l].n2_g.data, (const float *)c[l].n2_b.data, L, D, 1e-5f);
        gelu_exact_inplace(buf2, (size_t)L * (size_t)D);
        vtts_add_inplace(x, buf2, (size_t)L * (size_t)D);
    }
}

static float rqs_inverse_scalar(float y_in, const float *uw, const float *uh, const float *ud) {
    const double tb = 5.0;
    const double min_bw = 1e-3, min_bh = 1e-3, min_d = 1e-3;
    if ((double)y_in < -tb || (double)y_in > tb) return y_in;

    double w[10], h[10], cw[11], ch[11], deriv[11];
    double max_w = uw[0], max_h = uh[0];
    for (int i = 1; i < 10; i++) {
        if (uw[i] > max_w) max_w = uw[i];
        if (uh[i] > max_h) max_h = uh[i];
    }
    double sw = 0.0, sh = 0.0;
    for (int i = 0; i < 10; i++) {
        w[i] = exp((double)uw[i] - max_w); sw += w[i];
        h[i] = exp((double)uh[i] - max_h); sh += h[i];
    }
    cw[0] = 0.0; ch[0] = 0.0;
    for (int i = 0; i < 10; i++) {
        w[i] = min_bw + (1.0 - min_bw * 10.0) * (w[i] / sw);
        h[i] = min_bh + (1.0 - min_bh * 10.0) * (h[i] / sh);
        cw[i + 1] = cw[i] + w[i];
        ch[i + 1] = ch[i] + h[i];
    }
    for (int i = 0; i <= 10; i++) {
        cw[i] = (2.0 * tb) * cw[i] - tb;
        ch[i] = (2.0 * tb) * ch[i] - tb;
    }
    cw[0] = -tb; cw[10] = tb;
    ch[0] = -tb; ch[10] = tb;
    for (int i = 0; i < 10; i++) {
        w[i] = cw[i + 1] - cw[i];
        h[i] = ch[i + 1] - ch[i];
    }

    double cnst = log(exp(1.0 - min_d) - 1.0);
    double ud_pad[11];
    ud_pad[0] = cnst;
    for (int i = 0; i < 9; i++) ud_pad[i + 1] = (double)ud[i];
    ud_pad[10] = cnst;
    for (int i = 0; i <= 10; i++) {
        double v = ud_pad[i];
        double sp = (v > 30.0) ? v : ((v < -30.0) ? exp(v) : log1p(exp(v)));
        deriv[i] = min_d + sp;
    }

    int bidx = 0;
    double y = (double)y_in;
    for (int i = 0; i <= 10; i++) {
        double loc = ch[i] + ((i == 10) ? 1e-6 : 0.0);
        if (y >= loc) bidx = i;
    }
    if (bidx < 0) bidx = 0;
    if (bidx > 9) bidx = 9;

    double icw = cw[bidx], ibw = w[bidx];
    double ich = ch[bidx], ibh = h[bidx];
    double delta = ibh / ibw;
    double dk = deriv[bidx], dk1 = deriv[bidx + 1];
    double dy = y - ich;

    double a = dy * (dk + dk1 - 2.0 * delta) + ibh * (delta - dk);
    double b = ibh * dk - dy * (dk + dk1 - 2.0 * delta);
    double c = -delta * dy;
    double disc = b * b - 4.0 * a * c;
    if (disc < 0.0) disc = 0.0;
    double root = (2.0 * c) / (-b - sqrt(disc));
    return (float)(root * ibw + icw);
}

/* ---- 3. WaveNet Reverse Coupling Layer ---- */
static void run_wn_layer(const float *x, const FlowLayerWeights *fl, int T, int H, int wn_layers,
                         float *cur, float *out, float *xin, float *acts, float *rs, float *col_buf, int max_chunk) {
    memcpy(cur, x, (size_t)T * (size_t)H * sizeof(float));
    memset(out, 0, (size_t)T * (size_t)H * sizeof(float));

    for (int l = 0; l < wn_layers; l++) {
        run_conv1d_chunked(cur, &fl->in_w[l], &fl->in_b[l], xin, T, H, 2 * H, 5, 1, col_buf, max_chunk);
        for (int t = 0; t < T; t++) {
            const float *xr = xin + (size_t)t * (size_t)(2 * H);
            float *ar = acts + (size_t)t * (size_t)H;
            for (int d = 0; d < H; d++) {
                float ta = tanhf(xr[d]);
                float sb = xr[H + d];
                if (sb >  30.0f) sb =  30.0f;
                if (sb < -30.0f) sb = -30.0f;
                float sa = 1.0f / (1.0f + expf(-sb));
                ar[d] = ta * sa;
            }
        }
        int rso = (l < wn_layers - 1) ? (2 * H) : H;
        run_linear_tv(acts, &fl->rs_w[l], &fl->rs_b[l], rs, T, H, rso);
        if (l < wn_layers - 1) {
            for (int t = 0; t < T; t++) {
                float *cr = cur + (size_t)t * (size_t)H;
                float *orr = out + (size_t)t * (size_t)H;
                const float *rr = rs + (size_t)t * (size_t)(2 * H);
                for (int d = 0; d < H; d++) {
                    cr[d]  += rr[d];
                    orr[d] += rr[H + d];
                }
            }
        } else {
            vtts_add_inplace(out, rs, (size_t)T * (size_t)H);
        }
    }
}

/* ---- 4. Small-Frame iSTFT (n_fft=16, hop=4) + Polyphase 4-Band PQMF Synthesis (v7) ---- */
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

static void run_mb_istft_pqmf_v7(const float *post, int F, const float *pqmf_g,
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
        return;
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
        return;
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
        if (d < 1) d = 1;
        if (m->natural_flow) {
            int32_t tid = token_ids[i];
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

    run_mb_istft_pqmf_v7(post, F_pad, (const float *)m->dc_pqmf_g.data,
                         (int)m->subbands, (int)m->istft_n_fft, (int)m->istft_hop, (int)m->pqmf_taps, pcm);
    free(post);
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
    if (m->version == 8u || m->version == 9u) {
        return synthesize_ids_v8(m, token_ids, n_tokens, speed, out_pcm, out_samples);
    }

    const int L = n_tokens;
    const int D = (int)m->inter_ch;
    const int F = (int)m->filter_ch;
    const int HALF = D / 2;
    const int WN = (int)m->wn_layers;

    /* ---- 1. TextEncoder + StochasticDurationPredictor ---- */
    size_t ep_col_w = (size_t)(F * 3);
    size_t enc_floats = (size_t)L * (size_t)(12 * D + 2 * F + (int)ep_col_w + 64) + (size_t)L + 4096u;
    VttsArena enc_arena;
    if (vtts_arena_init(&enc_arena, enc_floats * sizeof(float)) != 0) return -1;

    float *enc_x   = vtts_arena_alloc_f32(&enc_arena, (size_t)L * (size_t)D);
    float *q_buf   = vtts_arena_alloc_f32(&enc_arena, (size_t)L * (size_t)D);
    float *k_buf   = vtts_arena_alloc_f32(&enc_arena, (size_t)L * (size_t)D);
    float *v_buf   = vtts_arena_alloc_f32(&enc_arena, (size_t)L * (size_t)D);
    float *at_buf  = vtts_arena_alloc_f32(&enc_arena, (size_t)L * (size_t)D);
    float *tmp_d   = vtts_arena_alloc_f32(&enc_arena, (size_t)L * (size_t)D);
    float *tmp_d2  = vtts_arena_alloc_f32(&enc_arena, (size_t)L * (size_t)D);
    float *ff_buf  = vtts_arena_alloc_f32(&enc_arena, (size_t)L * (size_t)F);
    float *ep_col  = vtts_arena_alloc_f32(&enc_arena, (size_t)L * ep_col_w);
    float *stats   = vtts_arena_alloc_f32(&enc_arena, (size_t)L * (size_t)(2 * D));
    float *scores  = vtts_arena_alloc_f32(&enc_arena, (size_t)L);
    float *dx      = vtts_arena_alloc_f32(&enc_arena, (size_t)L * (size_t)D);
    float *z_dp    = vtts_arena_alloc_f32(&enc_arena, (size_t)L * 2u);
    float *z0_buf  = vtts_arena_alloc_f32(&enc_arena, (size_t)L);
    float *fh_29   = vtts_arena_alloc_f32(&enc_arena, (size_t)L * 29u);
    if (!enc_x || !q_buf || !k_buf || !v_buf || !at_buf || !tmp_d || !tmp_d2 || !ff_buf ||
        !ep_col || !stats || !scores || !dx || !z_dp || !z0_buf || !fh_29) {
        vtts_arena_free(&enc_arena);
        return -1;
    }

    const float *emb_table = (const float *)m->ep_emb_w.data;
    const float emb_scale = sqrtf((float)D);
    for (int i = 0; i < L; i++) {
        int32_t tid = token_ids[i];
        if (tid < 0 || tid >= (int32_t)m->n_vocab) tid = 6;
        const float *src = emb_table + (size_t)tid * (size_t)D;
        float *dst = enc_x + (size_t)i * (size_t)D;
        for (int d = 0; d < D; d++) dst[d] = src[d] * emb_scale;
    }

    for (int i = 0; i < 6; i++) {
        run_rel_self_attn(enc_x, &m->ep[i], L, D, q_buf, k_buf, v_buf, at_buf, tmp_d, scores);
        vtts_add_inplace(enc_x, tmp_d, (size_t)L * (size_t)D);
        vtts_layernorm_affine(enc_x, (const float *)m->ep[i].n1_g.data, (const float *)m->ep[i].n1_b.data, L, D, 1e-5f);

        run_conv1d_chunked(enc_x, &m->ep[i].f1_w, &m->ep[i].f1_b, ff_buf, L, D, F, 3, 1, ep_col, L);
        for (size_t k = 0; k < (size_t)L * (size_t)F; k++) if (ff_buf[k] < 0.0f) ff_buf[k] = 0.0f;
        run_conv1d_chunked(ff_buf, &m->ep[i].f2_w, &m->ep[i].f2_b, tmp_d, L, F, D, 3, 1, ep_col, L);
        vtts_add_inplace(enc_x, tmp_d, (size_t)L * (size_t)D);
        vtts_layernorm_affine(enc_x, (const float *)m->ep[i].n2_g.data, (const float *)m->ep[i].n2_b.data, L, D, 1e-5f);
    }
    run_linear_tv(enc_x, &m->ep_proj_w, &m->ep_proj_b, stats, L, D, 2 * D);

    /* SDP Reverse */
    run_linear_tv(enc_x, &m->dp_pre_w, &m->dp_pre_b, dx, L, D, D);
    run_dds_conv(dx, NULL, m->dp_c, L, D, tmp_d, tmp_d2);
    run_linear_tv(dx, &m->dp_proj_w, &m->dp_proj_b, tmp_d, L, D, D);
    memcpy(dx, tmp_d, (size_t)L * (size_t)D * sizeof(float));

    fill_deterministic_gaussian(z_dp, L * 2, m->noise_scale_w);
    const float inv_sqrt_f = 1.0f / sqrtf((float)D);
    for (int s = 0; s < 3; s++) {
        for (int i = 0; i < L; i++) {
            float t0 = z_dp[2 * i];
            z_dp[2 * i] = z_dp[2 * i + 1];
            z_dp[2 * i + 1] = t0;
            z0_buf[i] = z_dp[2 * i];
        }
        run_linear_tv(z0_buf, &m->dp_f[s].pre_w, &m->dp_f[s].pre_b, q_buf, L, 1, D);
        run_dds_conv(q_buf, dx, m->dp_f[s].c, L, D, tmp_d, tmp_d2);
        run_linear_tv(q_buf, &m->dp_f[s].proj_w, &m->dp_f[s].proj_b, fh_29, L, D, 29);
        for (int i = 0; i < L; i++) {
            const float *row = fh_29 + (size_t)i * 29u;
            float uw[10], uh[10];
            for (int b = 0; b < 10; b++) {
                uw[b] = row[b] * inv_sqrt_f;
                uh[b] = row[10 + b] * inv_sqrt_f;
            }
            z_dp[2 * i + 1] = rqs_inverse_scalar(z_dp[2 * i + 1], uw, uh, row + 20);
        }
    }
    const float *aff_m = (const float *)m->dp_aff_m.data;
    const float *aff_ls = (const float *)m->dp_aff_ls.data;
    float exp_nls0 = expf(-aff_ls[0]);

    int32_t *w_ceil = (int32_t *)malloc((size_t)L * sizeof(int32_t));
    if (!w_ceil) { vtts_arena_free(&enc_arena); return -1; }

    float lscale = m->length_scale / ((speed < 0.25f) ? 0.25f : speed);
    int T = 0;
    for (int i = 0; i < L; i++) {
        /* Final flip puts old z_dp[2*i+1] into channel 0 */
        float logw = (z_dp[2 * i + 1] - aff_m[0]) * exp_nls0;
        if (logw < -10.0f) logw = -10.0f;
        if (logw >   6.0f) logw =   6.0f;
        float wf = expf(logw) * lscale;
        int d;
        if (m->version == 7u && m->natural_flow) {
            /* v7 has no intra-phrase TOK_SP: unbiased round(wf) preserves true human cadence */
            int tid = token_ids[i];
            d = (int)floorf(wf + 0.5f);
            if (tid != VTTS_TOK_PAD && d < 1) d = 1;
        } else if (m->natural_flow) {
            int tid = token_ids[i];
            int prev_sp = (i > 0 && token_ids[i - 1] == VTTS_TOK_SP);
            int next_sp = (i + 1 < L && token_ids[i + 1] == VTTS_TOK_SP);
            if (tid == VTTS_TOK_BOS && wf > 6.0f) wf = 4.0f;
            if (tid == VTTS_TOK_SP) {
                wf *= m->space_scale;
            } else if (tid == VTTS_TOK_PAD && (prev_sp || next_sp)) {
                float flank = 0.20f + m->space_scale;
                if (flank > 1.0f) flank = 1.0f;
                wf *= flank;
            }
            d = (int)floorf(wf + 0.5f);
            if (tid != VTTS_TOK_PAD && tid != VTTS_TOK_SP && d < 1) d = 1;
        } else {
            d = (int)ceilf(wf);
        }
        if (d < 0) d = 0;
        if (d > 128) d = 128;
        w_ceil[i] = d;
        T += d;
    }
    if (T <= 0) { w_ceil[0] = 1; T = 1; }

    /* ---- 2. Expand Prior + Sample z_p + ResidualCouplingBlock Reverse ---- */
    float *z_buf = (float *)malloc((size_t)T * (size_t)D * sizeof(float));
    float *eps_buf = (float *)malloc((size_t)T * (size_t)D * sizeof(float));
    if (!z_buf || !eps_buf) {
        free(z_buf); free(eps_buf); free(w_ceil); vtts_arena_free(&enc_arena);
        return -1;
    }
    fill_deterministic_gaussian(eps_buf, T * D, m->noise_scale);
    int cur_f = 0;
    for (int i = 0; i < L; i++) {
        int dur = w_ceil[i];
        const float *mp_i = stats + (size_t)i * (size_t)(2 * D);
        const float *lp_i = mp_i + D;
        for (int k = 0; k < dur; k++) {
            float *zr = z_buf + (size_t)(cur_f + k) * (size_t)D;
            const float *er = eps_buf + (size_t)(cur_f + k) * (size_t)D;
            for (int d = 0; d < D; d++) {
                float lp = lp_i[d];
                if (lp < -10.0f) lp = -10.0f;
                if (lp >   6.0f) lp =   6.0f;
                zr[d] = mp_i[d] + er[d] * expf(lp);
            }
        }
        cur_f += dur;
    }
    free(eps_buf);
    free(w_ceil);
    vtts_arena_free(&enc_arena);

    const int FL_CHUNK = 512;
    size_t fl_floats = (size_t)T * (size_t)(HALF + D * 4 + (2 * D) * 2 + HALF) + (size_t)FL_CHUNK * (size_t)(5 * D) + 4096u;
    VttsArena fl_arena;
    if (vtts_arena_init(&fl_arena, fl_floats * sizeof(float)) != 0) { free(z_buf); return -1; }

    float *fl_x0   = vtts_arena_alloc_f32(&fl_arena, (size_t)T * (size_t)HALF);
    float *fl_h    = vtts_arena_alloc_f32(&fl_arena, (size_t)T * (size_t)D);
    float *fl_cur  = vtts_arena_alloc_f32(&fl_arena, (size_t)T * (size_t)D);
    float *fl_out  = vtts_arena_alloc_f32(&fl_arena, (size_t)T * (size_t)D);
    float *fl_acts = vtts_arena_alloc_f32(&fl_arena, (size_t)T * (size_t)D);
    float *fl_xin  = vtts_arena_alloc_f32(&fl_arena, (size_t)T * (size_t)(2 * D));
    float *fl_rs   = vtts_arena_alloc_f32(&fl_arena, (size_t)T * (size_t)(2 * D));
    float *fl_m    = vtts_arena_alloc_f32(&fl_arena, (size_t)T * (size_t)HALF);
    float *fl_col  = vtts_arena_alloc_f32(&fl_arena, (size_t)FL_CHUNK * (size_t)(5 * D));
    if (!fl_x0 || !fl_h || !fl_cur || !fl_out || !fl_acts || !fl_xin || !fl_rs || !fl_m || !fl_col) {
        vtts_arena_free(&fl_arena); free(z_buf);
        return -1;
    }

    for (int s = 0; s < 4; s++) {
        /* Flip all D channels per frame (matches torch.flip(x, [1])) */
        for (int t = 0; t < T; t++) {
            float *zr = z_buf + (size_t)t * (size_t)D;
            for (int d = 0; d < HALF; d++) {
                float tmp = zr[d];
                zr[d] = zr[D - 1 - d];
                zr[D - 1 - d] = tmp;
            }
            memcpy(fl_x0 + (size_t)t * (size_t)HALF, zr, (size_t)HALF * sizeof(float));
        }
        run_linear_tv(fl_x0, &m->fl[s].pre_w, &m->fl[s].pre_b, fl_h, T, HALF, D);
        run_wn_layer(fl_h, &m->fl[s], T, D, WN, fl_cur, fl_out, fl_xin, fl_acts, fl_rs, fl_col, FL_CHUNK);
        run_linear_tv(fl_out, &m->fl[s].post_w, &m->fl[s].post_b, fl_m, T, D, HALF);
        for (int t = 0; t < T; t++) {
            float *z1 = z_buf + (size_t)t * (size_t)D + (size_t)HALF;
            const float *mr = fl_m + (size_t)t * (size_t)HALF;
            for (int d = 0; d < HALF; d++) z1[d] -= mr[d];
        }
    }
    vtts_arena_free(&fl_arena);

    /* ---- 3. Generator (v7 MB-iSTFTNet or v5/v6 HiFi-GAN) ---- */
    int cur_T = T;
    int cur_C = (int)m->up_init_ch;
    float *h = (float *)malloc((size_t)cur_T * (size_t)cur_C * sizeof(float));
    float *col = (float *)malloc(2097152u * sizeof(float)); /* 8 MB fixed chunk scratch */
    if (!h || !col) { free(h); free(col); free(z_buf); return -1; }

    /* conv_pre: [T, D] -> [T, up_init_ch] (k=7) */
    int ch_pre = 2097152 / (D * 7);
    run_conv1d_chunked(z_buf, &m->dc_pre_w, &m->dc_pre_b, h, cur_T, D, cur_C, 7, 1, col, ch_pre);
    free(z_buf);

    const int n_ups = (m->version == 7u) ? 2 : 3;
    static const int k_up_rate5[3] = {8, 8, 4};
    static const int k_up_k5[3]    = {16, 16, 8};
    static const int k_up_oc5[3]   = {128, 64, 32};
    static const int k_rb_dil5[3][2] = {{1, 2}, {2, 6}, {3, 12}};

    static const int k_up_rate7[2] = {4, 4};
    static const int k_up_k7[2]    = {8, 8};
    static const int k_up_oc7[2]   = {96, 48};
    static const int k_rb_dil7[3][2] = {{1, 3}, {1, 3}, {1, 3}};

    static const int k_rb_k[3] = {3, 5, 7};
    const int *up_rate = (m->version == 7u) ? k_up_rate7 : k_up_rate5;
    const int *up_k    = (m->version == 7u) ? k_up_k7    : k_up_k5;
    const int *up_oc   = (m->version == 7u) ? k_up_oc7   : k_up_oc5;

    for (int u = 0; u < n_ups; u++) {
        leaky_relu_inplace(h, (size_t)cur_T * (size_t)cur_C, 0.1f);
        int next_C = up_oc[u];
        int next_T = cur_T * up_rate[u]; /* exact since k = 2*u and pad = u/2 */
        float *h_up = (float *)malloc((size_t)next_T * (size_t)next_C * sizeof(float));
        if (!h_up) { free(h); free(col); return -1; }

        int ch_up = 2097152 / (up_k[u] * next_C);
        if (ch_up < 1) ch_up = 1;
        run_convt1d_chunked(h, &m->dc_up_w[u], &m->dc_up_b[u], h_up, cur_T, cur_C, next_C, up_rate[u], up_k[u], col, ch_up);
        free(h);

        /* 3 parallel ResBlock2 averaged */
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
            int dil0 = (m->version == 7u) ? k_rb_dil7[j][0] : k_rb_dil5[j][0];
            int dil1 = (m->version == 7u) ? k_rb_dil7[j][1] : k_rb_dil5[j][1];
            int ch_rb = 2097152 / (rk * next_C);
            if (ch_rb < 1) ch_rb = 1;
            const TensorView *rw0 = &m->dc_rb_w[r][0];
            const TensorView *rw1 = &m->dc_rb_w[r][1];
            if (rw0->dtype != VTTS_DTYPE_FP32 && rw1->dtype != VTTS_DTYPE_FP32) {
                const float *b0 = (const float *)m->dc_rb_b[r][0].data;
                const float *b1 = (const float *)m->dc_rb_b[r][1].data;
                if (rw0->dtype == VTTS_DTYPE_INT8_PERCH) {
                    vtts_conv1d_fused_q8(h_up, (const int8_t *)rw0->data, rw0->scales, b0,
                                         rb, next_T, next_C, next_C, rk, dil0, 0.1f, 2);
                } else {
                    vtts_conv1d_fused_q4(h_up, (const uint8_t *)rw0->data, rw0->scales_f16, b0,
                                         rb, next_T, next_C, next_C, rk, dil0, 0.1f, 2);
                }
                if (rw1->dtype == VTTS_DTYPE_INT8_PERCH) {
                    vtts_conv1d_fused_q8(rb, (const int8_t *)rw1->data, rw1->scales, b1,
                                         xt2, next_T, next_C, next_C, rk, dil1, 0.1f, 2);
                } else {
                    vtts_conv1d_fused_q4(rb, (const uint8_t *)rw1->data, rw1->scales_f16, b1,
                                         xt2, next_T, next_C, next_C, rk, dil1, 0.1f, 2);
                }
                vtts_add_inplace(xs, xt2, n_elem);
            } else {
                memcpy(rb, h_up, n_elem * sizeof(float));
                int dils[2] = {dil0, dil1};
                for (int c = 0; c < 2; c++) {
                    leaky_relu_copy(rb, xt1, n_elem, 0.1f);
                    run_conv1d_chunked(xt1, &m->dc_rb_w[r][c], &m->dc_rb_b[r][c], xt2, next_T, next_C, next_C, rk, dils[c], col, ch_rb);
                    vtts_add_inplace(rb, xt2, n_elem);
                }
                vtts_add_inplace(xs, rb, n_elem);
            }
        }
        free(rb); free(xt1); free(xt2); free(h_up);
        const float inv3 = 1.0f / 3.0f;
        for (size_t i = 0; i < n_elem; i++) xs[i] *= inv3;
        h = xs;
        cur_T = next_T;
        cur_C = next_C;
    }

    leaky_relu_inplace(h, (size_t)cur_T * (size_t)cur_C, 0.01f);
    if (m->version == 7u) {
        /* ReflectionPad1d((1, 0)) + conv_post(48 -> 72, k=7) + 4-band iSTFT(16,4) + 62-tap PQMF */
        int F_pad = cur_T + 1;
        float *h_pad = (float *)malloc((size_t)F_pad * (size_t)cur_C * sizeof(float));
        int post_oc = (int)(m->subbands * (m->istft_n_fft + 2u));
        float *post = (float *)malloc((size_t)F_pad * (size_t)post_oc * sizeof(float));
        int out_len = cur_T * (int)m->istft_hop * (int)m->subbands;
        float *pcm = (float *)malloc((size_t)out_len * sizeof(float));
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

        run_mb_istft_pqmf_v7(post, F_pad, (const float *)m->dc_pqmf_g.data,
                             (int)m->subbands, (int)m->istft_n_fft, (int)m->istft_hop, (int)m->pqmf_taps, pcm);
        free(post);
        *out_pcm = pcm;
        *out_samples = out_len;
        return 0;
    }

    float *pcm = (float *)malloc((size_t)cur_T * sizeof(float));
    if (!pcm) { free(h); free(col); return -1; }
    int ch_post = 2097152 / (cur_C * 7);
    run_conv1d_chunked(h, &m->dc_post_w, NULL, pcm, cur_T, cur_C, 1, 7, 1, col, ch_post);
    free(h);
    free(col);
    for (int i = 0; i < cur_T; i++) pcm[i] = tanhf(pcm[i]);

    *out_pcm = pcm;
    *out_samples = cur_T;
    return 0;
}

int vtts_synthesize_text(const VttsModel *m,
                         const char *utf8_text,
                         float speed,
                         float **out_pcm,
                         int *out_samples) {
    if (!m || !utf8_text) return -1;
    int cap = (int)strlen(utf8_text) * 16 + 256;
    int32_t *ids = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    if (!ids) return -1;
    int n_ids = (m->version >= 8u) ? vtts_text_to_ids_v7(utf8_text, ids, cap, 0)
              : (m->version == 7u) ? vtts_text_to_ids_v7(utf8_text, ids, cap, 1)
              : (m->version == 6u) ? vtts_text_to_ids_v6(utf8_text, ids, cap, 1)
                                   : vtts_text_to_ids_v5(utf8_text, ids, cap, 1);
    if (n_ids <= 0) { free(ids); return -1; }
    int rc = vtts_synthesize_ids(m, ids, n_ids, speed, out_pcm, out_samples);
    free(ids);
    return rc;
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
