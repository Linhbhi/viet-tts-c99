#ifndef VTTS_G2P_VI_H
#define VTTS_G2P_VI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fixed Token ID Table (1:1 parity with python/g2p_vi.py) */
#define VTTS_TOK_PAD      0
#define VTTS_TOK_BOS      1
#define VTTS_TOK_EOS      2
#define VTTS_TOK_SP       3
#define VTTS_TOK_COMMA    4
#define VTTS_TOK_PERIOD   5
#define VTTS_TOK_UNK      6
#define VTTS_TOK_SIL      7

#define VTTS_TONE_BASE    8   /* T1..T6 = 8..13 */
#define VTTS_ONSET_BASE   14  /* 31 onsets = 14..44 */
#define VTTS_TOK_MEDIAL_W 45
#define VTTS_NUCLEUS_BASE 46  /* 41 nuclei = 46..86 */
#define VTTS_CODA_BASE    90  /* 9 codas = 90..98 */
#define VTTS_CHAR_BASE    100 /* 'a'..'z' = 100..125 */
#define VTTS_VOCAB_SIZE   160

/**
 * Convert UTF-8 Vietnamese text to token IDs.
 * Supports both NFC and NFD (combining marks) Vietnamese UTF-8 inputs.
 *
 * @param text         Null-terminated UTF-8 string.
 * @param out_ids      Output array of token IDs.
 * @param max_ids      Capacity of out_ids.
 * @param add_bos_eos  If non-zero, wraps with BOS and EOS.
 * @return Number of tokens written, or -1 on error/overflow.
 */
int vtts_text_to_ids(const char *text, int32_t *out_ids, int max_ids, int add_bos_eos);

/**
 * Convert UTF-8 Vietnamese text to v5 tone-attached phonemic token IDs (1:1 parity with g2p_vi_v5.py).
 * If add_blank is non-zero, intersperses VITS blank token 0: [0, BOS, 0, p1, 0, ..., 0, EOS, 0].
 */
int vtts_text_to_ids_v5(const char *text, int32_t *out_ids, int max_ids, int add_blank);

/**
 * Convert UTF-8 Vietnamese text to v6 tone-attached phonemic token IDs with all 8 rounded/labialized
 * vowel nuclei fused (oa, oă, oe, uâ, uê, uy, uyê, uơ; 1:1 parity with g2p_vi_v6.py).
 */
int vtts_text_to_ids_v6(const char *text, int32_t *out_ids, int max_ids, int add_blank);

/**
 * Convert UTF-8 Vietnamese text to v7 fluent phonemic token IDs: identical rounded-nucleus
 * phoneme set to v6, keeps add_blank=1 and comma/period pauses, omits intra-phrase TOK_SP
 * so Vietnamese syllables connect with natural human cadence.
 */
int vtts_text_to_ids_v7(const char *text, int32_t *out_ids, int max_ids, int add_blank);

#ifdef __cplusplus
}
#endif

#endif /* VTTS_G2P_VI_H */
