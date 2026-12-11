#ifndef VTTS_G2P_VI_H
#define VTTS_G2P_VI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fixed Token ID Table (1:1 parity with python/g2p_vi_v6.py) */
#define VTTS_TOK_PAD      0
#define VTTS_TOK_BOS      1
#define VTTS_TOK_EOS      2
#define VTTS_TOK_SP       3
#define VTTS_TOK_COMMA    4
#define VTTS_TOK_PERIOD   5
#define VTTS_TOK_UNK      6
#define VTTS_TOK_SIL      7

#define VTTS_VOCAB_SIZE   256

/**
 * Convert UTF-8 Vietnamese text to rounded-nucleus phonemic token IDs (v8/v9; 1:1 parity with text_to_ids_v7).
 * Supports both NFC and NFD Vietnamese UTF-8 inputs.
 *
 * @param text       Null-terminated UTF-8 string.
 * @param out_ids    Output array of token IDs.
 * @param max_ids    Capacity of out_ids.
 * @param add_blank  If non-zero, intersperses VITS blank token 0 (0 for v8/v9).
 * @return Number of tokens written, or -1 on error/overflow.
 */
int vtts_text_to_ids_v7(const char *text, int32_t *out_ids, int max_ids, int add_blank);

#ifdef __cplusplus
}
#endif

#endif /* VTTS_G2P_VI_H */
