/*
 * Pure C99 Vietnamese Text Normalizer & G2P (zero external dependencies).
 * Exact 1:1 token-ID parity with python/g2p_vi.py.
 */
#include "g2p_vi.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Minimal UTF-8 Decoder / Encoder ---- */

static int utf8_decode(const char *s, uint32_t *cp) {
    const unsigned char *u = (const unsigned char *)s;
    if (u[0] == 0) { *cp = 0; return 0; }
    if (u[0] < 0x80) { *cp = u[0]; return 1; }
    if ((u[0] & 0xE0) == 0xC0 && (u[1] & 0xC0) == 0x80) {
        *cp = ((uint32_t)(u[0] & 0x1F) << 6) | (uint32_t)(u[1] & 0x3F);
        return 2;
    }
    if ((u[0] & 0xF0) == 0xE0 && (u[1] & 0xC0) == 0x80 && (u[2] & 0xC0) == 0x80) {
        *cp = ((uint32_t)(u[0] & 0x0F) << 12) | ((uint32_t)(u[1] & 0x3F) << 6) | (uint32_t)(u[2] & 0x3F);
        return 3;
    }
    if ((u[0] & 0xF8) == 0xF0 && (u[1] & 0xC0) == 0x80 && (u[2] & 0xC0) == 0x80 && (u[3] & 0xC0) == 0x80) {
        *cp = ((uint32_t)(u[0] & 0x07) << 18) | ((uint32_t)(u[1] & 0x3F) << 12) |
              ((uint32_t)(u[2] & 0x3F) << 6)  | (uint32_t)(u[3] & 0x3F);
        return 4;
    }
    *cp = 0xFFFD;
    return 1;
}

static int utf8_encode(uint32_t cp, char *out) {
    if (cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    } else if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    } else if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    } else {
        out[0] = (char)(0xF0 | (cp >> 18));
        out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[3] = (char)(0x80 | (cp & 0x3F));
        return 4;
    }
}

/* ---- Vietnamese Unicode Lowercase + NFD Combining Support + Tone Strip ---- */

typedef struct {
    uint32_t upper;
    uint32_t lower;
    uint32_t base; /* toneless lowercase base vowel (or 0 if not a vowel) */
    uint8_t  tone; /* 1..6 */
} ViCharInfo;

/* Complete Vietnamese vowel table (12 bases x 6 tones = 72 entries) */
static const ViCharInfo k_vi_vowels[] = {
    /* a */
    {0x0041, 0x0061, 0x0061, 1}, {0x00C0, 0x00E0, 0x0061, 2}, {0x1EA2, 0x1EA3, 0x0061, 3},
    {0x00C3, 0x00E3, 0x0061, 4}, {0x00C1, 0x00E1, 0x0061, 5}, {0x1EA0, 0x1EA1, 0x0061, 6},
    /* ă */
    {0x0102, 0x0103, 0x0103, 1}, {0x1EB0, 0x1EB1, 0x0103, 2}, {0x1EB2, 0x1EB3, 0x0103, 3},
    {0x1EB4, 0x1EB5, 0x0103, 4}, {0x1EAE, 0x1EAF, 0x0103, 5}, {0x1EB6, 0x1EB7, 0x0103, 6},
    /* â */
    {0x00C2, 0x00E2, 0x00E2, 1}, {0x1EA6, 0x1EA7, 0x00E2, 2}, {0x1EA8, 0x1EA9, 0x00E2, 3},
    {0x1EAA, 0x1EAB, 0x00E2, 4}, {0x1EA4, 0x1EA5, 0x00E2, 5}, {0x1EAC, 0x1EAD, 0x00E2, 6},
    /* e */
    {0x0045, 0x0065, 0x0065, 1}, {0x00C8, 0x00E8, 0x0065, 2}, {0x1EBA, 0x1EBB, 0x0065, 3},
    {0x1EBC, 0x1EBD, 0x0065, 4}, {0x00C9, 0x00E9, 0x0065, 5}, {0x1EB8, 0x1EB9, 0x0065, 6},
    /* ê */
    {0x00CA, 0x00EA, 0x00EA, 1}, {0x1EC0, 0x1EC1, 0x00EA, 2}, {0x1EC2, 0x1EC3, 0x00EA, 3},
    {0x1EC4, 0x1EC5, 0x00EA, 4}, {0x1EBE, 0x1EBF, 0x00EA, 5}, {0x1EC6, 0x1EC7, 0x00EA, 6},
    /* i */
    {0x0049, 0x0069, 0x0069, 1}, {0x00CC, 0x00EC, 0x0069, 2}, {0x1EC8, 0x1EC9, 0x0069, 3},
    {0x0128, 0x0129, 0x0069, 4}, {0x00CD, 0x00ED, 0x0069, 5}, {0x1ECA, 0x1ECB, 0x0069, 6},
    /* o */
    {0x004F, 0x006F, 0x006F, 1}, {0x00D2, 0x00F2, 0x006F, 2}, {0x1ECE, 0x1ECF, 0x006F, 3},
    {0x00D5, 0x00F5, 0x006F, 4}, {0x00D3, 0x00F3, 0x006F, 5}, {0x1ECC, 0x1ECD, 0x006F, 6},
    /* ô */
    {0x00D4, 0x00F4, 0x00F4, 1}, {0x1ED2, 0x1ED3, 0x00F4, 2}, {0x1ED4, 0x1ED5, 0x00F4, 3},
    {0x1ED6, 0x1ED7, 0x00F4, 4}, {0x1ED0, 0x1ED1, 0x00F4, 5}, {0x1ED8, 0x1ED9, 0x00F4, 6},
    /* ơ */
    {0x01A0, 0x01A1, 0x01A1, 1}, {0x1EDC, 0x1EDD, 0x01A1, 2}, {0x1EDE, 0x1EDF, 0x01A1, 3},
    {0x1EE0, 0x1EE1, 0x01A1, 4}, {0x1EDA, 0x1EDB, 0x01A1, 5}, {0x1EE2, 0x1EE3, 0x01A1, 6},
    /* u */
    {0x0055, 0x0075, 0x0075, 1}, {0x00D9, 0x00F9, 0x0075, 2}, {0x1EE6, 0x1EE7, 0x0075, 3},
    {0x0168, 0x0169, 0x0075, 4}, {0x00DA, 0x00FA, 0x0075, 5}, {0x1EE4, 0x1EE5, 0x0075, 6},
    /* ư */
    {0x01AF, 0x01B0, 0x01B0, 1}, {0x1EEA, 0x1EEB, 0x01B0, 2}, {0x1EEC, 0x1EED, 0x01B0, 3},
    {0x1EEE, 0x1EEF, 0x01B0, 4}, {0x1EE8, 0x1EE9, 0x01B0, 5}, {0x1EF0, 0x1EF1, 0x01B0, 6},
    /* y */
    {0x0059, 0x0079, 0x0079, 1}, {0x1EF2, 0x1EF3, 0x0079, 2}, {0x1EF6, 0x1EF7, 0x0079, 3},
    {0x1EF8, 0x1EF9, 0x0079, 4}, {0x00DD, 0x00FD, 0x0079, 5}, {0x1EF4, 0x1EF5, 0x0079, 6},
};

static const size_t k_num_vi_vowels = sizeof(k_vi_vowels) / sizeof(k_vi_vowels[0]);

static uint32_t vi_tolower_cp(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + 32;
    if (cp == 0x0110) return 0x0111; /* Đ -> đ */
    for (size_t i = 0; i < k_num_vi_vowels; i++) {
        if (k_vi_vowels[i].upper == cp) return k_vi_vowels[i].lower;
    }
    return cp;
}

static int vi_is_alpha_cp(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return 1;
    if (cp == 0x0110 || cp == 0x0111) return 1; /* Đ, đ */
    for (size_t i = 0; i < k_num_vi_vowels; i++) {
        if (k_vi_vowels[i].lower == cp || k_vi_vowels[i].upper == cp) return 1;
    }
    return 0;
}

static uint32_t vi_compose_vowel(uint32_t base, uint8_t tone) {
    for (size_t i = 0; i < k_num_vi_vowels; i++) {
        if (k_vi_vowels[i].base == base && k_vi_vowels[i].tone == tone) {
            return k_vi_vowels[i].lower;
        }
    }
    return base;
}

static int vi_lookup_vowel(uint32_t cp, uint32_t *out_base, uint8_t *out_tone) {
    for (size_t i = 0; i < k_num_vi_vowels; i++) {
        if (k_vi_vowels[i].lower == cp) {
            *out_base = k_vi_vowels[i].base;
            *out_tone = k_vi_vowels[i].tone;
            return 1;
        }
    }
    return 0;
}

/* Decode UTF-8 into lowercase NFC codepoints (handles NFD combining marks for Vietnamese). */
static int utf8_to_lower_nfc_cps(const char *text, uint32_t *cps, int max_cps) {
    int count = 0;
    const char *p = text;
    while (*p != '\0') {
        uint32_t cp = 0;
        int n = utf8_decode(p, &cp);
        if (n <= 0) break;
        p += n;

        /* Handle NFD combining diacritics attached to the previous vowel */
        if (count > 0 && (cp == 0x0300 || cp == 0x0301 || cp == 0x0302 || cp == 0x0303 ||
                          cp == 0x0306 || cp == 0x0309 || cp == 0x031B || cp == 0x0323)) {
            uint32_t prev = cps[count - 1];
            uint32_t base = prev;
            uint8_t tone = 1;
            vi_lookup_vowel(prev, &base, &tone);

            if (cp == 0x0306 && base == 'a') base = 0x0103;       /* breve -> ă */
            else if (cp == 0x0302 && base == 'a') base = 0x00E2;  /* circumflex -> â */
            else if (cp == 0x0302 && base == 'e') base = 0x00EA;  /* -> ê */
            else if (cp == 0x0302 && base == 'o') base = 0x00F4;  /* -> ô */
            else if (cp == 0x031B && base == 'o') base = 0x01A1;  /* horn -> ơ */
            else if (cp == 0x031B && base == 'u') base = 0x01B0;  /* horn -> ư */
            else if (cp == 0x0300) tone = 2; /* huyền */
            else if (cp == 0x0309) tone = 3; /* hỏi */
            else if (cp == 0x0303) tone = 4; /* ngã */
            else if (cp == 0x0301) tone = 5; /* sắc */
            else if (cp == 0x0323) tone = 6; /* nặng */

            cps[count - 1] = vi_compose_vowel(base, tone);
            continue;
        }

        if (count >= max_cps) return -1;
        cps[count++] = vi_tolower_cp(cp);
    }
    return count;
}

/* ---- Dynamic-free String Builder ---- */

typedef struct {
    char *buf;
    int len;
    int cap;
    int overflow;
} StrBuf;

static void sb_append_str(StrBuf *sb, const char *s) {
    size_t slen = strlen(s);
    if (sb->len + (int)slen + 1 >= sb->cap) {
        sb->overflow = 1;
        return;
    }
    memcpy(sb->buf + sb->len, s, slen);
    sb->len += (int)slen;
    sb->buf[sb->len] = '\0';
}

static void sb_append_cp(StrBuf *sb, uint32_t cp) {
    char tmp[8];
    int n = utf8_encode(cp, tmp);
    tmp[n] = '\0';
    sb_append_str(sb, tmp);
}

static int sb_ends_with_space(const StrBuf *sb) {
    return (sb->len == 0) || (sb->buf[sb->len - 1] == ' ');
}

/* ---- Vietnamese Number Expansion (1:1 with python/g2p_vi.py) ---- */

static const char *k_digits[10] = {
    "không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"
};

static void append_word(StrBuf *sb, const char *w) {
    if (!sb_ends_with_space(sb)) sb_append_str(sb, " ");
    sb_append_str(sb, w);
}

static void read_three_digits(StrBuf *sb, uint64_t n, int show_zero_hundred) {
    uint64_t hundreds = n / 100;
    uint64_t tens = (n / 10) % 10;
    uint64_t ones = n % 10;

    if (hundreds > 0 || show_zero_hundred) {
        append_word(sb, k_digits[hundreds]);
        append_word(sb, "trăm");
        if (tens == 0 && ones > 0) {
            append_word(sb, "lẻ");
        }
    }

    if (tens > 1) {
        append_word(sb, k_digits[tens]);
        append_word(sb, "mươi");
        if (ones == 1) append_word(sb, "mốt");
        else if (ones == 4) append_word(sb, "tư");
        else if (ones == 5) append_word(sb, "lăm");
        else if (ones > 0) append_word(sb, k_digits[ones]);
    } else if (tens == 1) {
        append_word(sb, "mười");
        if (ones == 5) append_word(sb, "lăm");
        else if (ones > 0) append_word(sb, k_digits[ones]);
    } else {
        if (ones > 0) append_word(sb, k_digits[ones]);
    }
}

static void number_to_words_vi(StrBuf *sb, uint64_t num) {
    if (num == 0) {
        append_word(sb, "không");
        return;
    }
    const uint64_t divisors[4] = {1000000000ULL, 1000000ULL, 1000ULL, 1ULL};
    const char *labels[4] = {"tỷ", "triệu", "nghìn", ""};
    int started = 0;
    for (int s = 0; s < 4; s++) {
        uint64_t chunk = num / divisors[s];
        num %= divisors[s];
        if (chunk > 0) {
            read_three_digits(sb, chunk, started);
            if (labels[s][0] != '\0') append_word(sb, labels[s]);
            started = 1;
        }
    }
}

/* ---- Vietnamese Text Normalization ---- */

static int is_ascii_digit(uint32_t cp) {
    return cp >= '0' && cp <= '9';
}

/* Shared UTF-8 normalization & word splitting (1:1 parity with normalize_vietnamese_text in python/g2p_vi.py). */
static int normalize_text_to_words(const char *text, char **out_buf, char ***out_words, int *out_n_words) {
    int max_cps = (int)strlen(text) + 16;
    uint32_t *cps = (uint32_t *)malloc((size_t)max_cps * sizeof(uint32_t));
    if (!cps) return -1;
    int n_cps = utf8_to_lower_nfc_cps(text, cps, max_cps);
    if (n_cps < 0) { free(cps); return -1; }

    int norm_cap = n_cps * 16 + 256;
    char *norm_buf = (char *)malloc((size_t)norm_cap);
    if (!norm_buf) { free(cps); return -1; }
    norm_buf[0] = '\0';
    StrBuf sb = {norm_buf, 0, norm_cap, 0};

    int i = 0;
    while (i < n_cps) {
        uint32_t cp = cps[i];

        if (is_ascii_digit(cp)) {
            int j = i;
            while (j < n_cps && is_ascii_digit(cps[j])) j++;
            int init_j = j;
            int grp_end = j;
            uint32_t grp_sep = 0;
            int total_digits = j - i;
            if (total_digits <= 3 && cps[i] != '0' && j < n_cps && (cps[j] == '.' || cps[j] == ',')) {
                uint32_t cand_sep = cps[j];
                int p = j;
                while (p + 3 < n_cps && cps[p] == cand_sep &&
                       is_ascii_digit(cps[p + 1]) && is_ascii_digit(cps[p + 2]) && is_ascii_digit(cps[p + 3]) &&
                       (p + 4 >= n_cps || !is_ascii_digit(cps[p + 4]))) {
                    p += 4;
                    total_digits += 3;
                }
                if (p > j) {
                    grp_end = p;
                    grp_sep = cand_sep;
                }
            }
            j = grp_end;
            if (total_digits <= 12) {
                uint64_t val = 0;
                for (int k = i; k < grp_end; k++) {
                    if (cps[k] != '.' && cps[k] != ',') val = val * 10ULL + (uint64_t)(cps[k] - '0');
                }
                number_to_words_vi(&sb, val);
                if (j + 1 < n_cps && (cps[j] == ',' || cps[j] == '.') &&
                    (grp_end == init_j || cps[j] != grp_sep) &&
                    is_ascii_digit(cps[j + 1])) {
                    int k = j + 1;
                    while (k < n_cps && is_ascii_digit(cps[k])) k++;
                    append_word(&sb, "phẩy");
                    for (int m = j + 1; m < k; m++) {
                        append_word(&sb, k_digits[cps[m] - '0']);
                    }
                    j = k;
                }
                sb_append_str(&sb, " ");
            } else {
                for (int k = i; k < grp_end; k++) {
                    if (cps[k] != '.' && cps[k] != ',') append_word(&sb, k_digits[cps[k] - '0']);
                }
                sb_append_str(&sb, " ");
            }
            i = j;
            continue;
        }

        if (cp == '-' && i + 1 < n_cps && is_ascii_digit(cps[i + 1])) {
            int allow_neg = (i == 0);
            if (!allow_neg) {
                uint32_t prev = cps[i - 1];
                allow_neg = (prev == ' ' || prev == '\t' || prev == '\r' || prev == '\n' ||
                             prev == '(' || prev == ',' || prev == ';' || prev == ':');
            }
            if (allow_neg) {
                sb_append_str(&sb, " âm ");
                i++;
                continue;
            }
        }

        if (cp == '%') {
            sb_append_str(&sb, " phần trăm ");
            i++;
            continue;
        }
        if (cp == 0x0111) { /* đ */
            int prev_space = sb_ends_with_space(&sb);
            int next_alpha = (i + 1 < n_cps) && vi_is_alpha_cp(cps[i + 1]);
            if (prev_space && !next_alpha) {
                sb_append_str(&sb, " đồng ");
                i++;
                continue;
            }
        }
        if (cp == ',' || cp == ';' || cp == ':') {
            sb_append_str(&sb, " , ");
            i++;
            continue;
        }
        if (cp == '.' || cp == '!' || cp == '?' || cp == '\n') {
            sb_append_str(&sb, " . ");
            i++;
            continue;
        }
        if (cp == '-' || cp == '/' || cp == '(' || cp == ')' || cp == '"' || cp == '\'' ||
            cp == 0x201C || cp == 0x201D || cp == 0x2018 || cp == 0x2019 ||
            cp == 0x2013 || cp == 0x2014 || cp == '\t' || cp == '\r' || cp == ' ') {
            if (!sb_ends_with_space(&sb)) sb_append_str(&sb, " ");
            i++;
            continue;
        }

        sb_append_cp(&sb, cp);
        i++;
    }

    free(cps);
    if (sb.overflow) { free(norm_buf); return -1; }

    int max_words = sb.len / 2 + 16;
    char **words = (char **)malloc((size_t)max_words * sizeof(char *));
    if (!words) { free(norm_buf); return -1; }
    int n_words = 0;

    char *p = norm_buf;
    while (*p != '\0') {
        while (*p == ' ') p++;
        if (*p == '\0') break;
        if (n_words < max_words) words[n_words++] = p;
        while (*p != '\0' && *p != ' ') p++;
        if (*p == ' ') { *p = '\0'; p++; }
    }

    *out_buf = norm_buf;
    *out_words = words;
    *out_n_words = n_words;
    return 0;
}

/* ============================================================================
 * VietTTS-C99 Rounded-Nucleus Phonemic G2P (v8/v9; 1:1 parity with python/g2p_vi_v6.py)
 * ============================================================================ */

typedef struct {
    const char *raw;
    int canon_id;
} StrIdEntry;

static const StrIdEntry k_v5_raw_onsets[] = {
    {"ngh", 8 + 14}, {"ch", 8 + 1}, {"gh", 8 + 5}, {"gi", 8 + 6}, {"kh", 8 + 10},
    {"ng",  8 + 14}, {"nh", 8 + 15}, {"ph", 8 + 17}, {"qu", 8 + 18}, {"th", 8 + 22}, {"tr", 8 + 23},
    {"b",   8 + 0},  {"c",  8 + 9}, {"d",  8 + 2}, {"\xC4\x91", 8 + 3}, {"g", 8 + 5}, {"h", 8 + 7},
    {"k",   8 + 9},  {"l",  8 + 11}, {"m", 8 + 12}, {"n", 8 + 13}, {"p", 8 + 16}, {"r", 8 + 19},
    {"s",   8 + 20}, {"t",  8 + 21}, {"v", 8 + 24}, {"x", 8 + 26}, {"f", 8 + 4}, {"j", 8 + 8},
    {"w",   8 + 25}, {"z",  8 + 27},
};
static const int k_v5_num_raw_onsets = (int)(sizeof(k_v5_raw_onsets) / sizeof(k_v5_raw_onsets[0]));

static const StrIdEntry k_v5_raw_codas[] = {
    {"ch", 36 + 1}, {"ng", 36 + 4}, {"nh", 36 + 5},
    {"c",  36 + 0}, {"k",  36 + 0}, {"m",  36 + 2},
    {"n",  36 + 3}, {"p",  36 + 6}, {"t",  36 + 7},
};
static const int k_v5_num_raw_codas = (int)(sizeof(k_v5_raw_codas) / sizeof(k_v5_raw_codas[0]));
#define V5_CODA_GLIDE_I (36 + 8)
#define V5_CODA_GLIDE_U (36 + 9)

typedef struct {
    const char *raw;
    int nuc_idx;
    int glide_id; /* 0 if none */
} RhymeVowelEntry;

static const RhymeVowelEntry k_v6_rhyme_vowels[] = {
    /* Rounded / labialized nuclei: 14=oa, 15=oă, 16=oe, 17=uâ, 18=uê, 19=uy, 20=uyê, 21=uơ */
    {"oai", 14, V5_CODA_GLIDE_I},
    {"oay", 15, V5_CODA_GLIDE_I},
    {"oao", 14, V5_CODA_GLIDE_U},
    {"oau", 15, V5_CODA_GLIDE_U},
    {"oeo", 16, V5_CODA_GLIDE_U},
    {"u\xC3\xA2y", 17, V5_CODA_GLIDE_I}, /* uây */
    {"u\xC3\xA2u", 17, V5_CODA_GLIDE_U}, /* uâu */
    {"uy\xC3\xAA", 20, 0},               /* uyê */
    {"uya", 20, 0},
    {"uyu", 19, V5_CODA_GLIDE_U},
    {"oa", 14, 0},
    {"o\xC4\x83", 15, 0},                /* oă */
    {"oe", 16, 0},
    {"u\xC3\xA2", 17, 0},                /* uâ */
    {"u\xC3\xAA", 18, 0},                /* uê */
    {"uy", 19, 0},
    {"u\xC6\xA1", 21, 0},                /* uơ */
    /* Plain triphthongs & diphthongs */
    {"i\xC3\xAAu", 11, V5_CODA_GLIDE_U},           /* iêu */
    {"y\xC3\xAAu", 11, V5_CODA_GLIDE_U},           /* yêu */
    {"u\xC3\xB4i", 12, V5_CODA_GLIDE_I},           /* uôi */
    {"\xC6\xB0\xC6\xA1i", 13, V5_CODA_GLIDE_I},    /* ươi */
    {"\xC6\xB0\xC6\xA1u", 13, V5_CODA_GLIDE_U},    /* ươu */
    {"i\xC3\xAA", 11, 0}, {"y\xC3\xAA", 11, 0}, {"ia", 11, 0}, {"ya", 11, 0},
    {"u\xC3\xB4", 12, 0}, {"ua", 12, 0},
    {"\xC6\xB0\xC6\xA1", 13, 0}, {"\xC6\xB0" "a", 13, 0},
    {"ai", 0, V5_CODA_GLIDE_I},
    {"ay", 1, V5_CODA_GLIDE_I},
    {"ao", 0, V5_CODA_GLIDE_U},
    {"au", 1, V5_CODA_GLIDE_U},
    {"\xC3\xA2u", 2, V5_CODA_GLIDE_U},  /* âu */
    {"\xC3\xA2y", 2, V5_CODA_GLIDE_I},  /* ây */
    {"eo", 3, V5_CODA_GLIDE_U},
    {"\xC3\xAAu", 4, V5_CODA_GLIDE_U},  /* êu */
    {"iu", 5, V5_CODA_GLIDE_U},
    {"yu", 5, V5_CODA_GLIDE_U},
    {"oi", 6, V5_CODA_GLIDE_I},
    {"\xC3\xB4i", 7, V5_CODA_GLIDE_I},  /* ôi */
    {"\xC6\xA1i", 8, V5_CODA_GLIDE_I},  /* ơi */
    {"ui", 9, V5_CODA_GLIDE_I},
    {"\xC6\xB0i", 10, V5_CODA_GLIDE_I}, /* ưi */
    {"\xC6\xB0u", 10, V5_CODA_GLIDE_U}, /* ưu */
    /* Monophthongs */
    {"a", 0, 0},
    {"\xC4\x83", 1, 0},  /* ă */
    {"\xC3\xA2", 2, 0},  /* â */
    {"e", 3, 0},
    {"\xC3\xAA", 4, 0},  /* ê */
    {"i", 5, 0}, {"y", 5, 0},
    {"o", 6, 0},
    {"\xC3\xB4", 7, 0},  /* ô */
    {"\xC6\xA1", 8, 0},  /* ơ */
    {"u", 9, 0},
    {"\xC6\xB0", 10, 0}, /* ư */
};
static const int k_v6_num_rhyme_vowels = (int)(sizeof(k_v6_rhyme_vowels) / sizeof(k_v6_rhyme_vowels[0]));

static int str_in_list(const char *s, const char *const *list, int n) {
    for (int i = 0; i < n; i++) {
        if (strcmp(s, list[i]) == 0) return 1;
    }
    return 0;
}

static int parse_syllable_v6_c(const char *word, int32_t *out, int max_out) {
    char toneless[128];
    int tlen = 0;
    int tone = 1;
    const char *wp = word;
    while (*wp != '\0') {
        uint32_t cp = 0;
        int n = utf8_decode(wp, &cp);
        if (n <= 0) break;
        wp += n;
        uint32_t base = cp;
        uint8_t t = 1;
        if (vi_lookup_vowel(cp, &base, &t)) {
            if (t != 1) tone = (int)t;
            cp = base;
        }
        char enc[8];
        int en = utf8_encode(cp, enc);
        if (tlen + en + 1 >= (int)sizeof(toneless)) return 0;
        memcpy(toneless + tlen, enc, (size_t)en);
        tlen += en;
    }
    toneless[tlen] = '\0';
    if (tlen == 0) return 0;

    int onset_id = 0;
    const char *rest = toneless;
    for (int i = 0; i < k_v5_num_raw_onsets; i++) {
        size_t len = strlen(k_v5_raw_onsets[i].raw);
        if (strncmp(toneless, k_v5_raw_onsets[i].raw, len) == 0) {
            onset_id = k_v5_raw_onsets[i].canon_id;
            rest = toneless + len;
            break;
        }
    }

    char rest_buf[144];
    if (onset_id == (8 + 6)) { /* gi */
        int is_coda_only = (rest[0] == '\0');
        if (!is_coda_only) {
            for (int i = 0; i < k_v5_num_raw_codas; i++) {
                if (strcmp(rest, k_v5_raw_codas[i].raw) == 0) { is_coda_only = 1; break; }
            }
        }
        int starts_ecirc = ((unsigned char)rest[0] == 0xC3 && (unsigned char)rest[1] == 0xAA);
        if (is_coda_only || starts_ecirc) {
            snprintf(rest_buf, sizeof(rest_buf), "i%s", rest);
            rest = rest_buf;
        }
    }

    char qu_buf[144];
    if (onset_id == (8 + 18) && rest[0] != '\0') { /* qu -> k + rounded nucleus */
        char tent_v[128];
        size_t rlen = strlen(rest);
        if (rlen >= sizeof(tent_v)) rlen = sizeof(tent_v) - 1;
        memcpy(tent_v, rest, rlen);
        tent_v[rlen] = '\0';
        for (int i = 0; i < k_v5_num_raw_codas; i++) {
            size_t clen = strlen(k_v5_raw_codas[i].raw);
            if (rlen > clen && strcmp(rest + rlen - clen, k_v5_raw_codas[i].raw) == 0) {
                tent_v[rlen - clen] = '\0';
                break;
            }
        }
        static const char *const k_qu_o[] = {"a", "ai", "ao", "au", "ay", "\xC4\x83", "e", "eo"};
        static const char *const k_qu_u[] = {
            "\xC3\xA2", "\xC3\xA2y", "\xC3\xA2u", "\xC3\xAA", "i", "y",
            "y\xC3\xAA", "ya", "yu", "\xC6\xA1", "\xC3\xB4"
        };
        if (str_in_list(tent_v, k_qu_o, (int)(sizeof(k_qu_o) / sizeof(k_qu_o[0])))) {
            onset_id = 8 + 9; /* k */
            snprintf(qu_buf, sizeof(qu_buf), "o%s", rest);
            rest = qu_buf;
        } else if (str_in_list(tent_v, k_qu_u, (int)(sizeof(k_qu_u) / sizeof(k_qu_u[0])))) {
            onset_id = 8 + 9; /* k */
            if (rest[0] == 'i') {
                snprintf(qu_buf, sizeof(qu_buf), "uy%s", rest + 1);
            } else {
                snprintf(qu_buf, sizeof(qu_buf), "u%s", rest);
            }
            rest = qu_buf;
        } else if (strcmp(tent_v, "i\xC3\xAA") == 0) {
            onset_id = 8 + 9; /* k */
            snprintf(qu_buf, sizeof(qu_buf), "uy\xC3\xAA%s", rest + 3);
            rest = qu_buf;
        }
    }

    int coda_id = 0;
    char vowel_part[128];
    size_t rlen = strlen(rest);
    if (rlen >= sizeof(vowel_part)) rlen = sizeof(vowel_part) - 1;
    memcpy(vowel_part, rest, rlen);
    vowel_part[rlen] = '\0';

    for (int i = 0; i < k_v5_num_raw_codas; i++) {
        size_t clen = strlen(k_v5_raw_codas[i].raw);
        if (rlen > clen && strcmp(rest + rlen - clen, k_v5_raw_codas[i].raw) == 0) {
            coda_id = k_v5_raw_codas[i].canon_id;
            vowel_part[rlen - clen] = '\0';
            break;
        }
    }

    if (strcmp(vowel_part, "ui\xC3\xAA") == 0) {
        strcpy(vowel_part, "uy\xC3\xAA");
    }

    for (int i = 0; i < k_v6_num_rhyme_vowels; i++) {
        if (strcmp(vowel_part, k_v6_rhyme_vowels[i].raw) == 0) {
            int glide_id = k_v6_rhyme_vowels[i].glide_id;
            if (glide_id != 0 && coda_id != 0) break;
            int written = 0;
            if (onset_id > 0 && written < max_out) out[written++] = onset_id;
            if (written < max_out) out[written++] = 46 + k_v6_rhyme_vowels[i].nuc_idx * 6 + (tone - 1);
            int final_coda = (coda_id != 0) ? coda_id : glide_id;
            if (final_coda > 0 && written < max_out) out[written++] = final_coda;
            return written;
        }
    }

    /* Fallback ASCII letters (178..203) */
    int written = 0;
    const char *q = toneless;
    while (*q != '\0' && written < max_out) {
        uint32_t cp = 0;
        int n = utf8_decode(q, &cp);
        if (n <= 0) break;
        q += n;
        if (cp >= 'a' && cp <= 'z') {
            out[written++] = 178 + (int32_t)(cp - 'a');
        } else {
            out[written++] = VTTS_TOK_UNK;
        }
    }
    if (written == 0 && max_out > 0) out[written++] = VTTS_TOK_UNK;
    return written;
}

int vtts_text_to_ids_v7(const char *text, int32_t *out_ids, int max_ids, int add_blank) {
    if (!text || !out_ids || max_ids <= 0) return -1;

    char *norm_buf = NULL;
    char **words = NULL;
    int n_words = 0;
    if (normalize_text_to_words(text, &norm_buf, &words, &n_words) != 0) return -1;

    int tmp_cap = max_ids;
    int32_t *raw_ids = (int32_t *)malloc((size_t)tmp_cap * sizeof(int32_t));
    if (!raw_ids) { free(words); free(norm_buf); return -1; }
    int raw_len = 0;
    if (raw_len < tmp_cap) raw_ids[raw_len++] = VTTS_TOK_BOS;
    for (int w = 0; w < n_words; w++) {
        if (strcmp(words[w], ",") == 0) {
            if (raw_len < tmp_cap) raw_ids[raw_len++] = VTTS_TOK_COMMA;
            continue;
        }
        if (strcmp(words[w], ".") == 0) {
            if (raw_len < tmp_cap) raw_ids[raw_len++] = VTTS_TOK_PERIOD;
            continue;
        }
        raw_len += parse_syllable_v6_c(words[w], raw_ids + raw_len, tmp_cap - raw_len);
    }
    if (raw_len < tmp_cap) raw_ids[raw_len++] = VTTS_TOK_EOS;

    free(words);
    free(norm_buf);

    if (!add_blank) {
        if (raw_len > max_ids) { free(raw_ids); return -1; }
        memcpy(out_ids, raw_ids, (size_t)raw_len * sizeof(int32_t));
        free(raw_ids);
        return raw_len;
    }

    int out_len = raw_len * 2 + 1;
    if (out_len > max_ids) { free(raw_ids); return -1; }
    for (int k = 0; k < raw_len; k++) {
        out_ids[2 * k] = 0;
        out_ids[2 * k + 1] = raw_ids[k];
    }
    out_ids[2 * raw_len] = 0;
    free(raw_ids);
    return out_len;
}
