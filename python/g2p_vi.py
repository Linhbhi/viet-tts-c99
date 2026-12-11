"""Deterministic Vietnamese Text Normalizer & G2P (1:1 parity with csrc/g2p_vi.c).

Decomposes every Vietnamese syllable into:
    [ONSET?] [MEDIAL?] [NUCLEUS] [CODA?] [TONE]
with fixed token IDs in [0, 159].
"""

from __future__ import annotations

import unicodedata

# --- Fixed Token ID Table (MUST match csrc/g2p_vi.h exactly) ---

TOK_PAD = 0
TOK_BOS = 1
TOK_EOS = 2
TOK_SP = 3
TOK_COMMA = 4
TOK_PERIOD = 5
TOK_UNK = 6
TOK_SIL = 7

# Tones: 8..13
TONE_BASE = 8  # T1=8 (ngang), T2=9 (huyen), T3=10 (hoi), T4=11 (nga), T5=12 (sac), T6=13 (nang)

# Onsets: 14..44 (checked longest-first during parsing)
ONSETS = [
    "ngh", "ch", "gh", "gi", "kh", "ng", "nh", "ph", "qu", "th", "tr",
    "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x",
    "f", "j", "w", "z",
]
ONSET_BASE = 14  # 14..44

# Medial /w/: 45
TOK_MEDIAL_W = 45

# Nuclei (toneless base forms after medial stripping): 46..85
NUCLEI = [
    # Triphthongs / 3-char nuclei
    "iêu", "yêu", "uôi", "ươi", "ươu",
    # Diphthongs / 2-char nuclei
    "iê", "yê", "ia", "ya", "uô", "ua", "ươ", "ưa",
    "ai", "ao", "au", "ay", "âu", "ây", "eo", "êu", "iu",
    "oi", "ôi", "ơi", "ui", "ưi", "ưu", "yu",
    # Monophthongs / 1-char nuclei
    "a", "ă", "â", "e", "ê", "i", "o", "ô", "ơ", "u", "ư", "y",
]
NUCLEUS_BASE = 46  # 46..86

# Codas: 90..98 (checked longest-first)
CODAS = ["ch", "ng", "nh", "c", "k", "m", "n", "p", "t"]
CODA_BASE = 90  # 90..98

# Fallback ASCII letter tokens: 100..125 ('a'..'z')
CHAR_BASE = 100

VOCAB_SIZE = 160

ONSET_TO_ID = {s: ONSET_BASE + i for i, s in enumerate(ONSETS)}
NUCLEUS_TO_ID = {s: NUCLEUS_BASE + i for i, s in enumerate(NUCLEI)}
CODA_TO_ID = {s: CODA_BASE + i for i, s in enumerate(CODAS)}

ID_TO_TOKEN: dict[int, str] = {
    TOK_PAD: "<PAD>",
    TOK_BOS: "<BOS>",
    TOK_EOS: "<EOS>",
    TOK_SP: "<SP>",
    TOK_COMMA: "<COMMA>",
    TOK_PERIOD: "<PERIOD>",
    TOK_UNK: "<UNK>",
    TOK_SIL: "<SIL>",
    TOK_MEDIAL_W: "M_W",
}
for i in range(6):
    ID_TO_TOKEN[TONE_BASE + i] = f"T{i + 1}"
for s, idx in ONSET_TO_ID.items():
    ID_TO_TOKEN[idx] = f"O_{s}"
for s, idx in NUCLEUS_TO_ID.items():
    ID_TO_TOKEN[idx] = f"N_{s}"
for s, idx in CODA_TO_ID.items():
    ID_TO_TOKEN[idx] = f"C_{s}"
for i in range(26):
    ID_TO_TOKEN[CHAR_BASE + i] = f"L_{chr(ord('a') + i)}"

# --- Tone stripping table (NFC precomposed Vietnamese vowels -> (base_vowel, tone 1..6)) ---
_TONE_ROWS = [
    ("a", "à", "ả", "ã", "á", "ạ"),
    ("ă", "ằ", "ẳ", "ẵ", "ắ", "ặ"),
    ("â", "ầ", "ẩ", "ẫ", "ấ", "ậ"),
    ("e", "è", "ẻ", "ẽ", "é", "ẹ"),
    ("ê", "ề", "ể", "ễ", "ế", "ệ"),
    ("i", "ì", "ỉ", "ĩ", "í", "ị"),
    ("o", "ò", "ỏ", "õ", "ó", "ọ"),
    ("ô", "ồ", "ổ", "ỗ", "ố", "ộ"),
    ("ơ", "ờ", "ở", "ỡ", "ớ", "ợ"),
    ("u", "ù", "ủ", "ũ", "ú", "ụ"),
    ("ư", "ừ", "ử", "ữ", "ứ", "ự"),
    ("y", "ỳ", "ỷ", "ỹ", "ý", "ỵ"),
]

VOWEL_TONE_MAP: dict[str, tuple[str, int]] = {}
for row in _TONE_ROWS:
    base = row[0]
    for tone_idx, ch in enumerate(row):
        VOWEL_TONE_MAP[ch] = (base, tone_idx + 1)

# --- Vietnamese Number Reading (exact match with C99) ---
_DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]


def _read_three_digits(n: int, show_zero_hundred: bool) -> list[str]:
    out: list[str] = []
    hundreds = n // 100
    tens = (n // 10) % 10
    ones = n % 10

    if hundreds > 0 or show_zero_hundred:
        out.append(_DIGITS[hundreds])
        out.append("trăm")
        if tens == 0 and ones > 0:
            out.append("lẻ")

    if tens > 1:
        out.append(_DIGITS[tens])
        out.append("mươi")
        if ones == 1:
            out.append("mốt")
        elif ones == 4:
            out.append("tư")
        elif ones == 5:
            out.append("lăm")
        elif ones > 0:
            out.append(_DIGITS[ones])
    elif tens == 1:
        out.append("mười")
        if ones == 5:
            out.append("lăm")
        elif ones > 0:
            out.append(_DIGITS[ones])
    else:
        if ones > 0:
            out.append(_DIGITS[ones])
    return out


def number_to_words_vi(num: int) -> str:
    if num == 0:
        return "không"
    parts: list[str] = []
    if num < 0:
        parts.append("âm")
        num = -num

    scales = [
        (1_000_000_000, "tỷ"),
        (1_000_000, "triệu"),
        (1_000, "nghìn"),
        (1, ""),
    ]
    started = False
    for divisor, label in scales:
        chunk = num // divisor
        num %= divisor
        if chunk > 0:
            parts.extend(_read_three_digits(chunk, started))
            if label:
                parts.append(label)
            started = True
    return " ".join(parts)


def normalize_vietnamese_text(text: str) -> str:
    """Normalize UTF-8 NFC, lowercase, expand numbers/units, keep core punctuation."""
    s = unicodedata.normalize("NFC", text).lower()
    out: list[str] = []
    i = 0
    n = len(s)

    while i < n:
        ch = s[i]
        # Digits -> Vietnamese words (supports thousands '.' / ',' grouping and decimal ',' / '.')
        if "0" <= ch <= "9":
            j = i
            while j < n and "0" <= s[j] <= "9":
                j += 1
            init_j = j
            grp_end = j
            grp_sep = ""
            total_digits = j - i
            if total_digits <= 3 and s[i] != "0" and j < n and s[j] in (".", ","):
                cand_sep = s[j]
                p = j
                while (
                    p + 3 < n
                    and s[p] == cand_sep
                    and "0" <= s[p + 1] <= "9"
                    and "0" <= s[p + 2] <= "9"
                    and "0" <= s[p + 3] <= "9"
                    and (p + 4 >= n or not ("0" <= s[p + 4] <= "9"))
                ):
                    p += 4
                    total_digits += 3
                if p > j:
                    grp_end = p
                    grp_sep = cand_sep
            num_str = "".join(c for c in s[i:grp_end] if c != "." and c != ",")
            j = grp_end
            # Limit to 12 digits to stay within uint64/int64 safely
            if len(num_str) <= 12:
                if out and out[-1] != " ":
                    out.append(" ")
                out.append(number_to_words_vi(int(num_str)))
                # Check decimal part: ',' or '.' (when not already thousands-grouped with that same separator) followed by digits
                if (
                    j + 1 < n
                    and s[j] in (",", ".")
                    and (grp_end == init_j or s[j] != grp_sep)
                    and "0" <= s[j + 1] <= "9"
                ):
                    k = j + 1
                    while k < n and "0" <= s[k] <= "9":
                        k += 1
                    dec_str = s[j + 1 : k]
                    out.append(" phẩy")
                    for dch in dec_str:
                        out.append(" " + _DIGITS[ord(dch) - ord("0")])
                    j = k
                out.append(" ")
            else:
                if out and out[-1] != " ":
                    out.append(" ")
                for dch in num_str:
                    out.append(_DIGITS[ord(dch) - ord("0")] + " ")
            i = j
            continue

        if ch == "-" and i + 1 < n and "0" <= s[i + 1] <= "9" and (
            i == 0 or s[i - 1] in (" ", "\t", "\r", "\n", "(", ",", ";", ":")
        ):
            out.append(" âm ")
            i += 1
            continue

        if ch == "%":
            out.append(" phần trăm ")
            i += 1
            continue
        if ch == "đ":
            # Check if standalone currency symbol (preceded by space/digit and not followed by letter)
            prev_is_space = (len(out) == 0) or (out[-1].endswith(" "))
            next_is_alpha = (i + 1 < n) and (s[i + 1].isalpha())
            if prev_is_space and not next_is_alpha:
                out.append(" đồng ")
                i += 1
                continue

        if ch in (",", ";", ":"):
            out.append(" , ")
            i += 1
            continue
        if ch in (".", "!", "?", "\n"):
            out.append(" . ")
            i += 1
            continue
        if ch in ("-", "/", "(", ")", '"', "'", "“", "”", "‘", "’", "–", "—", "\t", "\r"):
            out.append(" ")
            i += 1
            continue

        out.append(ch)
        i += 1

    # Collapse whitespace
    return " ".join("".join(out).split())


def _extract_tone(word: str) -> tuple[str, int]:
    """Strip tone mark from NFC lowercase word; return (toneless_str, tone 1..6)."""
    tone = 1
    chars: list[str] = []
    for ch in word:
        if ch in VOWEL_TONE_MAP:
            base, t = VOWEL_TONE_MAP[ch]
            chars.append(base)
            if t != 1:
                tone = t
        else:
            chars.append(ch)
    return "".join(chars), tone


def parse_syllable_to_ids(word: str) -> list[int]:
    """Convert a single lowercase NFC word into phoneme token IDs."""
    toneless, tone = _extract_tone(word)
    if not toneless:
        return []

    # 1. Match onset (longest-first)
    onset = ""
    rest = toneless
    for cand in ONSETS:
        if toneless.startswith(cand):
            onset = cand
            rest = toneless[len(cand) :]
            break

    # Special rule for 'gi':
    # - 'gi' alone or 'gi' + coda (e.g. 'gì', 'gìn', 'gít') -> onset='gi', nucleus starts with 'i'
    # - 'giê...' (e.g. 'giếng', 'giêng') -> onset='gi', rest='iê...'
    if onset == "gi":
        if rest == "" or rest in CODAS:
            rest = "i" + rest
        elif rest.startswith("ê"):
            rest = "i" + rest

    # 2. Match medial /w/ (when not already absorbed by 'qu')
    has_medial_w = False
    if onset != "qu" and len(rest) >= 2:
        first, second = rest[0], rest[1]
        if first == "o" and second in ("a", "ă", "e"):
            has_medial_w = True
            rest = rest[1:]
        elif first == "u" and second in ("â", "ê", "y", "ơ"):
            has_medial_w = True
            rest = rest[1:]

    # 3. Match coda from end (longest-first)
    coda = ""
    nucleus = rest
    for cand in CODAS:
        if len(rest) > len(cand) and rest.endswith(cand):
            coda = cand
            nucleus = rest[: -len(cand)]
            break

    # Validate nucleus
    if nucleus in NUCLEUS_TO_ID:
        ids: list[int] = []
        if onset:
            ids.append(ONSET_TO_ID[onset])
        if has_medial_w:
            ids.append(TOK_MEDIAL_W)
        ids.append(NUCLEUS_TO_ID[nucleus])
        if coda:
            ids.append(CODA_TO_ID[coda])
        ids.append(TONE_BASE + (tone - 1))
        return ids

    # Fallback: emit ASCII letter tokens (for foreign words / acronyms like 'cpu', 'wasm')
    fallback: list[int] = []
    for ch in toneless:
        if "a" <= ch <= "z":
            fallback.append(CHAR_BASE + (ord(ch) - ord("a")))
        else:
            fallback.append(TOK_UNK)
    return fallback if fallback else [TOK_UNK]


def text_to_ids(text: str, add_bos_eos: bool = True) -> list[int]:
    """Convert raw Vietnamese UTF-8 text to token IDs."""
    norm = normalize_vietnamese_text(text)
    ids: list[int] = [TOK_BOS] if add_bos_eos else []
    words = norm.split(" ") if norm else []

    for idx, w in enumerate(words):
        if not w:
            continue
        if w == ",":
            ids.append(TOK_COMMA)
            continue
        if w == ".":
            ids.append(TOK_PERIOD)
            continue

        syl_ids = parse_syllable_to_ids(w)
        ids.extend(syl_ids)

        # Insert <SP> between adjacent words (not before punctuation or end)
        if idx + 1 < len(words) and words[idx + 1] not in (",", "."):
            ids.append(TOK_SP)

    if add_bos_eos:
        ids.append(TOK_EOS)
    return ids


if __name__ == "__main__":
    samples = [
        "Xin chào Việt Nam! Hôm nay là ngày 8 tháng 12 năm 2026.",
        "Giá 150.000đ giảm 25,5%, giếng nước quê tôi thật mát.",
        "Nguyễn Hoàng Quân đi học Toán ở Hà Nội.",
    ]
    for s in samples:
        ids = text_to_ids(s)
        toks = [ID_TO_TOKEN.get(i, str(i)) for i in ids]
        print("IN :", s)
        print("NORM:", normalize_vietnamese_text(s))
        print("TOKS:", " ".join(toks[:30]), f"... (len={len(ids)})")
        print()
