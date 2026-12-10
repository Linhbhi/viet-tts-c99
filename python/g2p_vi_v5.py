"""VietTTS-C99 v5 Phonemic Vietnamese G2P (Tone-Attached Nuclei, ZERO fake trailing TONE token).

1:1 exact parity with csrc/g2p_vi_v5.c, designed for VITS (n_vocab=256, add_blank=True):
  - Every Vietnamese syllable decomposes into real acoustic phonemes only:
      [ONSET?] [MEDIAL_W?] [NUCLEUS_WITH_TONE] [CODA_OR_GLIDE?]
  - 14 canonical vowel nuclei x 6 tones = 84 tone-attached vowel tokens (46..129).
  - Diphthongs/triphthongs decompose cleanly into base nucleus + semivowel glide coda (-i / -u),
    matching Vietnamese linguistics (vPhon / MFA):
      ai -> a + C_i | ay -> ă + C_i | ao -> a + C_u | au -> ă + C_u
      âu -> â + C_u | ây -> â + C_i | eo -> e + C_u | êu -> ê + C_u
      iu -> i + C_u | oi -> o + C_i | ôi -> ô + C_i | ơi -> ơ + C_i
      ui -> u + C_i | ưi -> ư + C_i | ưu -> ư + C_u
      iêu/yêu -> iê + C_u | uôi -> uô + C_i | ươi -> ươ + C_i | ươu -> ươ + C_u
  - Pure spelling duplicates merged phonetically: c=k, g=gh, ng=ngh, i=y, ia=iê, ua=uô, ưa=ươ.
  - Interleaved with VITS blank token 0: [0, BOS, 0, p1, 0, ..., 0, EOS, 0].
"""

from __future__ import annotations

from g2p_vi import VOWEL_TONE_MAP, _extract_tone, normalize_vietnamese_text

VOCAB_SIZE_V5 = 256

TOK_BLANK = 0
TOK_BOS = 1
TOK_EOS = 2
TOK_SP = 3
TOK_COMMA = 4
TOK_PERIOD = 5
TOK_UNK = 6
TOK_MEDIAL_W = 7

# Canonical onsets (8..35)
ONSETS_V5 = [
    "b", "ch", "d", "đ", "f", "g", "gi", "h", "j", "k", "kh", "l",
    "m", "n", "ng", "nh", "p", "ph", "qu", "r", "s", "t", "th", "tr",
    "v", "w", "x", "z",
]
ONSET_BASE_V5 = 8
ONSET_TO_ID_V5 = {s: ONSET_BASE_V5 + i for i, s in enumerate(ONSETS_V5)}

# Longest-first raw onset strings -> canonical onset key
_RAW_ONSETS = [
    ("ngh", "ng"), ("ch", "ch"), ("gh", "g"), ("gi", "gi"), ("kh", "kh"),
    ("ng", "ng"), ("nh", "nh"), ("ph", "ph"), ("qu", "qu"), ("th", "th"), ("tr", "tr"),
    ("b", "b"), ("c", "k"), ("d", "d"), ("đ", "đ"), ("g", "g"), ("h", "h"),
    ("k", "k"), ("l", "l"), ("m", "m"), ("n", "n"), ("p", "p"), ("r", "r"),
    ("s", "s"), ("t", "t"), ("v", "v"), ("x", "x"), ("f", "f"), ("j", "j"),
    ("w", "w"), ("z", "z"),
]

# Codas (36..45): 8 consonant codas + 2 semivowel glide codas (_i, _u)
CODAS_V5 = ["c", "ch", "m", "n", "ng", "nh", "p", "t", "_i", "_u"]
CODA_BASE_V5 = 36
CODA_TO_ID_V5 = {s: CODA_BASE_V5 + i for i, s in enumerate(CODAS_V5)}
_RAW_CODAS = [("ch", "ch"), ("ng", "ng"), ("nh", "nh"), ("c", "c"), ("k", "c"), ("m", "m"), ("n", "n"), ("p", "p"), ("t", "t")]

# 14 canonical nuclei x 6 tones = 84 tokens (46..129)
NUCLEI_V5 = ["a", "ă", "â", "e", "ê", "i", "o", "ô", "ơ", "u", "ư", "iê", "uô", "ươ"]
NUCLEUS_BASE_V5 = 46
NUCLEUS_TO_IDX_V5 = {s: i for i, s in enumerate(NUCLEI_V5)}

# Orthographic vowel cluster -> (canonical_nucleus, optional_glide_coda)
_RHYME_VOWEL_MAP: dict[str, tuple[str, str]] = {
    "iêu": ("iê", "_u"),
    "yêu": ("iê", "_u"),
    "uôi": ("uô", "_i"),
    "ươi": ("ươ", "_i"),
    "ươu": ("ươ", "_u"),
    "iê": ("iê", ""),
    "yê": ("iê", ""),
    "ia": ("iê", ""),
    "ya": ("iê", ""),
    "uô": ("uô", ""),
    "ua": ("uô", ""),
    "ươ": ("ươ", ""),
    "ưa": ("ươ", ""),
    "ai": ("a", "_i"),
    "ay": ("ă", "_i"),
    "ao": ("a", "_u"),
    "au": ("ă", "_u"),
    "âu": ("â", "_u"),
    "ây": ("â", "_i"),
    "eo": ("e", "_u"),
    "êu": ("ê", "_u"),
    "iu": ("i", "_u"),
    "yu": ("i", "_u"),
    "oi": ("o", "_i"),
    "ôi": ("ô", "_i"),
    "ơi": ("ơ", "_i"),
    "ui": ("u", "_i"),
    "ưi": ("ư", "_i"),
    "ưu": ("ư", "_u"),
    "a": ("a", ""),
    "ă": ("ă", ""),
    "â": ("â", ""),
    "e": ("e", ""),
    "ê": ("ê", ""),
    "i": ("i", ""),
    "y": ("i", ""),
    "o": ("o", ""),
    "ô": ("ô", ""),
    "ơ": ("ơ", ""),
    "u": ("u", ""),
    "ư": ("ư", ""),
}

# Fallback ASCII letters (130..155)
CHAR_BASE_V5 = 130


def nucleus_tone_id(nuc: str, tone: int) -> int:
    """tone in 1..6 -> token ID in 46..129."""
    return NUCLEUS_BASE_V5 + NUCLEUS_TO_IDX_V5[nuc] * 6 + (tone - 1)


def parse_syllable_v5(word: str) -> list[int]:
    toneless, tone = _extract_tone(word)
    if not toneless:
        return []

    onset = ""
    rest = toneless
    for raw_o, canon_o in _RAW_ONSETS:
        if toneless.startswith(raw_o):
            onset = canon_o
            rest = toneless[len(raw_o) :]
            break

    # Special rule for 'gi'
    if onset == "gi":
        if rest == "" or any(rest == rc for rc, _ in _RAW_CODAS):
            rest = "i" + rest
        elif rest.startswith("ê"):
            rest = "i" + rest

    # Medial /w/
    has_medial_w = False
    if onset != "qu" and len(rest) >= 2:
        first, second = rest[0], rest[1]
        if first == "o" and second in ("a", "ă", "e"):
            has_medial_w = True
            rest = rest[1:]
        elif first == "u" and second in ("â", "ê", "y", "ơ"):
            has_medial_w = True
            rest = rest[1:]

    # Consonant coda (longest-first)
    coda = ""
    vowel_part = rest
    for raw_c, canon_c in _RAW_CODAS:
        if len(rest) > len(raw_c) and rest.endswith(raw_c):
            coda = canon_c
            vowel_part = rest[: -len(raw_c)]
            break

    # Map vowel cluster -> (canonical_nucleus, optional_glide_coda)
    if vowel_part in _RHYME_VOWEL_MAP:
        nuc, glide = _RHYME_VOWEL_MAP[vowel_part]
        if glide and coda:
            # Rare invalid combo (e.g. loanword) -> fallback
            pass
        else:
            ids: list[int] = []
            if onset:
                ids.append(ONSET_TO_ID_V5[onset])
            if has_medial_w:
                ids.append(TOK_MEDIAL_W)
            ids.append(nucleus_tone_id(nuc, tone))
            final_coda = coda or glide
            if final_coda:
                ids.append(CODA_TO_ID_V5[final_coda])
            return ids

    # Fallback ASCII letters
    fb: list[int] = []
    for ch in toneless:
        if "a" <= ch <= "z":
            fb.append(CHAR_BASE_V5 + (ord(ch) - ord("a")))
        else:
            fb.append(TOK_UNK)
    return fb if fb else [TOK_UNK]


def intersperse_blank(ids: list[int], blank_id: int = TOK_BLANK) -> list[int]:
    out = [blank_id] * (len(ids) * 2 + 1)
    out[1::2] = ids
    return out


def text_to_ids_v5(text: str, add_blank: bool = True) -> list[int]:
    norm = normalize_vietnamese_text(text)
    ids: list[int] = [TOK_BOS]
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
        ids.extend(parse_syllable_v5(w))
        if idx + 1 < len(words) and words[idx + 1] not in (",", "."):
            ids.append(TOK_SP)
    ids.append(TOK_EOS)
    return intersperse_blank(ids, TOK_BLANK) if add_blank else ids


# Warm-start IPA mapping from Lessac's phoneme_id_map -> our Vietnamese v5 token IDs
LESSAC_WARMSTART_MAP: dict[int, str] = {
    TOK_BLANK: "_",
    TOK_BOS: "^",
    TOK_EOS: "$",
    TOK_SP: " ",
    TOK_COMMA: ",",
    TOK_PERIOD: ".",
    TOK_MEDIAL_W: "w",
    ONSET_TO_ID_V5["b"]: "b",
    ONSET_TO_ID_V5["ch"]: "t",
    ONSET_TO_ID_V5["d"]: "z",
    ONSET_TO_ID_V5["đ"]: "d",
    ONSET_TO_ID_V5["f"]: "f",
    ONSET_TO_ID_V5["g"]: "ɡ",
    ONSET_TO_ID_V5["gi"]: "z",
    ONSET_TO_ID_V5["h"]: "h",
    ONSET_TO_ID_V5["j"]: "j",
    ONSET_TO_ID_V5["k"]: "k",
    ONSET_TO_ID_V5["kh"]: "h",
    ONSET_TO_ID_V5["l"]: "l",
    ONSET_TO_ID_V5["m"]: "m",
    ONSET_TO_ID_V5["n"]: "n",
    ONSET_TO_ID_V5["ng"]: "ŋ",
    ONSET_TO_ID_V5["nh"]: "n",
    ONSET_TO_ID_V5["p"]: "p",
    ONSET_TO_ID_V5["ph"]: "f",
    ONSET_TO_ID_V5["qu"]: "k",
    ONSET_TO_ID_V5["r"]: "ɹ",
    ONSET_TO_ID_V5["s"]: "ʃ",
    ONSET_TO_ID_V5["t"]: "t",
    ONSET_TO_ID_V5["th"]: "t",
    ONSET_TO_ID_V5["tr"]: "t",
    ONSET_TO_ID_V5["v"]: "v",
    ONSET_TO_ID_V5["w"]: "w",
    ONSET_TO_ID_V5["x"]: "s",
    ONSET_TO_ID_V5["z"]: "z",
    CODA_TO_ID_V5["c"]: "k",
    CODA_TO_ID_V5["ch"]: "k",
    CODA_TO_ID_V5["m"]: "m",
    CODA_TO_ID_V5["n"]: "n",
    CODA_TO_ID_V5["ng"]: "ŋ",
    CODA_TO_ID_V5["nh"]: "ŋ",
    CODA_TO_ID_V5["p"]: "p",
    CODA_TO_ID_V5["t"]: "t",
    CODA_TO_ID_V5["_i"]: "j",
    CODA_TO_ID_V5["_u"]: "w",
}

_NUC_TO_LESSAC_IPA = {
    "a": "a", "ă": "æ", "â": "ʌ", "e": "ɛ", "ê": "e", "i": "i",
    "o": "ɔ", "ô": "o", "ơ": "ə", "u": "u", "ư": "ʊ",
    "iê": "ɪ", "uô": "u", "ươ": "ə",
}
for _nuc, _ipa in _NUC_TO_LESSAC_IPA.items():
    for _t in range(1, 7):
        LESSAC_WARMSTART_MAP[nucleus_tone_id(_nuc, _t)] = _ipa


if __name__ == "__main__":
    for s in [
        "Xin chào Việt Nam! Hôm nay là ngày 9 tháng 12 năm 2026, trời mát mẻ và rất đẹp.",
        "Hiện nay vị trí của bàn thờ thường được đặt trong phòng riêng ở tầng trên cùng của nhà.",
        "Nguyễn Hoàng Quân đi học Toán ở Hà Nội, uống rượu hươu cười vui.",
    ]:
        ids = text_to_ids_v5(s, add_blank=False)
        print(s)
        print(f"  len(no_blank)={len(ids)}, len(with_blank)={len(ids)*2+1}, ids[:20]={ids[:20]}")
