"""VietTTS-C99 v6 Phonemic Vietnamese G2P (22 Tone-Attached Nuclei including all 8 Rounded/Labialized Nuclei).

Fixes ALL v5 articulation/lisp issues while staying 100% zero-dependency C99 (NO espeak-ng!):
  1. Eliminates the fragile standalone medial /w/ token between blanks (which caused tuệ->tệ, thuần->thần).
     All 8 Vietnamese rounded/labialized nuclei (oa, oă, oe, uâ, uê, uy, uyê, uơ) are first-class
     tone-attached vowel nuclei!
  2. Unifies qu- + vowel directly into onset 'k' + rounded nucleus (quá -> k + oa5, quân -> k + uâ1 + n,
     quyền -> k + uyê2 + n, quý -> k + uy5, que -> k + oe1, quơ -> k + uơ1, quốc -> k + uô5 + c).
  3. Preserves exact vowel length contrast (a vs ă, ơ vs â, o vs ô, e vs ê) and native Vietnamese
     IPA warm-start directly from rhasspy/piper-checkpoints vi_VN/vais1000/medium (90,000 Vietnamese steps!).
  4. Total vocab fits cleanly inside n_vocab = 256 (0..203 used), interleaved with VITS blank 0.

1:1 exact parity with vtts_text_to_ids_v6() in csrc/g2p_vi.c.
"""

from __future__ import annotations

from g2p_vi import _extract_tone, normalize_vietnamese_text

VOCAB_SIZE_V6 = 256

TOK_BLANK = 0
TOK_BOS = 1
TOK_EOS = 2
TOK_SP = 3
TOK_COMMA = 4
TOK_PERIOD = 5
TOK_UNK = 6

# Canonical onsets (8..35) — same IDs as v5 for clean alignment; 'qu' merged into 'k' + rounded nucleus
ONSETS_V6 = [
    "b", "ch", "d", "đ", "f", "g", "gi", "h", "j", "k", "kh", "l",
    "m", "n", "ng", "nh", "p", "ph", "qu", "r", "s", "t", "th", "tr",
    "v", "w", "x", "z",
]
ONSET_BASE_V6 = 8
ONSET_TO_ID_V6 = {s: ONSET_BASE_V6 + i for i, s in enumerate(ONSETS_V6)}

_RAW_ONSETS = [
    ("ngh", "ng"), ("ch", "ch"), ("gh", "g"), ("gi", "gi"), ("kh", "kh"),
    ("ng", "ng"), ("nh", "nh"), ("ph", "ph"), ("qu", "qu"), ("th", "th"), ("tr", "tr"),
    ("b", "b"), ("c", "k"), ("d", "d"), ("đ", "đ"), ("g", "g"), ("h", "h"),
    ("k", "k"), ("l", "l"), ("m", "m"), ("n", "n"), ("p", "p"), ("r", "r"),
    ("s", "s"), ("t", "t"), ("v", "v"), ("x", "x"), ("f", "f"), ("j", "j"),
    ("w", "w"), ("z", "z"),
]

# Codas (36..45): 8 consonant codas + 2 semivowel glide codas (_i, _u)
CODAS_V6 = ["c", "ch", "m", "n", "ng", "nh", "p", "t", "_i", "_u"]
CODA_BASE_V6 = 36
CODA_TO_ID_V6 = {s: CODA_BASE_V6 + i for i, s in enumerate(CODAS_V6)}
_RAW_CODAS = [
    ("ch", "ch"), ("ng", "ng"), ("nh", "nh"),
    ("c", "c"), ("k", "c"), ("m", "m"), ("n", "n"), ("p", "p"), ("t", "t"),
]

# 22 canonical nuclei x 6 tones = 132 tokens (46..177)
# 0..13: unrounded/plain nuclei; 14..21: rounded/labialized nuclei (/w/ fused directly into vowel!)
NUCLEI_V6 = [
    "a", "ă", "â", "e", "ê", "i", "o", "ô", "ơ", "u", "ư", "iê", "uô", "ươ",
    "oa", "oă", "oe", "uâ", "uê", "uy", "uyê", "uơ",
]
NUCLEUS_BASE_V6 = 46
NUCLEUS_TO_IDX_V6 = {s: i for i, s in enumerate(NUCLEI_V6)}

# Fallback ASCII letters (178..203)
CHAR_BASE_V6 = 178

# Orthographic vowel cluster (after onset & consonant coda extraction) -> (canonical_nucleus, optional_glide_coda)
_RHYME_VOWEL_MAP_V6: dict[str, tuple[str, str]] = {
    # Rounded / labialized triphthongs & diphthongs (medial /w/ fused!)
    "oai": ("oa", "_i"),
    "oay": ("oă", "_i"),
    "oao": ("oa", "_u"),
    "oau": ("oă", "_u"),
    "oeo": ("oe", "_u"),
    "uây": ("uâ", "_i"),
    "uâu": ("uâ", "_u"),
    "uyê": ("uyê", ""),
    "uya": ("uyê", ""),
    "uyu": ("uy", "_u"),
    "oa":  ("oa", ""),
    "oă":  ("oă", ""),
    "oe":  ("oe", ""),
    "uâ":  ("uâ", ""),
    "uê":  ("uê", ""),
    "uy":  ("uy", ""),
    "uơ":  ("uơ", ""),
    # Plain triphthongs & diphthongs
    "iêu": ("iê", "_u"),
    "yêu": ("iê", "_u"),
    "uôi": ("uô", "_i"),
    "ươi": ("ươ", "_i"),
    "ươu": ("ươ", "_u"),
    "iê":  ("iê", ""),
    "yê":  ("iê", ""),
    "ia":  ("iê", ""),
    "ya":  ("iê", ""),
    "uô":  ("uô", ""),
    "ua":  ("uô", ""),
    "ươ":  ("ươ", ""),
    "ưa":  ("ươ", ""),
    "ai":  ("a", "_i"),
    "ay":  ("ă", "_i"),
    "ao":  ("a", "_u"),
    "au":  ("ă", "_u"),
    "âu":  ("â", "_u"),
    "ây":  ("â", "_i"),
    "eo":  ("e", "_u"),
    "êu":  ("ê", "_u"),
    "iu":  ("i", "_u"),
    "yu":  ("i", "_u"),
    "oi":  ("o", "_i"),
    "ôi":  ("ô", "_i"),
    "ơi":  ("ơ", "_i"),
    "ui":  ("u", "_i"),
    "ưi":  ("ư", "_i"),
    "ưu":  ("ư", "_u"),
    # Monophthongs
    "a":   ("a", ""),
    "ă":   ("ă", ""),
    "â":   ("â", ""),
    "e":   ("e", ""),
    "ê":   ("ê", ""),
    "i":   ("i", ""),
    "y":   ("i", ""),
    "o":   ("o", ""),
    "ô":   ("ô", ""),
    "ơ":   ("ơ", ""),
    "u":   ("u", ""),
    "ư":   ("ư", ""),
}

# For onset 'qu', prepend 'u' or 'o' back onto the rhyme so qu+a -> k+oa, qu+â -> k+uâ, qu+y -> k+uy, qu+ô -> k+uô
_QU_PREPEND_O = {"a", "ai", "ao", "au", "ay", "ă", "e", "eo"}
_QU_PREPEND_U = {"â", "ây", "âu", "ê", "i", "y", "yê", "ya", "yu", "ơ", "ô"}


def nucleus_tone_id_v6(nuc: str, tone: int) -> int:
    """tone in 1..6 -> token ID in 46..177."""
    return NUCLEUS_BASE_V6 + NUCLEUS_TO_IDX_V6[nuc] * 6 + (tone - 1)


def parse_syllable_v6(word: str) -> list[int]:
    toneless, tone = _extract_tone(word)
    if not toneless:
        return []

    onset = ""
    rest = toneless
    for raw_o, canon_o in _RAW_ONSETS:
        if toneless.startswith(raw_o):
            onset = canon_o
            rest = toneless[len(raw_o):]
            break

    # Special rule for 'gi': gì -> gi+i, gìn -> gi+in, giêng -> gi+iêng
    if onset == "gi":
        if rest == "" or any(rest == rc for rc, _ in _RAW_CODAS):
            rest = "i" + rest
        elif rest.startswith("ê"):
            rest = "i" + rest

    # Special rule for 'qu': unify into onset 'k' + rounded nucleus (quá->k+oa, quân->k+uâ+n, quy->k+uy, quốc->k+uô+c)
    if onset == "qu" and rest:
        # Extract tentative coda to inspect vowel_part
        tent_v = rest
        for raw_c, _ in _RAW_CODAS:
            if len(rest) > len(raw_c) and rest.endswith(raw_c):
                tent_v = rest[:-len(raw_c)]
                break
        if tent_v in _QU_PREPEND_O:
            onset = "k"
            rest = "o" + rest
        elif tent_v in _QU_PREPEND_U:
            onset = "k"
            if rest.startswith("i"):
                rest = "uy" + rest[1:]
            else:
                rest = "u" + rest
        elif tent_v == "iê":
            onset = "k"
            rest = "uyê" + rest[2:]

    # Consonant coda (longest-first)
    coda = ""
    vowel_part = rest
    for raw_c, canon_c in _RAW_CODAS:
        if len(rest) > len(raw_c) and rest.endswith(raw_c):
            coda = canon_c
            vowel_part = rest[:-len(raw_c)]
            break

    # Orthographic quirk: 'o' + 'c'/'ng' after rounded 'u' or plain 'o' -> already in map;
    # 'uiê' (rare) -> 'uyê'
    if vowel_part == "uiê":
        vowel_part = "uyê"

    if vowel_part in _RHYME_VOWEL_MAP_V6:
        nuc, glide = _RHYME_VOWEL_MAP_V6[vowel_part]
        if not (glide and coda):
            ids: list[int] = []
            if onset:
                ids.append(ONSET_TO_ID_V6[onset])
            ids.append(nucleus_tone_id_v6(nuc, tone))
            final_coda = coda or glide
            if final_coda:
                ids.append(CODA_TO_ID_V6[final_coda])
            return ids

    # Fallback ASCII letters
    fb: list[int] = []
    for ch in toneless:
        if "a" <= ch <= "z":
            fb.append(CHAR_BASE_V6 + (ord(ch) - ord("a")))
        else:
            fb.append(TOK_UNK)
    return fb if fb else [TOK_UNK]


def intersperse_blank_v6(ids: list[int], blank_id: int = TOK_BLANK) -> list[int]:
    out = [blank_id] * (len(ids) * 2 + 1)
    out[1::2] = ids
    return out


def text_to_ids_v6(text: str, add_blank: bool = True, emit_space: bool = True) -> list[int]:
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
        ids.extend(parse_syllable_v6(w))
        if emit_space and idx + 1 < len(words) and words[idx + 1] not in (",", "."):
            ids.append(TOK_SP)
    ids.append(TOK_EOS)
    return intersperse_blank_v6(ids, TOK_BLANK) if add_blank else ids


def text_to_ids_v7(text: str, add_blank: bool = True) -> list[int]:
    """v7 Vietnamese G2P: rounded nuclei + add_blank=True + no intra-phrase TOK_SP."""
    return text_to_ids_v6(text, add_blank=add_blank, emit_space=False)


# Native Vietnamese compositional warm-start from rhasspy/piper-checkpoints vi_VN/vais1000/medium!
# Each entry maps v6 token ID -> list of (ipa_symbol_in_vais1000, weight) so embeddings sum to a
# rich, native Vietnamese starting point (real ɓ, ɗ, ʈ, c, x, ɣ, ŋ, ɲ, ʐ, ʂ, ɯ, ɤ, ɐ + tones 1..6!).
VAIS1000_WARMSTART_V6: dict[int, list[tuple[str, float]]] = {
    TOK_BLANK:  [("_", 1.0)],
    TOK_BOS:    [("^", 1.0)],
    TOK_EOS:    [("$", 1.0)],
    TOK_SP:     [(" ", 1.0)],
    TOK_COMMA:  [(",", 1.0)],
    TOK_PERIOD: [(".", 1.0)],
    ONSET_TO_ID_V6["b"]:  [("ɓ", 1.0)],
    ONSET_TO_ID_V6["ch"]: [("c", 0.7), ("ɕ", 0.3)],
    ONSET_TO_ID_V6["d"]:  [("z", 1.0)],
    ONSET_TO_ID_V6["đ"]:  [("ɗ", 1.0)],
    ONSET_TO_ID_V6["f"]:  [("f", 1.0)],
    ONSET_TO_ID_V6["g"]:  [("ɣ", 1.0)],
    ONSET_TO_ID_V6["gi"]: [("z", 1.0)],
    ONSET_TO_ID_V6["h"]:  [("h", 1.0)],
    ONSET_TO_ID_V6["j"]:  [("j", 1.0)],
    ONSET_TO_ID_V6["k"]:  [("k", 1.0)],
    ONSET_TO_ID_V6["kh"]: [("x", 1.0)],
    ONSET_TO_ID_V6["l"]:  [("l", 1.0)],
    ONSET_TO_ID_V6["m"]:  [("m", 1.0)],
    ONSET_TO_ID_V6["n"]:  [("n", 1.0)],
    ONSET_TO_ID_V6["ng"]: [("ŋ", 1.0)],
    ONSET_TO_ID_V6["nh"]: [("ɲ", 1.0)],
    ONSET_TO_ID_V6["p"]:  [("p", 1.0)],
    ONSET_TO_ID_V6["ph"]: [("f", 1.0)],
    ONSET_TO_ID_V6["qu"]: [("k", 0.6), ("w", 0.4)],
    ONSET_TO_ID_V6["r"]:  [("ʐ", 0.7), ("z", 0.3)],
    ONSET_TO_ID_V6["s"]:  [("ʂ", 0.7), ("s", 0.3)],
    ONSET_TO_ID_V6["t"]:  [("t", 1.0)],
    ONSET_TO_ID_V6["th"]: [("t", 0.55), ("ʰ", 0.45)],
    ONSET_TO_ID_V6["tr"]: [("ʈ", 0.7), ("c", 0.3)],
    ONSET_TO_ID_V6["v"]:  [("v", 1.0)],
    ONSET_TO_ID_V6["w"]:  [("w", 1.0)],
    ONSET_TO_ID_V6["x"]:  [("s", 1.0)],
    ONSET_TO_ID_V6["z"]:  [("z", 1.0)],
    CODA_TO_ID_V6["c"]:   [("k", 1.0)],
    CODA_TO_ID_V6["ch"]:  [("k", 0.6), ("c", 0.4)],
    CODA_TO_ID_V6["m"]:   [("m", 1.0)],
    CODA_TO_ID_V6["n"]:   [("n", 1.0)],
    CODA_TO_ID_V6["ng"]:  [("ŋ", 1.0)],
    CODA_TO_ID_V6["nh"]:  [("ɲ", 0.7), ("ŋ", 0.3)],
    CODA_TO_ID_V6["p"]:   [("p", 1.0)],
    CODA_TO_ID_V6["t"]:   [("t", 1.0)],
    CODA_TO_ID_V6["_i"]:  [("j", 1.0)],
    CODA_TO_ID_V6["_u"]:  [("w", 1.0)],
}

_NUC_TO_VAIS_IPA: dict[str, list[tuple[str, float]]] = {
    "a":   [("a", 0.7), ("ː", 0.3)],
    "ă":   [("ɐ", 0.8), ("a", 0.2)],
    "â":   [("ə", 0.8), ("ɤ", 0.2)],
    "e":   [("ɛ", 1.0)],
    "ê":   [("e", 1.0)],
    "i":   [("i", 1.0)],
    "o":   [("ɔ", 1.0)],
    "ô":   [("o", 1.0)],
    "ơ":   [("ɤ", 0.8), ("ə", 0.2)],
    "u":   [("u", 1.0)],
    "ư":   [("ɯ", 1.0)],
    "iê":  [("i", 0.55), ("ə", 0.45)],
    "uô":  [("u", 0.55), ("ə", 0.45)],
    "ươ":  [("ɯ", 0.55), ("ɤ", 0.45)],
    # Rounded/labialized nuclei: blend native 'w' + vowel!
    "oa":  [("w", 0.35), ("a", 0.65)],
    "oă":  [("w", 0.35), ("ɐ", 0.65)],
    "oe":  [("w", 0.35), ("ɛ", 0.65)],
    "uâ":  [("w", 0.35), ("ə", 0.65)],
    "uê":  [("w", 0.35), ("e", 0.65)],
    "uy":  [("w", 0.35), ("i", 0.65)],
    "uyê": [("w", 0.30), ("i", 0.35), ("ə", 0.35)],
    "uơ":  [("w", 0.35), ("ɤ", 0.65)],
}

# Tone modulation using vais1000's native Vietnamese tone digits ('1'..'6')
_TONE_IPA = {1: "1", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6"}
for _nuc, _parts in _NUC_TO_VAIS_IPA.items():
    for _t in range(1, 7):
        recipe = [(sym, w * 0.78) for sym, w in _parts] + [(_TONE_IPA[_t], 0.22)]
        VAIS1000_WARMSTART_V6[nucleus_tone_id_v6(_nuc, _t)] = recipe
