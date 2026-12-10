"""Export VietTTS-C99 v2 (2-Stage Acoustic + Vocos Vocoder) to a 64-byte-aligned .vtts v2 binary."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from export_bin import (
    ALIGN,
    DTYPE_FP32,
    DTYPE_INT8_PER_CH,
    FLAG_LN_FOLDED,
    VTTS_MAGIC,
    _align_up,
    fold_layer_scale,
    fold_layernorm_into_linear,
    quantize_int8_per_channel,
)

VTTS_VERSION_2 = 2


def prepare_folded_tensors_v2(raw: dict[str, np.ndarray], cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Fold LayerNorms and ConvNeXt residual scales for both Stage 1 (Acoustic) and Stage 2 (Vocos)."""
    mcfg = cfg["model"]
    n_enc = int(mcfg["n_enc_blocks"])
    n_ac_dec = int(mcfg["n_ac_dec_blocks"])
    n_voc = int(mcfg["n_voc_blocks"])

    out: dict[str, np.ndarray] = {}

    def get(k: str) -> np.ndarray:
        return raw[k].astype(np.float32)

    def squeeze_dw(arr: np.ndarray) -> np.ndarray:
        return arr[:, 0, :] if arr.ndim == 3 else arr

    # ---- Stage 1: Acoustic Model ----
    out["ac.emb.w"] = get("acoustic.emb.weight")

    for prefix_src, prefix_dst, count in (
        ("acoustic.enc", "ac.enc", n_enc),
        ("acoustic.dec", "ac.dec", n_ac_dec),
    ):
        for i in range(count):
            ps = f"{prefix_src}.{i}"
            pd = f"{prefix_dst}.{i}"
            out[f"{pd}.dw.w"] = squeeze_dw(get(f"{ps}.dw.weight"))
            out[f"{pd}.dw.b"] = get(f"{ps}.dw.bias")
            pw1_w, pw1_b = fold_layernorm_into_linear(
                get(f"{ps}.ln.weight"), get(f"{ps}.ln.bias"),
                get(f"{ps}.pw1.weight"), get(f"{ps}.pw1.bias"),
            )
            out[f"{pd}.pw1.w"] = pw1_w
            out[f"{pd}.pw1.b"] = pw1_b
            pw2_w, pw2_b = fold_layer_scale(
                get(f"{ps}.gamma"), get(f"{ps}.pw2.weight"), get(f"{ps}.pw2.bias")
            )
            out[f"{pd}.pw2.w"] = pw2_w
            out[f"{pd}.pw2.b"] = pw2_b

    for j in range(2):
        ps = f"acoustic.dur.blocks.{j}"
        pd = f"ac.dur.{j}"
        out[f"{pd}.dw.w"] = squeeze_dw(get(f"{ps}.dw.weight"))
        out[f"{pd}.dw.b"] = get(f"{ps}.dw.bias")
        pw_w, pw_b = fold_layernorm_into_linear(
            get(f"{ps}.ln.weight"), get(f"{ps}.ln.bias"),
            get(f"{ps}.pw.weight"), get(f"{ps}.pw.bias"),
        )
        out[f"{pd}.pw.w"] = pw_w
        out[f"{pd}.pw.b"] = pw_b

    out["ac.dur.proj.w"] = get("acoustic.dur.proj.weight")
    out["ac.dur.proj.b"] = get("acoustic.dur.proj.bias")
    out["ac.pos.w"] = get("acoustic.pos_proj.weight")
    out["ac.pos.b"] = get("acoustic.pos_proj.bias")

    mel_w, mel_b = fold_layernorm_into_linear(
        get("acoustic.final_ln.weight"), get("acoustic.final_ln.bias"),
        get("acoustic.mel_proj.weight"), get("acoustic.mel_proj.bias"),
    )
    out["ac.mel.w"] = mel_w
    out["ac.mel.b"] = mel_b

    # ---- Stage 2: Vocos Vocoder ----
    out["voc.in.w"] = get("vocoder.in_proj.weight")
    out["voc.in.b"] = get("vocoder.in_proj.bias")
    out["voc.in_dw.w"] = squeeze_dw(get("vocoder.in_dw.weight"))
    out["voc.in_dw.b"] = get("vocoder.in_dw.bias")
    out["voc.in_ln.w"] = get("vocoder.in_ln.weight")
    out["voc.in_ln.b"] = get("vocoder.in_ln.bias")

    for i in range(n_voc):
        ps = f"vocoder.blocks.{i}"
        pd = f"voc.{i}"
        out[f"{pd}.dw.w"] = squeeze_dw(get(f"{ps}.dw.weight"))
        out[f"{pd}.dw.b"] = get(f"{ps}.dw.bias")
        pw1_w, pw1_b = fold_layernorm_into_linear(
            get(f"{ps}.ln.weight"), get(f"{ps}.ln.bias"),
            get(f"{ps}.pw1.weight"), get(f"{ps}.pw1.bias"),
        )
        out[f"{pd}.pw1.w"] = pw1_w
        out[f"{pd}.pw1.b"] = pw1_b
        pw2_w, pw2_b = fold_layer_scale(
            get(f"{ps}.gamma"), get(f"{ps}.pw2.weight"), get(f"{ps}.pw2.bias")
        )
        out[f"{pd}.pw2.w"] = pw2_w
        out[f"{pd}.pw2.b"] = pw2_b

    head_w, head_b = fold_layernorm_into_linear(
        get("vocoder.final_ln.weight"), get("vocoder.final_ln.bias"),
        get("vocoder.head.weight"), get("vocoder.head.bias"),
    )
    out["voc.head.w"] = head_w
    out["voc.head.b"] = head_b

    return out


def _should_quantize_q8_v2(name: str, arr: np.ndarray) -> bool:
    if arr.ndim != 2:
        return False
    return (
        name.endswith(".pw1.w")
        or name.endswith(".pw2.w")
        or name.endswith(".pw.w")
        or name == "voc.head.w"
    )


def write_vtts_v2_binary(
    folded: dict[str, np.ndarray],
    cfg: dict[str, Any],
    out_path: str | Path,
    quant: str = "q8",
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    mcfg = cfg["model"]
    acfg = cfg["audio"]
    quant_type = DTYPE_INT8_PER_CH if quant == "q8" else DTYPE_FP32

    names = list(folded.keys())
    n_tensors = len(names)

    header_size = 64
    dir_entry_size = 64
    data_cursor = _align_up(header_size + n_tensors * dir_entry_size)

    entries: list[bytes] = []
    blobs: list[tuple[int, bytes]] = []

    for name in names:
        arr = np.ascontiguousarray(folded[name], dtype=np.float32)
        nb = name.encode("ascii")
        if len(nb) >= 28:
            raise ValueError(f"Tensor name too long: {name}")
        name_padded = nb + b"\x00" * (28 - len(nb))

        ndims = arr.ndim
        shape = [1, 1, 1]
        for k in range(ndims):
            shape[k] = int(arr.shape[k])

        if quant_type == DTYPE_INT8_PER_CH and _should_quantize_q8_v2(name, arr):
            q_arr, scales = quantize_int8_per_channel(arr)
            q_bytes = q_arr.tobytes()
            s_bytes = scales.tobytes()

            data_offset = _align_up(data_cursor)
            blobs.append((data_offset, q_bytes))
            data_cursor = data_offset + len(q_bytes)

            scale_offset = _align_up(data_cursor)
            blobs.append((scale_offset, s_bytes))
            data_cursor = scale_offset + len(s_bytes)
            dtype_code = DTYPE_INT8_PER_CH
        else:
            raw_bytes = arr.tobytes()
            data_offset = _align_up(data_cursor)
            blobs.append((data_offset, raw_bytes))
            data_cursor = data_offset + len(raw_bytes)
            scale_offset = 0
            dtype_code = DTYPE_FP32

        entry = struct.pack(
            "<28s5I2Q",
            name_padded, dtype_code, ndims, shape[0], shape[1], shape[2], data_offset, scale_offset
        )
        assert len(entry) == 64
        entries.append(entry)

    # Header v2 (64 bytes = 4s + 15I):
    # magic, version=2, quant_type, flags, sample_rate, n_fft, hop_length, n_mels,
    # vocab_size, d_acoustic, d_vocoder, mlp_expansion, n_enc_blocks, n_ac_dec_blocks, n_voc_blocks, n_tensors
    # Wait: that's 1 + 15 = 16 fields -> 4 + 60 = 64 bytes! (conv_kernel=7, dur_kernel=3 fixed in v2 or packed!)
    # Let's pack conv_kernel (low 16 bits) + dur_kernel (high 16 bits) into flags/extra? No, let's check count:
    # Field 0: magic (4s)
    # 1: version=2
    # 2: quant_type
    # 3: sample_rate
    # 4: n_fft
    # 5: hop_length
    # 6: n_mels
    # 7: vocab_size
    # 8: d_acoustic
    # 9: d_vocoder
    # 10: mlp_expansion
    # 11: n_enc_blocks
    # 12: n_ac_dec_blocks
    # 13: n_voc_blocks
    # 14: kernels_packed = (conv_kernel & 0xFFFF) | ((dur_kernel & 0xFFFF) << 16)
    # 15: n_tensors
    # Total = 4 + 15*4 = 64 bytes! Exact!
    conv_k = int(mcfg.get("conv_kernel_size", 7))
    dur_k = int(mcfg.get("dur_kernel_size", 3))
    kernels_packed = (conv_k & 0xFFFF) | ((dur_k & 0xFFFF) << 16)

    header = struct.pack(
        "<4s15I",
        VTTS_MAGIC,
        VTTS_VERSION_2,
        quant_type,
        int(acfg["sample_rate"]),
        int(acfg["n_fft"]),
        int(acfg["hop_length"]),
        int(acfg["n_mels"]),
        int(mcfg["vocab_size"]),
        int(mcfg["d_acoustic"]),
        int(mcfg["d_vocoder"]),
        int(mcfg.get("mlp_expansion", 3)),
        int(mcfg["n_enc_blocks"]),
        int(mcfg["n_ac_dec_blocks"]),
        int(mcfg["n_voc_blocks"]),
        kernels_packed,
        n_tensors,
    )
    assert len(header) == 64

    with open(out_path, "wb") as f:
        f.write(header)
        for e in entries:
            f.write(e)
        for offset, blob in blobs:
            cur = f.tell()
            if offset > cur:
                f.write(b"\x00" * (offset - cur))
            f.write(blob)

    return out_path
