"""Export VietTTS-C99 v3 (Self-Attention Encoder + CFM Mel Decoder + Studio Vocos) to .vtts v3 binary."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

from export_bin import (
    DTYPE_FP32,
    DTYPE_INT8_PER_CH,
    VTTS_MAGIC,
    _align_up,
    fold_layer_scale,
    fold_layernorm_into_linear,
    quantize_int8_per_channel,
)

VTTS_VERSION_3 = 3


def prepare_folded_tensors_v3(raw: dict[str, np.ndarray], cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    mcfg = cfg["model"]
    n_enc = int(mcfg["n_enc_blocks"])
    n_cfm = int(mcfg["n_cfm_blocks"])
    n_voc = int(mcfg["n_voc_blocks"])

    out: dict[str, np.ndarray] = {}

    def get(k: str) -> np.ndarray:
        return raw[k].astype(np.float32)

    def sq(a: np.ndarray) -> np.ndarray:
        return a[:, 0, :] if a.ndim == 3 else a

    # ---- Stage 1A: Encoder (ConvNeXt + Self-Attention) ----
    out["ac.emb.w"] = get("acoustic.emb.weight")

    for i in range(n_enc):
        ps = f"acoustic.enc.{i}.conv"
        pd = f"ac.enc.{i}"
        out[f"{pd}.dw.w"] = sq(get(f"{ps}.dw.weight"))
        out[f"{pd}.dw.b"] = get(f"{ps}.dw.bias")
        w, b = fold_layernorm_into_linear(get(f"{ps}.ln.weight"), get(f"{ps}.ln.bias"), get(f"{ps}.pw1.weight"), get(f"{ps}.pw1.bias"))
        out[f"{pd}.pw1.w"], out[f"{pd}.pw1.b"] = w, b
        w, b = fold_layer_scale(get(f"{ps}.gamma"), get(f"{ps}.pw2.weight"), get(f"{ps}.pw2.bias"))
        out[f"{pd}.pw2.w"], out[f"{pd}.pw2.b"] = w, b

        pa = f"acoustic.enc.{i}.attn"
        w, b = fold_layernorm_into_linear(get(f"{pa}.ln.weight"), get(f"{pa}.ln.bias"), get(f"{pa}.qkv.weight"), get(f"{pa}.qkv.bias"))
        out[f"{pd}.qkv.w"], out[f"{pd}.qkv.b"] = w, b
        out[f"{pd}.out.w"] = get(f"{pa}.proj.weight")
        out[f"{pd}.out.b"] = get(f"{pa}.proj.bias")

    for j in range(2):
        ps = f"acoustic.dur.blocks.{j}"
        pd = f"ac.dur.{j}"
        out[f"{pd}.dw.w"] = sq(get(f"{ps}.dw.weight"))
        out[f"{pd}.dw.b"] = get(f"{ps}.dw.bias")
        w, b = fold_layernorm_into_linear(get(f"{ps}.ln.weight"), get(f"{ps}.ln.bias"), get(f"{ps}.pw.weight"), get(f"{ps}.pw.bias"))
        out[f"{pd}.pw.w"], out[f"{pd}.pw.b"] = w, b

    out["ac.dur.proj.w"] = get("acoustic.dur.proj.weight")
    out["ac.dur.proj.b"] = get("acoustic.dur.proj.bias")
    out["ac.pos.w"] = get("acoustic.pos_proj.weight")
    out["ac.pos.b"] = get("acoustic.pos_proj.bias")

    w, b = fold_layernorm_into_linear(
        get("acoustic.prior_ln.weight"), get("acoustic.prior_ln.bias"),
        get("acoustic.prior_proj.weight"), get("acoustic.prior_proj.bias"),
    )
    out["ac.prior.w"], out["ac.prior.b"] = w, b

    # ---- Stage 1B: Flow Matching Mel Decoder ----
    out["cfm.in.w"] = get("acoustic.cfm.in_proj.weight")
    out["cfm.in.b"] = get("acoustic.cfm.in_proj.bias")
    out["cfm.t1.w"] = get("acoustic.cfm.t_proj1.weight")
    out["cfm.t1.b"] = get("acoustic.cfm.t_proj1.bias")
    out["cfm.t2.w"] = get("acoustic.cfm.t_proj2.weight")
    out["cfm.t2.b"] = get("acoustic.cfm.t_proj2.bias")

    for i in range(n_cfm):
        ps = f"acoustic.cfm.blocks.{i}"
        pd = f"cfm.{i}"
        out[f"{pd}.dw.w"] = sq(get(f"{ps}.dw.weight"))
        out[f"{pd}.dw.b"] = get(f"{ps}.dw.bias")
        w, b = fold_layernorm_into_linear(get(f"{ps}.ln.weight"), get(f"{ps}.ln.bias"), get(f"{ps}.pw1.weight"), get(f"{ps}.pw1.bias"))
        out[f"{pd}.pw1.w"], out[f"{pd}.pw1.b"] = w, b
        w, b = fold_layer_scale(get(f"{ps}.gamma"), get(f"{ps}.pw2.weight"), get(f"{ps}.pw2.bias"))
        out[f"{pd}.pw2.w"], out[f"{pd}.pw2.b"] = w, b

    w, b = fold_layernorm_into_linear(
        get("acoustic.cfm.final_ln.weight"), get("acoustic.cfm.final_ln.bias"),
        get("acoustic.cfm.out_proj.weight"), get("acoustic.cfm.out_proj.bias"),
    )
    out["cfm.out.w"], out["cfm.out.b"] = w, b

    # ---- Stage 2: Studio Vocos Vocoder ----
    out["voc.in.w"] = get("vocoder.in_proj.weight")
    out["voc.in.b"] = get("vocoder.in_proj.bias")
    out["voc.in_dw.w"] = sq(get("vocoder.in_dw.weight"))
    out["voc.in_dw.b"] = get("vocoder.in_dw.bias")
    out["voc.in_ln.w"] = get("vocoder.in_ln.weight")
    out["voc.in_ln.b"] = get("vocoder.in_ln.bias")

    for i in range(n_voc):
        ps = f"vocoder.blocks.{i}"
        pd = f"voc.{i}"
        out[f"{pd}.dw.w"] = sq(get(f"{ps}.dw.weight"))
        out[f"{pd}.dw.b"] = get(f"{ps}.dw.bias")
        w, b = fold_layernorm_into_linear(get(f"{ps}.ln.weight"), get(f"{ps}.ln.bias"), get(f"{ps}.pw1.weight"), get(f"{ps}.pw1.bias"))
        out[f"{pd}.pw1.w"], out[f"{pd}.pw1.b"] = w, b
        w, b = fold_layer_scale(get(f"{ps}.gamma"), get(f"{ps}.pw2.weight"), get(f"{ps}.pw2.bias"))
        out[f"{pd}.pw2.w"], out[f"{pd}.pw2.b"] = w, b

    w, b = fold_layernorm_into_linear(
        get("vocoder.final_ln.weight"), get("vocoder.final_ln.bias"),
        get("vocoder.head.weight"), get("vocoder.head.bias"),
    )
    out["voc.head.w"], out["voc.head.b"] = w, b
    return out


def _should_q8_v3(name: str, arr: np.ndarray) -> bool:
    if arr.ndim != 2:
        return False
    return (
        name.endswith(".pw1.w")
        or name.endswith(".pw2.w")
        or name.endswith(".pw.w")
        or name.endswith(".qkv.w")
        or name.endswith(".out.w")
        or name in ("cfm.in.w", "voc.head.w")
    )


def write_vtts_v3_binary(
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
    data_cursor = _align_up(64 + n_tensors * 64)

    entries: list[bytes] = []
    blobs: list[tuple[int, bytes]] = []

    for name in names:
        arr = np.ascontiguousarray(folded[name], dtype=np.float32)
        nb = name.encode("ascii")
        assert len(nb) < 28, f"Tensor name too long: {name}"
        name_padded = nb + b"\x00" * (28 - len(nb))
        ndims = arr.ndim
        shape = [1, 1, 1]
        for k in range(ndims):
            shape[k] = int(arr.shape[k])

        if quant_type == DTYPE_INT8_PER_CH and _should_q8_v3(name, arr):
            q_arr, scales = quantize_int8_per_channel(arr)
            q_bytes, s_bytes = q_arr.tobytes(), scales.tobytes()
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

        entry = struct.pack("<28s5I2Q", name_padded, dtype_code, ndims, shape[0], shape[1], shape[2], data_offset, scale_offset)
        entries.append(entry)

    # Header v3 (64 bytes = 4s + 13I + 2f = 4 + 52 + 8 = 64 bytes!)
    # Pack small ints cleanly:
    # u0=version(3), u1=quant_type, u2=sample_rate, u3=n_fft, u4=hop_length, u5=n_mels|(vocab_size<<16)
    # u6=d_ac|(n_heads<<16), u7=d_cfm|(cfm_mlp_exp<<16), u8=d_voc|(mlp_exp<<16)
    # u9=n_enc|(n_cfm<<8)|(n_voc<<16)|(cfm_steps<<24)
    # u10=conv_k|(dur_k<<16)
    # u11=n_tensors
    # u12=int(round(cfm_temp * 1000))
    # f0=mel_mean, f1=mel_std
    u5 = (int(acfg["n_mels"]) & 0xFFFF) | ((int(mcfg["vocab_size"]) & 0xFFFF) << 16)
    u6 = (int(mcfg["d_acoustic"]) & 0xFFFF) | ((int(mcfg.get("n_heads", 4)) & 0xFFFF) << 16)
    u7 = (int(mcfg["d_cfm"]) & 0xFFFF) | ((int(mcfg.get("cfm_mlp_expansion", 2)) & 0xFFFF) << 16)
    u8 = (int(mcfg["d_vocoder"]) & 0xFFFF) | ((int(mcfg.get("mlp_expansion", 3)) & 0xFFFF) << 16)
    u9 = (
        (int(mcfg["n_enc_blocks"]) & 0xFF)
        | ((int(mcfg["n_cfm_blocks"]) & 0xFF) << 8)
        | ((int(mcfg["n_voc_blocks"]) & 0xFF) << 16)
        | ((int(mcfg.get("cfm_steps", 6)) & 0xFF) << 24)
    )
    u10 = (int(mcfg.get("conv_kernel_size", 7)) & 0xFFFF) | ((int(mcfg.get("dur_kernel_size", 3)) & 0xFFFF) << 16)
    u12 = int(round(float(mcfg.get("cfm_temp", 0.667)) * 1000.0))

    header = struct.pack(
        "<4s13I2f",
        VTTS_MAGIC,
        VTTS_VERSION_3,
        quant_type,
        int(acfg["sample_rate"]),
        int(acfg["n_fft"]),
        int(acfg["hop_length"]),
        u5, u6, u7, u8, u9, u10,
        n_tensors,
        u12,
        float(acfg.get("mel_mean", -6.0)),
        float(acfg.get("mel_std", 2.5)),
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
