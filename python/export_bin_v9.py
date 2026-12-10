"""Export VietTTS-C99 v9 (5-Speaker Mel80+F0 + Token Self-Attention + Harmonic NSF MB-iSTFTNet Snake) to .vtts v9."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from export_bin import DTYPE_FP32, DTYPE_INT8_PER_CH, VTTS_MAGIC, _align_up, quantize_int8_per_channel
from export_bin_v5 import (
    DTYPE_INT4_G32,
    _conv1d_to_im2col,
    _convt1d_to_linear,
    quantize_int4_g32,
)
from export_bin_v7 import design_pqmf_filters
from export_bin_v8 import _export_convnext

VTTS_VERSION_9 = 9


def prepare_tensors_v9(
    raw: dict[str, np.ndarray],
    tok_conv_layers: int = 2,
    tok_attn_layers: int = 2,
    frm_layers: int = 5,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}

    def get(k: str) -> np.ndarray:
        return np.asarray(raw[k], dtype=np.float32)

    # 1. Embeddings
    out["ac.emb.w"] = np.ascontiguousarray(get("emb_tok.weight"))  # [256, D_a]
    out["ac.spk.w"] = np.ascontiguousarray(get("emb_spk.weight"))  # [N_spk, D_a]

    # 2. Local Token ConvNeXt (k=5)
    for i in range(tok_conv_layers):
        _export_convnext(raw, f"tok_blocks.{i}", f"tk.{i}", out)

    # 3. Global Token Pre-LN Multi-Head Self-Attention + FFN (Sinusoidal PE)
    for i in range(tok_attn_layers):
        src, dst = f"tok_attn.{i}", f"ta.{i}"
        out[f"{dst}.n1.g"] = get(f"{src}.norm1.weight")
        out[f"{dst}.n1.b"] = get(f"{src}.norm1.bias")
        out[f"{dst}.qkv.w"] = np.ascontiguousarray(get(f"{src}.qkv.weight"))  # [3D, D]
        out[f"{dst}.qkv.b"] = get(f"{src}.qkv.bias")
        out[f"{dst}.o.w"] = np.ascontiguousarray(get(f"{src}.proj.weight"))  # [D, D]
        out[f"{dst}.o.b"] = get(f"{src}.proj.bias")
        out[f"{dst}.n2.g"] = get(f"{src}.norm2.weight")
        out[f"{dst}.n2.b"] = get(f"{src}.norm2.bias")
        out[f"{dst}.f1.w"] = np.ascontiguousarray(get(f"{src}.ff1.weight"))  # [2D, D]
        out[f"{dst}.f1.b"] = get(f"{src}.ff1.bias")
        out[f"{dst}.f2.w"] = np.ascontiguousarray(get(f"{src}.ff2.weight"))  # [D, 2D]
        out[f"{dst}.f2.b"] = get(f"{src}.ff2.bias")

    # 4. Duration head (2 DW-Sep blocks k=3 + linear D_a->1)
    for i in range(2):
        out[f"du.{i}.dw.w"] = np.ascontiguousarray(get(f"dur_dw.{i}.weight")[:, 0, :])
        out[f"du.{i}.dw.b"] = get(f"dur_dw.{i}.bias")
        out[f"du.{i}.ln.g"] = get(f"dur_ln.{i}.weight")
        out[f"du.{i}.ln.b"] = get(f"dur_ln.{i}.bias")
        out[f"du.{i}.pw.w"] = np.ascontiguousarray(get(f"dur_pw.{i}.weight"))
        out[f"du.{i}.pw.b"] = get(f"dur_pw.{i}.bias")
    out["du.out.w"] = np.ascontiguousarray(get("dur_out.weight"))  # [1, D_a]
    out["du.out.b"] = get("dur_out.bias")

    # 5. Intra-phoneme phase (4->D_a) + Frame ConvNeXt (k=7) -> [mel80, log_f0, uv_logit] (82)
    out["ac.ph.w"] = np.ascontiguousarray(get("phase_proj.weight"))
    out["ac.ph.b"] = get("phase_proj.bias")
    for i in range(frm_layers):
        _export_convnext(raw, f"frm_blocks.{i}", f"fr.{i}", out)
    out["ac.ln.g"] = get("frm_ln.weight")
    out["ac.ln.b"] = get("frm_ln.bias")
    out["ac.out.w"] = np.ascontiguousarray(get("out_proj.weight"))  # [82, D_a]
    out["ac.out.b"] = get("out_proj.bias")

    # 6. Harmonic Source-Filter + MB-iSTFTNet BigVGAN Snake Decoder
    out["dc.pre.w"] = _conv1d_to_im2col(get("dec.conv_pre.weight"))  # [C0, 80*7]
    out["dc.pre.b"] = get("dec.conv_pre.bias")
    out["dc.spk.w"] = np.ascontiguousarray(get("dec.spk_emb.weight"))  # [N_spk, C0]

    # 8-harmonic linear mixer + 2 strided source downsamplers (64x -> 4x and 16x)
    out["dc.sh.w"] = np.ascontiguousarray(get("dec.src_harm.weight").reshape(1, 8))
    out["dc.sh.b"] = np.ascontiguousarray(get("dec.src_harm.bias").reshape(1))
    out["dc.s0.w"] = _conv1d_to_im2col(get("dec.src_down0.weight"))  # [C1, 2*32]
    out["dc.s0.b"] = get("dec.src_down0.bias")
    out["dc.s1.w"] = _conv1d_to_im2col(get("dec.src_down1.weight"))  # [C2, 2*8]
    out["dc.s1.b"] = get("dec.src_down1.bias")

    for u in range(2):
        out[f"dc.ua.{u}"] = np.ascontiguousarray(get(f"dec.up_acts.{u}.alpha").reshape(-1))
        out[f"dc.up.{u}.w"] = _convt1d_to_linear(get(f"dec.ups.{u}.weight"))
        out[f"dc.up.{u}.b"] = get(f"dec.ups.{u}.bias")
    for r in range(6):
        for c in range(2):
            out[f"dc.ra.{r}.{c}"] = np.ascontiguousarray(get(f"dec.resblocks.{r}.acts.{c}.alpha").reshape(-1))
            out[f"dc.rb.{r}.{c}.w"] = _conv1d_to_im2col(get(f"dec.resblocks.{r}.convs.{c}.weight"))
            out[f"dc.rb.{r}.{c}.b"] = get(f"dec.resblocks.{r}.convs.{c}.bias")
    out["dc.pa"] = np.ascontiguousarray(get("dec.post_act.alpha").reshape(-1))
    out["dc.post.w"] = _conv1d_to_im2col(get("dec.conv_post.weight"))
    out["dc.post.b"] = get("dec.conv_post.bias")
    if "dec.pqmf_g" in raw:
        out["dc.pqmf.g"] = np.ascontiguousarray(get("dec.pqmf_g"))
    else:
        _, g_syn = design_pqmf_filters(subbands=4, taps=62, cutoff_ratio=0.142, beta=9.0)
        out["dc.pqmf.g"] = g_syn
    return out


def _should_quant_v9(name: str, arr: np.ndarray) -> bool:
    if arr.ndim != 2:
        return False
    # Keep tiny/precision-sensitive layers (embeddings, depthwise, phase, dur, source, conv_post, PQMF) in FP32
    if (
        name in ("ac.emb.w", "ac.spk.w", "ac.ph.w", "du.out.w", "ac.out.w",
                 "dc.spk.w", "dc.sh.w", "dc.s0.w", "dc.s1.w", "dc.post.w", "dc.pqmf.g")
        or ".dw." in name
    ):
        return False
    if arr.shape[0] < 24 or arr.shape[1] < 32:
        return False
    return True


def write_vtts_v9_binary(
    tensors: dict[str, np.ndarray],
    out_path: str | Path,
    quant: str = "q8",
    d_acoustic: int = 160,
    tok_conv_layers: int = 2,
    tok_attn_layers: int = 2,
    n_heads: int = 4,
    frm_layers: int = 5,
    dec_init_ch: int = 192,
    n_speakers: int = 5,
    mel_bins: int = 80,
    sample_rate: int = 22050,
    hop_length: int = 256,
    length_scale: float = 1.0,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if quant == "fp32":
        quant_type = DTYPE_FP32
    elif quant == "q8":
        quant_type = DTYPE_INT8_PER_CH
    elif quant in ("q4", "q4q8"):
        quant_type = DTYPE_INT4_G32
    else:
        raise ValueError(f"Unknown quant mode: {quant}")

    names = list(tensors.keys())
    n_tensors = len(names)
    data_cursor = _align_up(64 + n_tensors * 64)

    dir_entries: list[bytes] = []
    blobs: list[bytes] = []

    for name in names:
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        shape = list(arr.shape) + [1] * (3 - arr.ndim)
        use_q = _should_quant_v9(name, arr)
        if quant == "q8" and use_q:
            q, scales = quantize_int8_per_channel(arr)
            q_bytes = q.tobytes()
            s_bytes = scales.tobytes()
            data_off = data_cursor
            data_cursor = _align_up(data_cursor + len(q_bytes))
            scale_off = data_cursor
            data_cursor = _align_up(data_cursor + len(s_bytes))
            blobs.append((data_off, q_bytes))
            blobs.append((scale_off, s_bytes))
            dtype = DTYPE_INT8_PER_CH
        elif quant in ("q4", "q4q8") and use_q:
            keep_q8 = (quant == "q4q8") and (
                name.startswith("dc.up.") or name.startswith("dc.pre.") or name.startswith("ta.")
            )
            if not keep_q8 and (arr.shape[1] % 32 == 0):
                q4, sc_f16 = quantize_int4_g32(arr)
                q_bytes = q4.tobytes()
                s_bytes = sc_f16.tobytes()
                data_off = data_cursor
                data_cursor = _align_up(data_cursor + len(q_bytes))
                scale_off = data_cursor
                data_cursor = _align_up(data_cursor + len(s_bytes))
                blobs.append((data_off, q_bytes))
                blobs.append((scale_off, s_bytes))
                dtype = DTYPE_INT4_G32
            else:
                q, scales = quantize_int8_per_channel(arr)
                q_bytes = q.tobytes()
                s_bytes = scales.tobytes()
                data_off = data_cursor
                data_cursor = _align_up(data_cursor + len(q_bytes))
                scale_off = data_cursor
                data_cursor = _align_up(data_cursor + len(s_bytes))
                blobs.append((data_off, q_bytes))
                blobs.append((scale_off, s_bytes))
                dtype = DTYPE_INT8_PER_CH
        else:
            raw_bytes = arr.tobytes()
            data_off = data_cursor
            data_cursor = _align_up(data_cursor + len(raw_bytes))
            scale_off = 0
            blobs.append((data_off, raw_bytes))
            dtype = DTYPE_FP32

        nb = name.encode("ascii")
        if len(nb) > 27:
            raise ValueError(f"Tensor name >27 chars: {name}")
        entry = struct.pack(
            "<28sIIIIIQQ",
            nb + b"\x00" * (28 - len(nb)),
            dtype,
            arr.ndim,
            shape[0],
            shape[1],
            shape[2],
            data_off,
            scale_off,
        )
        dir_entries.append(entry)

    u5 = (mel_bins & 0xFFFF) | ((d_acoustic & 0xFFFF) << 16)
    u6 = (n_speakers & 0xFFFF) | ((tok_conv_layers & 0xFF) << 16) | ((frm_layers & 0xFF) << 24)
    u7 = (dec_init_ch & 0xFFFF) | ((tok_attn_layers & 0xFF) << 16) | ((n_heads & 0xFF) << 24)
    u8 = (4 & 0xFF) | ((4 & 0xFF) << 8) | ((0 & 0xFF) << 16) | ((2 & 0xFF) << 24)
    u10 = (4 & 0xFF) | ((16 & 0xFF) << 8) | ((4 & 0xFF) << 16) | ((62 & 0xFF) << 24)

    header = struct.pack(
        "<4sIIIIIIIIIIIifff",
        VTTS_MAGIC,
        VTTS_VERSION_9,
        quant_type,
        sample_rate,
        hop_length,
        256,
        u5,
        u6,
        u7,
        u8,
        n_tensors,
        u10,
        0,
        0.0,
        float(length_scale),
        0.0,
    )
    assert len(header) == 64

    buf = bytearray(data_cursor)
    buf[0:64] = header
    pos = 64
    for e in dir_entries:
        buf[pos : pos + 64] = e
        pos += 64
    for off, data in blobs:
        buf[off : off + len(data)] = data

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(buf)
    tmp.replace(out_path)
    return out_path
