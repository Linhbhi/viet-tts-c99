"""Export VietTTS-C99 v8 (5-Speaker Distilled Dual-Rate ConvNeXt + MB-iSTFTNet Snake) to .vtts v8 binary.

Architecture (v8-Studio, default):
  - NO Flow, NO PosteriorEncoder, NO 6-layer Self-Attention Transformer!
  - Zero-dep C99 G2P v7 (add_blank=0, emit_space=0) + 5 Vietnamese studio speakers:
      0=Ngoc Lan (North F), 1=Minh Anh (North F), 2=Quang Huy (North M),
      3=Thu Ha (North F),   4=Yen Nhi (South F)
  - Token-Context ConvNeXt:  3 blocks (k=5, D_a=128, PW 128->256->128)
  - Duration Head:           2 DW-Sep Conv1d (k=3, D_a=128) + Linear (128->1)
  - Length Regulator + 4-ch Intra-Phoneme Phase [pos, 1-pos, sin(pi*pos), cos(pi*pos)] -> D_a
  - Frame-Rate ConvNeXt:     5 blocks (k=7, D_a=128, PW 128->256->128) + Linear (128->192) -> z_hat
  - MB-iSTFTNet + Snake:     pre(192->C_dec, k=7) + spk_cond(5x64->C_dec), ups=[4,4] (k=[8,8]),
                             6 ResBlock2 (k=[3,5,7], dil=[1,3]) with BigVGAN Snake(alpha),
                             ReflectionPad1d((1,0)) + conv_post(C_dec/4 -> 72, k=7),
                             4-band iSTFT(n_fft=16, hop=4) + 62-tap Kaiser PQMF @ 22,050 Hz!
  - Total (C_dec=192):       ~1.45M params | Q4Q8 ~1.25 MB | Q8 ~1.51 MB | FP32 ~5.85 MB
  - Total (C_dec=128):       ~1.06M params | Q4Q8 ~0.84 MB | Q8 ~1.10 MB | FP32 ~4.30 MB
  - Total (C_dec=96, D_a=96): ~0.61M params | Q4Q8 ~0.50 MB | Q8 ~0.63 MB (ESP32-S3 MCU ready!)
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

VTTS_MAGIC = b"VTTS"
VTTS_VERSION_8 = 8
DTYPE_FP32 = 0
DTYPE_INT8_PER_CH = 1
DTYPE_INT4_G32 = 2
ALIGN = 64


def _align_up(offset: int, align: int = ALIGN) -> int:
    return (offset + align - 1) & ~(align - 1)


def quantize_int8_per_channel(weight_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel INT8 quantization: w_fp32 ~= w_q8 * scale[:, None]."""
    assert weight_2d.ndim == 2
    w = weight_2d.astype(np.float32)
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def quantize_int4_g32(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric 4-bit group-32 quantization (range [-7, +7] stored as +8 in split lo/hi nibbles + FP16 scales)."""
    assert arr.ndim == 2 and (arr.shape[1] % 32) == 0, f"Invalid shape for Q4_G32: {arr.shape}"
    oc, ic = arr.shape
    ng = ic // 32
    g = arr.reshape(oc, ng, 32).astype(np.float32)
    amax = np.max(np.abs(g), axis=-1)
    scales_f16 = (amax / 7.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    safe_s = np.where(scales_f32 > 1e-12, scales_f32, 1.0)
    q = np.clip(np.rint(g / safe_s[:, :, None]), -7, 7).astype(np.int16)
    q = np.where(scales_f32[:, :, None] > 1e-12, q, 0)
    u = (q + 8).astype(np.uint8)
    packed = (u[:, :, :16] & 0x0F) | ((u[:, :, 16:] & 0x0F) << 4)
    return np.ascontiguousarray(packed.reshape(oc, ic // 2)), np.ascontiguousarray(scales_f16.view(np.uint16))


def _conv1d_to_im2col(w: np.ndarray) -> np.ndarray:
    """[out_c, in_c, K] -> [out_c, K * in_c] in [k, in_c] layout."""
    assert w.ndim == 3
    oc, ic, k = w.shape
    return np.ascontiguousarray(w.transpose(0, 2, 1).reshape(oc, k * ic), dtype=np.float32)


def _convt1d_to_linear(w: np.ndarray) -> np.ndarray:
    """PyTorch ConvTranspose1d [in_c, out_c, K] -> [K * out_c, in_c] in [k, out_c] row layout."""
    assert w.ndim == 3
    ic, oc, k = w.shape
    return np.ascontiguousarray(w.transpose(2, 1, 0).reshape(k * oc, ic), dtype=np.float32)


def design_pqmf_filters(
    subbands: int = 4, taps: int = 62, cutoff_ratio: float = 0.142, beta: float = 9.0
) -> tuple[np.ndarray, np.ndarray]:
    """Design exact Kaiser-windowed cosine-modulated PQMF analysis/synthesis filters [K, taps+1]."""
    m = taps
    n = np.arange(m + 1, dtype=np.float64)
    h = np.sinc(cutoff_ratio * (n - m / 2.0)) * cutoff_ratio
    h = h * np.kaiser(m + 1, beta)
    h = h / np.sum(h)

    k = np.arange(subbands, dtype=np.float64)[:, None]
    arg = (2.0 * k + 1.0) * np.pi / (2.0 * subbands) * (n[None, :] - m / 2.0)
    phase = ((-1.0) ** k) * (np.pi / 4.0)
    h_analysis = (2.0 * h[None, :] * np.cos(arg + phase)).astype(np.float32)
    g_synthesis = (2.0 * h[None, :] * np.cos(arg - phase)).astype(np.float32)
    return np.ascontiguousarray(h_analysis), np.ascontiguousarray(g_synthesis)


def _export_convnext(raw: dict[str, np.ndarray], src: str, dst: str, out: dict[str, np.ndarray]) -> None:
    def get(k: str) -> np.ndarray:
        return np.asarray(raw[k], dtype=np.float32)

    out[f"{dst}.dw.w"] = np.ascontiguousarray(get(f"{src}.dwconv.weight")[:, 0, :])  # [D, K]
    out[f"{dst}.dw.b"] = get(f"{src}.dwconv.bias")
    out[f"{dst}.ln.g"] = get(f"{src}.norm.weight")
    out[f"{dst}.ln.b"] = get(f"{src}.norm.bias")
    out[f"{dst}.p1.w"] = np.ascontiguousarray(get(f"{src}.pwconv1.weight"))  # [2D, D]
    out[f"{dst}.p1.b"] = get(f"{src}.pwconv1.bias")
    out[f"{dst}.p2.w"] = np.ascontiguousarray(get(f"{src}.pwconv2.weight"))  # [D, 2D]
    out[f"{dst}.p2.b"] = get(f"{src}.pwconv2.bias")
    out[f"{dst}.gm"] = np.ascontiguousarray(get(f"{src}.gamma").reshape(-1))


def prepare_tensors_v8(
    raw: dict[str, np.ndarray],
    tok_layers: int = 3,
    frm_layers: int = 5,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}

    def get(k: str) -> np.ndarray:
        return np.asarray(raw[k], dtype=np.float32)

    # 1. Embeddings
    out["ac.emb.w"] = np.ascontiguousarray(get("emb_tok.weight"))  # [256, D_a]
    out["ac.spk.w"] = np.ascontiguousarray(get("emb_spk.weight"))  # [N_spk, D_a]

    # 2. Token-context ConvNeXt (k=5)
    for i in range(tok_layers):
        _export_convnext(raw, f"tok_blocks.{i}", f"tk.{i}", out)

    # 3. Duration head (2 DW-Sep blocks k=3 + linear D_a->1)
    for i in range(2):
        out[f"du.{i}.dw.w"] = np.ascontiguousarray(get(f"dur_dw.{i}.weight")[:, 0, :])
        out[f"du.{i}.dw.b"] = get(f"dur_dw.{i}.bias")
        out[f"du.{i}.ln.g"] = get(f"dur_ln.{i}.weight")
        out[f"du.{i}.ln.b"] = get(f"dur_ln.{i}.bias")
        out[f"du.{i}.pw.w"] = np.ascontiguousarray(get(f"dur_pw.{i}.weight"))
        out[f"du.{i}.pw.b"] = get(f"dur_pw.{i}.bias")
    out["du.out.w"] = np.ascontiguousarray(get("dur_out.weight"))  # [1, D_a]
    out["du.out.b"] = get("dur_out.bias")

    # 4. Intra-phoneme phase projection (4 -> D_a) & Frame-rate ConvNeXt (k=7) -> z_hat (192)
    out["ac.ph.w"] = np.ascontiguousarray(get("phase_proj.weight"))  # [D_a, 4]
    out["ac.ph.b"] = get("phase_proj.bias")
    for i in range(frm_layers):
        _export_convnext(raw, f"frm_blocks.{i}", f"fr.{i}", out)
    out["ac.ln.g"] = get("frm_ln.weight")
    out["ac.ln.b"] = get("frm_ln.bias")
    out["ac.out.w"] = np.ascontiguousarray(get("z_proj.weight"))  # [192, D_a]
    out["ac.out.b"] = get("z_proj.bias")

    # 5. MB-iSTFTNet + BigVGAN Snake Decoder (ups=[4,4], 6 ResBlock2, 4-band PQMF)
    out["dc.pre.w"] = _conv1d_to_im2col(get("dec.conv_pre.weight"))
    out["dc.pre.b"] = get("dec.conv_pre.bias")
    out["dc.spk.w"] = np.ascontiguousarray(get("dec.spk_emb.weight"))  # [N_spk, C_dec]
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


def _should_quant_v8(name: str, arr: np.ndarray) -> bool:
    if arr.ndim != 2:
        return False
    # Keep tiny/sensitive layers (embeddings, depthwise, phase proj, duration out, conv_post, PQMF) in FP32
    if (
        name in ("ac.emb.w", "ac.spk.w", "ac.ph.w", "du.out.w", "dc.spk.w", "dc.post.w", "dc.pqmf.g")
        or ".dw." in name
    ):
        return False
    if arr.shape[0] < 24 or arr.shape[1] < 32:
        return False
    return True


def write_vtts_v8_binary(
    tensors: dict[str, np.ndarray],
    out_path: str | Path,
    quant: str = "q4q8",
    d_acoustic: int = 128,
    tok_layers: int = 3,
    frm_layers: int = 5,
    dec_init_ch: int = 192,
    n_speakers: int = 5,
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

    entries: list[bytes] = []
    blobs: list[tuple[int, bytes]] = []

    for name in names:
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        nb = name.encode("ascii")
        assert len(nb) < 28, f"Tensor name too long: {name}"
        name_padded = nb + b"\x00" * (28 - len(nb))
        ndims = arr.ndim
        shape = [1, 1, 1]
        for k in range(ndims):
            shape[k] = int(arr.shape[k])

        use_q4 = (
            _should_quant_v8(name, arr)
            and (arr.shape[1] % 32 == 0)
            and ((quant == "q4") or (quant == "q4q8" and not name.startswith("dc.") and not name.startswith("du.")))
        )
        use_q8 = (
            _should_quant_v8(name, arr)
            and not use_q4
            and quant in ("q8", "q4q8", "q4")
        )

        if use_q4:
            q_arr, scales_u16 = quantize_int4_g32(arr)
            q_bytes, s_bytes = q_arr.tobytes(), scales_u16.tobytes()
            data_offset = _align_up(data_cursor)
            blobs.append((data_offset, q_bytes))
            data_cursor = data_offset + len(q_bytes)
            scale_offset = _align_up(data_cursor)
            blobs.append((scale_offset, s_bytes))
            data_cursor = scale_offset + len(s_bytes)
            dtype_code = DTYPE_INT4_G32
        elif use_q8:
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

    # Header v8 (64 bytes):
    # u0=version(8), u1=quant_type, u2=sample_rate(22050), u3=hop_length(256), u4=n_vocab(256)
    # u5=z_ch(192) | (d_acoustic << 16)
    # u6=n_speakers | (tok_layers << 16) | (frm_layers << 24)
    # u7=dec_init_ch | (0 << 16) | (0 << 24)
    # u8=up0(4) | (up1(4) << 8) | (0 << 16) | (2 << 24)
    # u9=n_tensors
    # u10=subbands(4) | (istft_n_fft(16) << 8) | (istft_hop(4) << 16) | (pqmf_taps(62) << 24)
    # u11=0
    u5 = 192 | (d_acoustic << 16)
    u6 = n_speakers | (tok_layers << 16) | (frm_layers << 24)
    u7 = dec_init_ch
    u8 = 4 | (4 << 8) | (0 << 16) | (2 << 24)
    u10 = 4 | (16 << 8) | (4 << 16) | (62 << 24)

    header = struct.pack(
        "<4s12I3f",
        VTTS_MAGIC,
        VTTS_VERSION_8,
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

    with out_path.open("wb") as f:
        f.write(header)
        for e in entries:
            f.write(e)
        for off, blob in blobs:
            cur = f.tell()
            if cur < off:
                f.write(b"\x00" * (off - cur))
            f.write(blob)

    return out_path
