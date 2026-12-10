"""Export VietTTS-C99 v7 (MB-iSTFT-VITS-Lite, D=128, 4-band PQMF + iSTFT) to .vtts v7 binary.

Architecture (v7):
  - TextEncoder:  6 layers, D=128, F=384, 2 heads, rel-pos window=4, FFN k=3 (~2.02M params)
  - SDP:          D=128, 3 DDSConv + 3 ConvFlow + Affine (~0.31M params)
  - Flow:         4 coupling layers x 3 WaveNet layers, D=128, k=5 (~2.39M params)
  - MB-iSTFTNet:  C_init=192, ups=[4,4] (uk=[8,8]), 6 ResBlock2 (k=[3,5,7], dil=[1,3]),
                  conv_post (48 -> 72, k=7), 4-band iSTFT(n_fft=16, hop=4) + 62-tap Kaiser PQMF
                  (~0.78M params, 7.3x faster decoder than v6 HiFi-GAN, full 22,050 Hz!)
  - Total:        ~5.50M params | Q4Q8 ~3.6 MB | Q8 ~5.6 MB | FP32 ~22.1 MB
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

from export_bin import DTYPE_FP32, DTYPE_INT8_PER_CH, VTTS_MAGIC, _align_up, quantize_int8_per_channel
from export_bin_v5 import (
    DTYPE_INT4_G32,
    _conv1d_k1,
    _conv1d_to_im2col,
    _convt1d_to_linear,
    quantize_int4_g32,
)

VTTS_VERSION_7 = 7


def design_pqmf_filters(
    subbands: int = 4, taps: int = 62, cutoff_ratio: float = 0.142, beta: float = 9.0
) -> tuple[np.ndarray, np.ndarray]:
    """Design exact Kaiser-windowed cosine-modulated PQMF analysis/synthesis filters [K, taps+1].

    Verified >59.8 dB perfect reconstruction SNR with PyTorch F.conv1d / cross-correlation convention.
    """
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


def prepare_tensors_v7(raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}

    def get(k: str) -> np.ndarray:
        return np.asarray(raw[k], dtype=np.float32)

    # ---- 1. TextEncoder (enc_p: 6 layers, D=128, F=384) ----
    out["ep.emb.w"] = np.ascontiguousarray(get("enc_p.emb.weight"))
    for i in range(6):
        pa = f"enc_p.encoder.attn_layers.{i}"
        out[f"ep.{i}.q.w"] = _conv1d_k1(get(f"{pa}.conv_q.weight"))
        out[f"ep.{i}.q.b"] = get(f"{pa}.conv_q.bias")
        out[f"ep.{i}.k.w"] = _conv1d_k1(get(f"{pa}.conv_k.weight"))
        out[f"ep.{i}.k.b"] = get(f"{pa}.conv_k.bias")
        out[f"ep.{i}.v.w"] = _conv1d_k1(get(f"{pa}.conv_v.weight"))
        out[f"ep.{i}.v.b"] = get(f"{pa}.conv_v.bias")
        out[f"ep.{i}.o.w"] = _conv1d_k1(get(f"{pa}.conv_o.weight"))
        out[f"ep.{i}.o.b"] = get(f"{pa}.conv_o.bias")
        out[f"ep.{i}.rk.w"] = np.ascontiguousarray(get(f"{pa}.emb_rel_k")[0])  # [9, 64]
        out[f"ep.{i}.rv.w"] = np.ascontiguousarray(get(f"{pa}.emb_rel_v")[0])  # [9, 64]

        out[f"ep.{i}.n1.g"] = get(f"enc_p.encoder.norm_layers_1.{i}.gamma")
        out[f"ep.{i}.n1.b"] = get(f"enc_p.encoder.norm_layers_1.{i}.beta")

        pf = f"enc_p.encoder.ffn_layers.{i}"
        out[f"ep.{i}.f1.w"] = _conv1d_to_im2col(get(f"{pf}.conv_1.weight"))
        out[f"ep.{i}.f1.b"] = get(f"{pf}.conv_1.bias")
        out[f"ep.{i}.f2.w"] = _conv1d_to_im2col(get(f"{pf}.conv_2.weight"))
        out[f"ep.{i}.f2.b"] = get(f"{pf}.conv_2.bias")

        out[f"ep.{i}.n2.g"] = get(f"enc_p.encoder.norm_layers_2.{i}.gamma")
        out[f"ep.{i}.n2.b"] = get(f"enc_p.encoder.norm_layers_2.{i}.beta")

    out["ep.proj.w"] = _conv1d_k1(get("enc_p.proj.weight"))
    out["ep.proj.b"] = get("enc_p.proj.bias")

    # ---- 2. StochasticDurationPredictor (dp, D=128) ----
    def export_dds(src_p: str, dst_p: str) -> None:
        for l in range(3):
            out[f"{dst_p}.{l}.dw.w"] = np.ascontiguousarray(get(f"{src_p}.convs_sep.{l}.weight")[:, 0, :])
            out[f"{dst_p}.{l}.dw.b"] = get(f"{src_p}.convs_sep.{l}.bias")
            out[f"{dst_p}.{l}.n1.g"] = get(f"{src_p}.norms_1.{l}.gamma")
            out[f"{dst_p}.{l}.n1.b"] = get(f"{src_p}.norms_1.{l}.beta")
            out[f"{dst_p}.{l}.pw.w"] = _conv1d_k1(get(f"{src_p}.convs_1x1.{l}.weight"))
            out[f"{dst_p}.{l}.pw.b"] = get(f"{src_p}.convs_1x1.{l}.bias")
            out[f"{dst_p}.{l}.n2.g"] = get(f"{src_p}.norms_2.{l}.gamma")
            out[f"{dst_p}.{l}.n2.b"] = get(f"{src_p}.norms_2.{l}.beta")

    out["dp.pre.w"] = _conv1d_k1(get("dp.pre.weight"))
    out["dp.pre.b"] = get("dp.pre.bias")
    export_dds("dp.convs", "dp.c")
    out["dp.proj.w"] = _conv1d_k1(get("dp.proj.weight"))
    out["dp.proj.b"] = get("dp.proj.bias")

    out["dp.aff.m"] = np.ascontiguousarray(get("dp.flows.0.m").reshape(2))
    out["dp.aff.ls"] = np.ascontiguousarray(get("dp.flows.0.logs").reshape(2))

    for slot, src_idx in enumerate([7, 5, 3]):
        sp = f"dp.flows.{src_idx}"
        dp = f"dp.f{slot}"
        out[f"{dp}.pre.w"] = _conv1d_k1(get(f"{sp}.pre.weight"))
        out[f"{dp}.pre.b"] = get(f"{sp}.pre.bias")
        export_dds(f"{sp}.convs", f"{dp}.c")
        out[f"{dp}.proj.w"] = _conv1d_k1(get(f"{sp}.proj.weight"))
        out[f"{dp}.proj.b"] = get(f"{sp}.proj.bias")

    # ---- 3. ResidualCouplingBlock (flow, reverse order: 6, 4, 2, 0; 3 WaveNet layers) ----
    for slot, src_idx in enumerate([6, 4, 2, 0]):
        sp = f"flow.flows.{src_idx}"
        dp = f"fl.{slot}"
        out[f"{dp}.pre.w"] = _conv1d_k1(get(f"{sp}.pre.weight"))
        out[f"{dp}.pre.b"] = get(f"{sp}.pre.bias")
        for l in range(3):
            out[f"{dp}.in.{l}.w"] = _conv1d_to_im2col(get(f"{sp}.enc.in_layers.{l}.weight"))
            out[f"{dp}.in.{l}.b"] = get(f"{sp}.enc.in_layers.{l}.bias")
            out[f"{dp}.rs.{l}.w"] = _conv1d_k1(get(f"{sp}.enc.res_skip_layers.{l}.weight"))
            out[f"{dp}.rs.{l}.b"] = get(f"{sp}.enc.res_skip_layers.{l}.bias")
        out[f"{dp}.post.w"] = _conv1d_k1(get(f"{sp}.post.weight"))
        out[f"{dp}.post.b"] = get(f"{sp}.post.bias")

    # ---- 4. MB-iSTFTNet Generator (ups=[4,4], C_init=192, 6 ResBlock2, 4-band PQMF) ----
    out["dc.pre.w"] = _conv1d_to_im2col(get("dec.conv_pre.weight"))
    out["dc.pre.b"] = get("dec.conv_pre.bias")
    for u in range(2):
        out[f"dc.up.{u}.w"] = _convt1d_to_linear(get(f"dec.ups.{u}.weight"))
        out[f"dc.up.{u}.b"] = get(f"dec.ups.{u}.bias")
    for r in range(6):
        for c in range(2):
            out[f"dc.rb.{r}.{c}.w"] = _conv1d_to_im2col(get(f"dec.resblocks.{r}.convs.{c}.weight"))
            out[f"dc.rb.{r}.{c}.b"] = get(f"dec.resblocks.{r}.convs.{c}.bias")
    out["dc.post.w"] = _conv1d_to_im2col(get("dec.conv_post.weight"))
    out["dc.post.b"] = get("dec.conv_post.bias")
    if "dec.pqmf_g" in raw:
        out["dc.pqmf.g"] = np.ascontiguousarray(get("dec.pqmf_g"))
    else:
        _, g_syn = design_pqmf_filters(subbands=4, taps=62, cutoff_ratio=0.142, beta=9.0)
        out["dc.pqmf.g"] = g_syn
    return out


def _should_quant_v7(name: str, arr: np.ndarray) -> bool:
    if arr.ndim != 2:
        return False
    # Keep tiny/sensitive layers (embeddings, rel pos, depthwise convs, conv_post, PQMF) in FP32
    if (
        name in ("ep.emb.w", "dc.post.w", "dc.pqmf.g")
        or ".rk." in name
        or ".rv." in name
        or ".dw." in name
    ):
        return False
    if arr.shape[0] < 32 or arr.shape[1] < 32:
        return False
    return True


def write_vtts_v7_binary(
    tensors: dict[str, np.ndarray],
    out_path: str | Path,
    quant: str = "q4q8",
    sample_rate: int = 22050,
    hop_length: int = 256,
    noise_scale: float = 0.45,
    length_scale: float = 1.0,
    noise_scale_w: float = 0.25,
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
            _should_quant_v7(name, arr)
            and (arr.shape[1] % 32 == 0)
            and ((quant == "q4") or (quant == "q4q8" and not name.startswith("dc.") and not name.startswith("dp.")))
        )
        use_q8 = (
            _should_quant_v7(name, arr)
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

    # Header v7 (64 bytes):
    # u0=version(7), u1=quant_type, u2=sample_rate(22050), u3=hop_length(256), u4=n_vocab(256)
    # u5=inter_ch(128)|(hidden_ch(128)<<16)
    # u6=filter_ch(384)|(n_heads(2)<<16)|(n_layers(6)<<24)
    # u7=up_init_ch(192)|(n_flows(4)<<16)|(wn_layers(3)<<24)
    # u8=up0(4)|(up1(4)<<8)|(up2(0)<<16)|(resblock_type(2)<<24)
    # u9=n_tensors
    # u10=subbands(4)|(istft_n_fft(16)<<8)|(istft_hop(4)<<16)|(pqmf_taps(62)<<24)
    # u11=0
    u5 = 128 | (128 << 16)
    u6 = 384 | (2 << 16) | (6 << 24)
    u7 = 192 | (4 << 16) | (3 << 24)
    u8 = 4 | (4 << 8) | (0 << 16) | (2 << 24)
    u10 = 4 | (16 << 8) | (4 << 16) | (62 << 24)

    header = struct.pack(
        "<4s12I3f",
        VTTS_MAGIC,
        VTTS_VERSION_7,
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
        float(noise_scale),
        float(length_scale),
        float(noise_scale_w),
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


def export_npz_to_vtts_v7(
    npz_path: str | Path,
    out_path: str | Path,
    quant: str = "q4q8",
    noise_scale: float = 0.45,
    length_scale: float = 1.0,
    noise_scale_w: float = 0.25,
) -> Path:
    data = np.load(npz_path)
    raw = {k: data[k] for k in data.files}
    tensors = prepare_tensors_v7(raw)
    return write_vtts_v7_binary(
        tensors,
        out_path,
        quant=quant,
        noise_scale=noise_scale,
        length_scale=length_scale,
        noise_scale_w=noise_scale_w,
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("npz", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--quant", choices=["fp32", "q8", "q4q8", "q4"], default="q4q8")
    ap.add_argument("--noise-scale", type=float, default=0.45)
    ap.add_argument("--length-scale", type=float, default=1.0)
    ap.add_argument("--noise-scale-w", type=float, default=0.25)
    args = ap.parse_args()
    p = export_npz_to_vtts_v7(
        args.npz,
        args.out,
        quant=args.quant,
        noise_scale=args.noise_scale,
        length_scale=args.length_scale,
        noise_scale_w=args.noise_scale_w,
    )
    print(f"Exported v7 {args.quant.upper()} -> {p} ({p.stat().st_size / 1e6:.2f} MB)")
