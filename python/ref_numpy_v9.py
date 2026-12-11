"""Pure-NumPy reference implementation of VietTTS-C99 v9 (Mel80+F0 + Token Attention + Harmonic NSF MB-iSTFTNet)."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from export_bin_v8 import DTYPE_FP32, DTYPE_INT4_G32, DTYPE_INT8_PER_CH, VTTS_MAGIC
from export_bin_v9 import VTTS_VERSION_9
from ref_numpy_v8 import (
    DEFAULT_FADE_MS,
    MIN_PHONEME_FRAMES,
    _conv1d_dw_dilated,
    _conv1d_im2col,
    _convnext_np,
    _convt1d_scatter,
    _gelu_exact,
    _istft_small_np,
    _layernorm_affine,
    _linear,
    _pqmf_synthesis_np,
    _snake_np,
    apply_fade_np,
    apply_punctuation_pauses,
    is_speech_token,
    synthesize_text_chunks_np,
)


def _sinusoidal_pe_np(L: int, D: int) -> np.ndarray:
    pos = np.arange(L, dtype=np.float32)[:, None]
    half = D // 2
    div = np.exp(np.arange(half, dtype=np.float32) * (-math.log(10000.0) / float(half)))[None, :]
    ang = pos * div
    pe = np.zeros((L, D), dtype=np.float32)
    pe[:, 0::2] = np.sin(ang)
    pe[:, 1::2] = np.cos(ang)
    return pe


def _pre_ln_mha_block_np(x: np.ndarray, tensors: dict[str, np.ndarray], pfx: str, n_heads: int) -> np.ndarray:
    L, D = x.shape
    hd = D // n_heads
    scale = 1.0 / math.sqrt(float(hd))

    h = _layernorm_affine(x, tensors[f"{pfx}.n1.g"], tensors[f"{pfx}.n1.b"])
    qkv = _linear(h, tensors[f"{pfx}.qkv.w"], tensors[f"{pfx}.qkv.b"])  # [L, 3D]
    q = qkv[:, 0:D].reshape(L, n_heads, hd)
    k = qkv[:, D : 2 * D].reshape(L, n_heads, hd)
    v = qkv[:, 2 * D : 3 * D].reshape(L, n_heads, hd)

    att_out = np.zeros((L, n_heads, hd), dtype=np.float32)
    for hh in range(n_heads):
        sc = (q[:, hh, :] @ k[:, hh, :].T) * scale  # [L, L]
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        w = np.exp(sc)
        w = w / (np.sum(w, axis=-1, keepdims=True) + 1e-12)
        att_out[:, hh, :] = w @ v[:, hh, :]
    att_flat = att_out.reshape(L, D)
    x = x + _linear(att_flat, tensors[f"{pfx}.o.w"], tensors[f"{pfx}.o.b"])

    h2 = _layernorm_affine(x, tensors[f"{pfx}.n2.g"], tensors[f"{pfx}.n2.b"])
    h2 = _gelu_exact(_linear(h2, tensors[f"{pfx}.f1.w"], tensors[f"{pfx}.f1.b"]))
    h2 = _linear(h2, tensors[f"{pfx}.f2.w"], tensors[f"{pfx}.f2.b"])
    return (x + h2).astype(np.float32)


def _linear_upsample_align_false_np(x: np.ndarray, scale: int) -> np.ndarray:
    """Exact match to F.interpolate(x[1,1,T], scale_factor=scale, mode='linear', align_corners=False)."""
    T = len(x)
    N = T * scale
    idx = (np.arange(N, dtype=np.float64) + 0.5) / float(scale) - 0.5
    idx = np.clip(idx, 0.0, max(0.0, float(T - 1)))
    i0 = np.floor(idx).astype(np.int64)
    i1 = np.minimum(i0 + 1, T - 1)
    frac = (idx - i0).astype(np.float32)
    return ((1.0 - frac) * x[i0] + frac * x[i1]).astype(np.float32)


def _conv1d_strided_np(x: np.ndarray, w_im2col: np.ndarray, b: np.ndarray, k: int, stride: int, pad: int) -> np.ndarray:
    """x: [T_in, C_in], w_im2col: [C_out, C_in*k] -> [T_out, C_out]."""
    T_in, C_in = x.shape
    T_out = (T_in + 2 * pad - k) // stride + 1
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="constant")
    cols = np.zeros((T_out, C_in * k), dtype=np.float32)
    for t in range(T_out):
        base = t * stride
        cols[t] = xp[base : base + k].reshape(-1)
    return (cols @ w_im2col.T + b[None, :]).astype(np.float32)


def load_vtts_v9_binary(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    data = Path(path).read_bytes()
    magic, version, qtype, sr, hop, n_vocab, u5, u6, u7, u8, n_tensors, u10, _, ns, ls, nsw = struct.unpack(
        "<4sIIIIIIIIIIIifff", data[:64]
    )
    assert magic == VTTS_MAGIC and version == VTTS_VERSION_9, f"Not a v9 .vtts file (v={version})"
    meta = {
        "version": version,
        "quant_type": qtype,
        "sample_rate": sr,
        "hop_length": hop,
        "n_vocab": n_vocab,
        "mel_bins": u5 & 0xFFFF,
        "d_acoustic": (u5 >> 16) & 0xFFFF,
        "n_speakers": u6 & 0xFFFF,
        "tok_conv_layers": (u6 >> 16) & 0xFF,
        "frm_layers": (u6 >> 24) & 0xFF,
        "dec_init_ch": u7 & 0xFFFF,
        "tok_attn_layers": (u7 >> 16) & 0xFF,
        "n_heads": (u7 >> 24) & 0xFF,
        "subbands": u10 & 0xFF,
        "istft_n_fft": (u10 >> 8) & 0xFF,
        "istft_hop": (u10 >> 16) & 0xFF,
        "pqmf_taps": (u10 >> 24) & 0xFF,
        "length_scale": ls,
    }
    tensors: dict[str, np.ndarray] = {}
    for i in range(n_tensors):
        off = 64 + i * 64
        nb, dtype, ndims, s0, s1, s2, data_off, sc_off = struct.unpack("<28sIIIIIQQ", data[off : off + 64])
        name = nb.split(b"\x00", 1)[0].decode("ascii")
        shape = (s0,) if ndims == 1 else ((s0, s1) if ndims == 2 else (s0, s1, s2))
        count = int(np.prod(shape))
        if dtype == DTYPE_FP32:
            arr = np.frombuffer(data, dtype="<f4", count=count, offset=data_off).reshape(shape).copy()
        elif dtype == DTYPE_INT8_PER_CH:
            q = np.frombuffer(data, dtype=np.int8, count=count, offset=data_off).reshape(shape)
            sc = np.frombuffer(data, dtype="<f4", count=s0, offset=sc_off)
            arr = q.astype(np.float32) * sc[:, None]
        elif dtype == DTYPE_INT4_G32:
            packed = np.frombuffer(data, dtype=np.uint8, count=s0 * (s1 // 2), offset=data_off).reshape(s0, s1 // 2)
            sc = np.frombuffer(data, dtype="<f2", count=s0 * (s1 // 32), offset=sc_off).astype(np.float32).reshape(s0, s1 // 32)
            lo = (packed & 0x0F).astype(np.int16) - 8
            hi = ((packed >> 4) & 0x0F).astype(np.int16) - 8
            q = np.empty((s0, s1), dtype=np.float32)
            q[:, 0::2] = lo
            q[:, 1::2] = hi
            arr = (q.reshape(s0, s1 // 32, 32) * sc[:, :, None]).reshape(s0, s1)
        else:
            raise ValueError(f"Unknown dtype {dtype}")
        tensors[name] = arr
    return meta, tensors


def forward_v9_numpy(
    meta: dict[str, Any],
    tensors: dict[str, np.ndarray],
    token_ids: list[int],
    speaker_id: int = 0,
    speed: float = 1.0,
    natural_flow: bool = False,
) -> np.ndarray:
    L = len(token_ids)
    D = meta["d_acoustic"]
    sid = max(0, min(speaker_id, meta["n_speakers"] - 1))
    spk = tensors["ac.spk.w"][sid]

    # 1. Token embeddings + local ConvNeXt + global Pre-LN MHA
    h = tensors["ac.emb.w"][np.array(token_ids, dtype=np.int64)] + spk[None, :]
    for i in range(meta["tok_conv_layers"]):
        h = _convnext_np(h, tensors, f"tk.{i}")
    if meta["tok_attn_layers"] > 0:
        h = h + _sinusoidal_pe_np(L, D)
        for i in range(meta["tok_attn_layers"]):
            h = _pre_ln_mha_block_np(h, tensors, f"ta.{i}", meta["n_heads"])

    # 2. Duration predictor
    dh = h.copy()
    for i in range(2):
        y = _conv1d_dw_dilated(dh, tensors[f"du.{i}.dw.w"], tensors[f"du.{i}.dw.b"], dilation=1)
        y = _gelu_exact(_layernorm_affine(y, tensors[f"du.{i}.ln.g"], tensors[f"du.{i}.ln.b"]))
        dh = dh + _linear(y, tensors[f"du.{i}.pw.w"], tensors[f"du.{i}.pw.b"])
    logw = _linear(dh, tensors["du.out.w"], tensors["du.out.b"])[:, 0]
    lscale = meta["length_scale"] / max(0.25, float(speed))
    wf = np.exp(np.clip(logw, -6.0, 5.0)) * lscale
    w_int = np.clip(np.floor(wf + 0.5).astype(np.int32), 1, 128)
    if natural_flow:
        w_int = apply_punctuation_pauses(token_ids, w_int, lscale)
    for i, tid in enumerate(token_ids):
        if is_speech_token(int(tid)) and w_int[i] < MIN_PHONEME_FRAMES:
            w_int[i] = MIN_PHONEME_FRAMES
    T = int(np.sum(w_int))

    # 3. Length regulator + 4-ch phase
    h_exp = np.zeros((T, D), dtype=np.float32)
    ph = np.zeros((T, 4), dtype=np.float32)
    cur = 0
    for i in range(L):
        d = int(w_int[i])
        h_exp[cur : cur + d] = h[i]
        pos = (np.arange(d, dtype=np.float32) + 0.5) / float(d)
        ph[cur : cur + d, 0] = pos
        ph[cur : cur + d, 1] = 1.0 - pos
        ph[cur : cur + d, 2] = np.sin(math.pi * pos)
        ph[cur : cur + d, 3] = np.cos(math.pi * pos)
        cur += d

    # 4. Frame-rate ConvNeXt -> [mel80, log_f0, uv_logit]
    hf = h_exp + _linear(ph, tensors["ac.ph.w"], tensors["ac.ph.b"]) + spk[None, :]
    for i in range(meta["frm_layers"]):
        hf = _convnext_np(hf, tensors, f"fr.{i}")
    hf = _layernorm_affine(hf, tensors["ac.ln.g"], tensors["ac.ln.b"])
    out82 = _linear(hf, tensors["ac.out.w"], tensors["ac.out.b"])  # [T, 82]
    mel = out82[:, :80]
    f0_hz = np.clip(np.exp(np.clip(out82[:, 80], 3.8, 6.4)), 50.0, 550.0).astype(np.float32)
    uv = (out82[:, 81] > 0.0).astype(np.float32)

    # 5. Deterministic Anti-Aliased 8-Harmonic Excitation @ fs_sub = 5512.5 Hz (T * 64)
    fs_sub = float(meta["sample_rate"]) / 4.0  # 5512.5 Hz
    f0_sub = _linear_upsample_align_false_np(f0_hz, 64)
    uv_sub = (_linear_upsample_align_false_np(uv, 64) > 0.5).astype(np.float32)
    N_sub = T * 64
    phi = np.cumsum(2.0 * math.pi * f0_sub.astype(np.float64) / fs_sub)
    phi = np.mod(phi, 2.0 * math.pi)
    harm_mat = np.zeros((N_sub, 8), dtype=np.float32)
    nyq_safe = 0.47 * fs_sub  # ~2590.9 Hz
    for k in range(1, 9):
        mask = (k * f0_sub < nyq_safe).astype(np.float32) * uv_sub
        harm_mat[:, k - 1] = np.sin((k * phi) % (2.0 * math.pi)).astype(np.float32) * mask
    harm_mix = np.tanh(_linear(harm_mat, tensors["dc.sh.w"], tensors["dc.sh.b"])[:, 0]).astype(np.float32)
    src_64 = np.stack([harm_mix, uv_sub], axis=-1)  # [T*64, 2]

    s0 = _conv1d_strided_np(src_64, tensors["dc.s0.w"], tensors["dc.s0.b"], k=32, stride=16, pad=8)  # [T*4, C1]
    s1 = _conv1d_strided_np(src_64, tensors["dc.s1.w"], tensors["dc.s1.b"], k=8, stride=4, pad=2)   # [T*16, C2]
    src_feats = [s0, s1]

    # 6. MB-iSTFTNet + BigVGAN Snake + Source Injection
    x = _conv1d_im2col(mel, tensors["dc.pre.w"], tensors["dc.pre.b"], k=7, dilation=1)
    x = x + tensors["dc.spk.w"][sid][None, :]
    for u in range(2):
        x = _snake_np(x, tensors[f"dc.ua.{u}"])
        x = _convt1d_scatter(x, tensors[f"dc.up.{u}.w"], tensors[f"dc.up.{u}.b"], stride=4, k=8)
        x = x + src_feats[u]
        xs = np.zeros_like(x)
        for j, rk in enumerate((3, 5, 7)):
            r = u * 3 + j
            rb = x.copy()
            for c, dil in enumerate((1, 3)):
                xt = _snake_np(rb, tensors[f"dc.ra.{r}.{c}"])
                xt = _conv1d_im2col(xt, tensors[f"dc.rb.{r}.{c}.w"], tensors[f"dc.rb.{r}.{c}.b"], k=rk, dilation=dil)
                rb = rb + xt
            xs = xs + rb
        x = xs / 3.0

    x = _snake_np(x, tensors["dc.pa"])
    ref0 = x[1:2] if x.shape[0] > 1 else x[0:1]
    x_pad = np.concatenate([ref0, x], axis=0)
    post = _conv1d_im2col(x_pad, tensors["dc.post.w"], tensors["dc.post.b"], k=7, dilation=1)
    subbands = meta["subbands"]
    n_fft = meta["istft_n_fft"]
    hop_i = meta["istft_hop"]
    n_bins = n_fft // 2 + 1
    F_pad = post.shape[0]
    post = post.reshape(F_pad, subbands, 2 * n_bins)
    sub_wavs = np.zeros((subbands, (F_pad - 1) * hop_i), dtype=np.float32)
    for b in range(subbands):
        mag = np.exp(np.clip(post[:, b, :n_bins], -10.0, 6.0))
        phs = math.pi * np.sin(post[:, b, n_bins:])
        sub_wavs[b] = _istft_small_np((mag * np.cos(phs)).T, (mag * np.sin(phs)).T, n_fft=n_fft, hop=hop_i)
    pcm = _pqmf_synthesis_np(sub_wavs, tensors["dc.pqmf.g"])
    pcm = np.clip(pcm, -1.0, 1.0).astype(np.float32)
    return apply_fade_np(pcm, int(meta["sample_rate"]), DEFAULT_FADE_MS)
