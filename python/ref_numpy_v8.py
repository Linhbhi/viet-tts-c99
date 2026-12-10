"""Pure-NumPy reference implementation of VietTTS-C99 v8 (5-Speaker Distilled ConvNeXt + MB-iSTFTNet Snake)."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from export_bin import DTYPE_FP32, DTYPE_INT8_PER_CH, VTTS_MAGIC
from export_bin_v5 import DTYPE_INT4_G32
from export_bin_v7 import design_pqmf_filters
from export_bin_v8 import VTTS_VERSION_8, prepare_tensors_v8, write_vtts_v8_binary
from ref_numpy_v2 import _conv1d_dw_dilated, _layernorm_affine, _linear
from ref_numpy_v5 import _conv1d_im2col, _convt1d_scatter, _gelu_exact
from ref_numpy_v7 import _istft_small_np, _pqmf_synthesis_np


def _snake_np(x: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """BigVGAN Snake activation: x + (1 / alpha) * sin^2(alpha * x), alpha > 0."""
    a = np.maximum(alpha[None, :], 1e-4)
    s = np.sin(a * x)
    return (x + (s * s) / a).astype(np.float32)


def _convnext_np(x: np.ndarray, tensors: dict[str, np.ndarray], pfx: str) -> np.ndarray:
    h = _conv1d_dw_dilated(x, tensors[f"{pfx}.dw.w"], tensors[f"{pfx}.dw.b"], dilation=1)
    h = _layernorm_affine(h, tensors[f"{pfx}.ln.g"], tensors[f"{pfx}.ln.b"])
    h = _linear(h, tensors[f"{pfx}.p1.w"], tensors[f"{pfx}.p1.b"])
    h = _gelu_exact(h)
    h = _linear(h, tensors[f"{pfx}.p2.w"], tensors[f"{pfx}.p2.b"])
    return (x + h * tensors[f"{pfx}.gm"][None, :]).astype(np.float32)


def load_vtts_v8_binary(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    buf = Path(path).read_bytes()
    assert buf[:4] == VTTS_MAGIC
    u = struct.unpack_from("<12I3f", buf, 4)
    ver, qtype, sr, hop, n_vocab, u5, u6, u7, u8, n_tensors, u10, _u11, _ns, ls, _nsw = u
    assert ver == VTTS_VERSION_8, f"Expected version 8, got {ver}"
    meta = {
        "version": ver,
        "quant_type": qtype,
        "sample_rate": sr,
        "hop_length": hop,
        "n_vocab": n_vocab,
        "z_ch": u5 & 0xFFFF,
        "d_acoustic": (u5 >> 16) & 0xFFFF,
        "n_speakers": u6 & 0xFFFF,
        "tok_layers": (u6 >> 16) & 0xFF,
        "frm_layers": (u6 >> 24) & 0xFF,
        "dec_init_ch": u7 & 0xFFFF,
        "ups": [u8 & 0xFF, (u8 >> 8) & 0xFF],
        "subbands": u10 & 0xFF,
        "istft_n_fft": (u10 >> 8) & 0xFF,
        "istft_hop": (u10 >> 16) & 0xFF,
        "pqmf_taps": (u10 >> 24) & 0xFF,
        "length_scale": ls,
    }
    tensors: dict[str, np.ndarray] = {}
    for i in range(n_tensors):
        off = 64 + i * 64
        name_raw, dtype, ndims, s0, s1, s2, data_off, sc_off = struct.unpack_from("<28s5I2Q", buf, off)
        name = name_raw.split(b"\x00", 1)[0].decode("ascii")
        shape = (s0,) if ndims == 1 else ((s0, s1) if ndims == 2 else (s0, s1, s2))
        count = int(np.prod(shape))
        if dtype == DTYPE_FP32:
            arr = np.frombuffer(buf, dtype=np.float32, count=count, offset=data_off).reshape(shape).copy()
        elif dtype == DTYPE_INT8_PER_CH:
            q = np.frombuffer(buf, dtype=np.int8, count=count, offset=data_off).reshape(shape)
            sc = np.frombuffer(buf, dtype=np.float32, count=s0, offset=sc_off)
            arr = q.astype(np.float32) * sc[:, None]
        elif dtype == DTYPE_INT4_G32:
            ng = s1 // 32
            packed = np.frombuffer(buf, dtype=np.uint8, count=s0 * (s1 // 2), offset=data_off).reshape(s0, ng, 16)
            sc = np.frombuffer(buf, dtype=np.float16, count=s0 * ng, offset=sc_off).reshape(s0, ng).astype(np.float32)
            lo = (packed & 0x0F).astype(np.float32) - 8.0
            hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
            arr = (np.concatenate([lo, hi], axis=-1) * sc[:, :, None]).reshape(s0, s1)
        else:
            raise ValueError(f"Unsupported dtype {dtype}")
        tensors[name] = arr
    return meta, tensors


def apply_punctuation_pauses(
    token_ids: list[int],
    w_int: np.ndarray,
    lscale: float,
) -> np.ndarray:
    """Enforce natural comma (~230 ms) and period (~440 ms) pauses when natural_flow is enabled."""
    out = w_int.copy()
    L = len(token_ids)
    for i, tid in enumerate(token_ids):
        if tid not in (4, 5):  # VTTS_TOK_COMMA=4, VTTS_TOK_PERIOD=5
            continue
        if i > 0 and token_ids[i - 1] in (4, 5):
            out[i] = 1
            continue
        has_more_speech = any(nt not in (0, 2, 4, 5) for nt in token_ids[i + 1 :])
        base = (38.0 if tid == 5 else 20.0) if has_more_speech else 6.0
        target = max(1, int(math.floor(base * lscale + 0.5)))
        if out[i] < target:
            out[i] = min(128, target)
    return out


def forward_v8_numpy(
    meta: dict[str, Any],
    tensors: dict[str, np.ndarray],
    token_ids: list[int],
    speaker_id: int = 0,
    speed: float = 1.0,
    natural_flow: bool = False,
) -> np.ndarray:
    ids = np.asarray(token_ids, dtype=np.int64)
    L = len(ids)
    n_spk = int(meta["n_speakers"])
    sid = max(0, min(n_spk - 1, int(speaker_id)))
    tok_layers = int(meta["tok_layers"])
    frm_layers = int(meta["frm_layers"])
    subbands = int(meta["subbands"])
    n_fft = int(meta["istft_n_fft"])
    istft_hop = int(meta["istft_hop"])
    n_bins = n_fft // 2 + 1

    # 1. Token + Speaker Embeddings + Token-Context ConvNeXt
    spk = tensors["ac.spk.w"][sid][None, :]  # [1, D_a]
    h = tensors["ac.emb.w"][ids] + spk       # [L, D_a]
    for i in range(tok_layers):
        h = _convnext_np(h, tensors, f"tk.{i}")

    # 2. Duration Predictor
    dh = h.copy()
    for i in range(2):
        y = _conv1d_dw_dilated(dh, tensors[f"du.{i}.dw.w"], tensors[f"du.{i}.dw.b"], dilation=1)
        y = _layernorm_affine(y, tensors[f"du.{i}.ln.g"], tensors[f"du.{i}.ln.b"])
        y = _gelu_exact(y)
        y = _linear(y, tensors[f"du.{i}.pw.w"], tensors[f"du.{i}.pw.b"])
        dh = dh + y
    logw = _linear(dh, tensors["du.out.w"], tensors["du.out.b"])[:, 0]
    lscale = float(meta["length_scale"]) / max(0.25, speed)
    wf = np.exp(np.clip(logw, -6.0, 5.0)) * lscale
    w_int = np.clip(np.floor(wf + 0.5).astype(np.int32), 1, 128)
    if natural_flow:
        w_int = apply_punctuation_pauses(token_ids, w_int, lscale)
    T = int(np.sum(w_int))

    # 3. Length Regulator + Intra-Phoneme Phase [pos, 1-pos, sin(pi*pos), cos(pi*pos)]
    h_exp = np.repeat(h, w_int, axis=0)  # [T, D_a]
    phase_feats = np.zeros((T, 4), dtype=np.float32)
    cur = 0
    for i in range(L):
        d = int(w_int[i])
        for k in range(d):
            pos = (float(k) + 0.5) / float(d)
            phase_feats[cur + k, 0] = pos
            phase_feats[cur + k, 1] = 1.0 - pos
            phase_feats[cur + k, 2] = math.sin(math.pi * pos)
            phase_feats[cur + k, 3] = math.cos(math.pi * pos)
        cur += d
    h_frm = h_exp + _linear(phase_feats, tensors["ac.ph.w"], tensors["ac.ph.b"]) + spk

    # 4. Frame-Rate Acoustic ConvNeXt -> z_hat [T, 192]
    for i in range(frm_layers):
        h_frm = _convnext_np(h_frm, tensors, f"fr.{i}")
    h_frm = _layernorm_affine(h_frm, tensors["ac.ln.g"], tensors["ac.ln.b"])
    z = _linear(h_frm, tensors["ac.out.w"], tensors["ac.out.b"])  # [T, 192]

    # 5. MB-iSTFTNet + BigVGAN Snake Decoder
    x = _conv1d_im2col(z, tensors["dc.pre.w"], tensors["dc.pre.b"], k=7, dilation=1)
    x = x + tensors["dc.spk.w"][sid][None, :]
    ups = meta["ups"]
    ks = [3, 5, 7]
    dils = [1, 3]
    for u_idx, u in enumerate(ups):
        x = _snake_np(x, tensors[f"dc.ua.{u_idx}"])
        x = _convt1d_scatter(x, tensors[f"dc.up.{u_idx}.w"], tensors[f"dc.up.{u_idx}.b"], stride=u, k=u * 2)
        rb_sum = np.zeros_like(x)
        for j, k in enumerate(ks):
            r_idx = u_idx * 3 + j
            xr = x
            for c_idx, dil in enumerate(dils):
                xt = _snake_np(xr, tensors[f"dc.ra.{r_idx}.{c_idx}"])
                xt = _conv1d_im2col(xt, tensors[f"dc.rb.{r_idx}.{c_idx}.w"], tensors[f"dc.rb.{r_idx}.{c_idx}.b"], k=k, dilation=dil)
                xr = xr + xt
            rb_sum += xr
        x = rb_sum * (1.0 / 3.0)

    x = _snake_np(x, tensors["dc.pa"])
    if x.shape[0] > 1:
        x = np.concatenate([x[1:2, :], x], axis=0)
    else:
        x = np.concatenate([x[0:1, :], x], axis=0)
    post = _conv1d_im2col(x, tensors["dc.post.w"], tensors["dc.post.b"], k=7, dilation=1)

    F = post.shape[0]
    sub_wavs = np.zeros((subbands, (F - 1) * istft_hop), dtype=np.float32)
    stride_ch = n_fft + 2
    for b in range(subbands):
        x_mag = post[:, b * stride_ch : b * stride_ch + n_bins].T
        x_phs = post[:, b * stride_ch + n_bins : (b + 1) * stride_ch].T
        spec = np.exp(np.clip(x_mag, -10.0, 6.0))
        phase = math.pi * np.sin(x_phs)
        sub_wavs[b] = _istft_small_np(spec * np.cos(phase), spec * np.sin(phase), n_fft=n_fft, hop=istft_hop)
    y = _pqmf_synthesis_np(sub_wavs, tensors["dc.pqmf.g"])
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def generate_random_vtts_v8(
    out_fp32: Path, out_q8: Path, out_q4q8: Path, out_q4: Path,
    d_acoustic: int = 128, tok_layers: int = 3, frm_layers: int = 5, dec_init_ch: int = 192,
    n_speakers: int = 5, seed: int = 8,
) -> None:
    rng = np.random.default_rng(seed)
    raw: dict[str, np.ndarray] = {}

    def r(shape: tuple[int, ...], s: float = 0.04) -> np.ndarray:
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def z(shape: tuple[int, ...]) -> np.ndarray:
        return np.zeros(shape, dtype=np.float32)

    def ones(shape: tuple[int, ...], v: float = 1.0) -> np.ndarray:
        return np.full(shape, v, dtype=np.float32)

    D = d_acoustic
    raw["emb_tok.weight"] = r((256, D), 0.1)
    raw["emb_spk.weight"] = r((n_speakers, D), 0.1)

    def add_cn(pfx: str, k: int) -> None:
        raw[f"{pfx}.dwconv.weight"] = r((D, 1, k))
        raw[f"{pfx}.dwconv.bias"] = z((D,))
        raw[f"{pfx}.norm.weight"] = ones((D,))
        raw[f"{pfx}.norm.bias"] = z((D,))
        raw[f"{pfx}.pwconv1.weight"] = r((2 * D, D))
        raw[f"{pfx}.pwconv1.bias"] = z((2 * D,))
        raw[f"{pfx}.pwconv2.weight"] = r((D, 2 * D))
        raw[f"{pfx}.pwconv2.bias"] = z((D,))
        raw[f"{pfx}.gamma"] = ones((D,), 0.5)

    for i in range(tok_layers):
        add_cn(f"tok_blocks.{i}", 5)
    for i in range(2):
        raw[f"dur_dw.{i}.weight"] = r((D, 1, 3))
        raw[f"dur_dw.{i}.bias"] = z((D,))
        raw[f"dur_ln.{i}.weight"] = ones((D,))
        raw[f"dur_ln.{i}.bias"] = z((D,))
        raw[f"dur_pw.{i}.weight"] = r((D, D))
        raw[f"dur_pw.{i}.bias"] = z((D,))
    raw["dur_out.weight"] = r((1, D), 0.02)
    raw["dur_out.bias"] = ones((1,), 1.6)  # ~5 frames/phoneme avg
    raw["phase_proj.weight"] = r((D, 4), 0.05)
    raw["phase_proj.bias"] = z((D,))
    for i in range(frm_layers):
        add_cn(f"frm_blocks.{i}", 7)
    raw["frm_ln.weight"] = ones((D,))
    raw["frm_ln.bias"] = z((D,))
    raw["z_proj.weight"] = r((192, D))
    raw["z_proj.bias"] = z((192,))

    raw["dec.conv_pre.weight"] = r((dec_init_ch, 192, 7))
    raw["dec.conv_pre.bias"] = z((dec_init_ch,))
    raw["dec.spk_emb.weight"] = r((n_speakers, dec_init_ch), 0.1)
    ch = dec_init_ch
    for u_idx, u in enumerate((4, 4)):
        nxt = ch // 2
        raw[f"dec.up_acts.{u_idx}.alpha"] = ones((1, ch, 1), 1.0)
        raw[f"dec.ups.{u_idx}.weight"] = r((ch, nxt, u * 2))
        raw[f"dec.ups.{u_idx}.bias"] = z((nxt,))
        for j, k in enumerate((3, 5, 7)):
            r_idx = u_idx * 3 + j
            for c_idx in range(2):
                raw[f"dec.resblocks.{r_idx}.acts.{c_idx}.alpha"] = ones((1, nxt, 1), 1.0)
                raw[f"dec.resblocks.{r_idx}.convs.{c_idx}.weight"] = r((nxt, nxt, k))
                raw[f"dec.resblocks.{r_idx}.convs.{c_idx}.bias"] = z((nxt,))
        ch = nxt
    raw["dec.post_act.alpha"] = ones((1, ch, 1), 1.0)
    raw["dec.conv_post.weight"] = r((72, ch, 7), 0.02)
    raw["dec.conv_post.bias"] = np.concatenate([np.full(9, -3.0, dtype=np.float32), np.zeros(9, dtype=np.float32)] * 4)
    _, g_syn = design_pqmf_filters(subbands=4, taps=62, cutoff_ratio=0.142, beta=9.0)
    raw["dec.pqmf_g"] = g_syn

    tensors = prepare_tensors_v8(raw, tok_layers=tok_layers, frm_layers=frm_layers)
    for q, fp in [("fp32", out_fp32), ("q8", out_q8), ("q4q8", out_q4q8), ("q4", out_q4)]:
        write_vtts_v8_binary(
            tensors, fp, quant=q, d_acoustic=d_acoustic, tok_layers=tok_layers,
            frm_layers=frm_layers, dec_init_ch=dec_init_ch, n_speakers=n_speakers,
        )
