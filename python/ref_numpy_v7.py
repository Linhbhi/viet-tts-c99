"""Pure-NumPy reference implementation of VietTTS-C99 v7 (MB-iSTFT-VITS-Lite) for exact C99 parity."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from export_bin import DTYPE_FP32, DTYPE_INT8_PER_CH, VTTS_MAGIC
from export_bin_v5 import DTYPE_INT4_G32
from export_bin_v7 import VTTS_VERSION_7, design_pqmf_filters, prepare_tensors_v7, write_vtts_v7_binary
from ref_numpy_v2 import _layernorm_affine, _linear
from ref_numpy_v3 import deterministic_gaussian
from ref_numpy_v5 import (
    _conv1d_im2col,
    _convt1d_scatter,
    _dds_conv,
    _rel_self_attn,
    _rqs_inverse_scalar,
)


def load_vtts_v7_binary(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    buf = Path(path).read_bytes()
    magic = buf[:4]
    assert magic == VTTS_MAGIC
    u = struct.unpack_from("<12I3f", buf, 4)
    ver, qtype, sr, hop, n_vocab, u5, u6, u7, u8, n_tensors, u10, _u11, ns, ls, nsw = u
    assert ver == VTTS_VERSION_7, f"Expected version 7, got {ver}"
    meta = {
        "version": ver,
        "quant_type": qtype,
        "sample_rate": sr,
        "hop_length": hop,
        "n_vocab": n_vocab,
        "inter_ch": u5 & 0xFFFF,
        "hidden_ch": (u5 >> 16) & 0xFFFF,
        "filter_ch": u6 & 0xFFFF,
        "n_heads": (u6 >> 16) & 0xFF,
        "n_layers": (u6 >> 24) & 0xFF,
        "up_init_ch": u7 & 0xFFFF,
        "n_flows": (u7 >> 16) & 0xFF,
        "wn_layers": (u7 >> 24) & 0xFF,
        "ups": [u8 & 0xFF, (u8 >> 8) & 0xFF],
        "resblock_type": (u8 >> 24) & 0xFF,
        "subbands": u10 & 0xFF,
        "istft_n_fft": (u10 >> 8) & 0xFF,
        "istft_hop": (u10 >> 16) & 0xFF,
        "pqmf_taps": (u10 >> 24) & 0xFF,
        "noise_scale": ns,
        "length_scale": ls,
        "noise_scale_w": nsw,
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
            q_full = np.concatenate([lo, hi], axis=-1)
            arr = (q_full * sc[:, :, None]).reshape(s0, s1)
        else:
            raise ValueError(f"Unsupported dtype {dtype}")
        tensors[name] = arr
    return meta, tensors


def _istft_small_np(re: np.ndarray, im: np.ndarray, n_fft: int = 16, hop: int = 4) -> np.ndarray:
    """Exact center=True periodic Hann iSTFT matching torch.istft (re, im: [n_bins, F])."""
    n_bins, F = re.shape
    out_len = (F - 1) * hop
    full_len = out_len + n_fft
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32)
    cos_t = np.zeros((n_fft, n_bins), dtype=np.float32)
    sin_t = np.zeros((n_fft, n_bins), dtype=np.float32)
    for n in range(n_fft):
        for k in range(n_bins):
            scale = (1.0 / n_fft) if (k == 0 or k == n_bins - 1) else (2.0 / n_fft)
            ang = 2.0 * np.pi * k * n / n_fft
            cos_t[n, k] = scale * np.cos(ang) * win[n]
            sin_t[n, k] = scale * np.sin(ang) * win[n]

    y = np.zeros(full_len, dtype=np.float32)
    env = np.zeros(full_len, dtype=np.float32)
    win_sq = win * win
    for t in range(F):
        pos = t * hop
        y[pos : pos + n_fft] += cos_t @ re[:, t] - sin_t @ im[:, t]
        env[pos : pos + n_fft] += win_sq
    pad = n_fft // 2
    return (y[pad : pad + out_len] / np.maximum(env[pad : pad + out_len], 1e-8)).astype(np.float32)


def _pqmf_synthesis_np(subbands: np.ndarray, g_syn: np.ndarray) -> np.ndarray:
    """Polyphase 4-band PQMF synthesis matching PyTorch PQMF.synthesis (subbands: [K, T_sub], g_syn: [K, M+1])."""
    K, T_sub = subbands.shape
    M_plus_1 = g_syn.shape[1]
    pad = (M_plus_1 - 1) // 2
    T_out = T_sub * K
    up = np.zeros((K, T_out), dtype=np.float32)
    up[:, 0::K] = subbands * float(K)
    y = np.zeros(T_out, dtype=np.float32)
    for k in range(K):
        up_p = np.pad(up[k], (pad, pad))
        y += np.correlate(up_p, g_syn[k], mode="valid").astype(np.float32)
    return y


def forward_v7_numpy(
    meta: dict[str, Any],
    tensors: dict[str, np.ndarray],
    token_ids: list[int],
    speed: float = 1.0,
) -> np.ndarray:
    ids = np.asarray(token_ids, dtype=np.int64)
    L = len(ids)
    D = int(meta["inter_ch"])  # 128
    half = D // 2              # 64
    n_layers = int(meta["n_layers"])
    n_heads = int(meta["n_heads"])
    n_flows = int(meta["n_flows"])
    wn_layers = int(meta["wn_layers"])
    subbands = int(meta["subbands"])
    n_fft = int(meta["istft_n_fft"])
    istft_hop = int(meta["istft_hop"])
    n_bins = n_fft // 2 + 1

    # ---- 1. TextEncoder ----
    x = tensors["ep.emb.w"][ids] * math.sqrt(D)
    for i in range(n_layers):
        attn = _rel_self_attn(
            x,
            tensors[f"ep.{i}.q.w"], tensors[f"ep.{i}.q.b"],
            tensors[f"ep.{i}.k.w"], tensors[f"ep.{i}.k.b"],
            tensors[f"ep.{i}.v.w"], tensors[f"ep.{i}.v.b"],
            tensors[f"ep.{i}.o.w"], tensors[f"ep.{i}.o.b"],
            tensors[f"ep.{i}.rk.w"], tensors[f"ep.{i}.rv.w"],
            n_heads=n_heads, window_size=4,
        )
        x = _layernorm_affine(x + attn, tensors[f"ep.{i}.n1.g"], tensors[f"ep.{i}.n1.b"])
        ff = _conv1d_im2col(x, tensors[f"ep.{i}.f1.w"], tensors[f"ep.{i}.f1.b"], k=3, dilation=1)
        ff = np.maximum(ff, 0.0)
        ff = _conv1d_im2col(ff, tensors[f"ep.{i}.f2.w"], tensors[f"ep.{i}.f2.b"], k=3, dilation=1)
        x = _layernorm_affine(x + ff, tensors[f"ep.{i}.n2.g"], tensors[f"ep.{i}.n2.b"])

    stats = _linear(x, tensors["ep.proj.w"], tensors["ep.proj.b"])
    m_p = stats[:, :D]
    logs_p = stats[:, D:]

    # ---- 2. StochasticDurationPredictor (reverse) ----
    dx = _linear(x, tensors["dp.pre.w"], tensors["dp.pre.b"])
    dx = _dds_conv(dx, tensors, "dp.c")
    dx = _linear(dx, tensors["dp.proj.w"], tensors["dp.proj.b"])

    z_dp = deterministic_gaussian(L * 2, float(meta["noise_scale_w"])).reshape(L, 2)
    inv_sqrt_f = 1.0 / math.sqrt(D)
    for s in range(3):
        z_dp = z_dp[:, ::-1].copy()
        z0 = z_dp[:, 0:1]
        z1 = z_dp[:, 1]
        h = _linear(z0, tensors[f"dp.f{s}.pre.w"], tensors[f"dp.f{s}.pre.b"])
        h = _dds_conv(h, tensors, f"dp.f{s}.c", g=dx)
        fh = _linear(h, tensors[f"dp.f{s}.proj.w"], tensors[f"dp.f{s}.proj.b"])
        for t in range(L):
            uw = fh[t, 0:10] * inv_sqrt_f
            uh = fh[t, 10:20] * inv_sqrt_f
            ud = fh[t, 20:29]
            z1[t] = _rqs_inverse_scalar(float(z1[t]), uw, uh, ud)
        z_dp[:, 1] = z1

    z_dp = z_dp[:, ::-1].copy()
    logw = (z_dp[:, 0] - tensors["dp.aff.m"][0]) * math.exp(-float(tensors["dp.aff.ls"][0]))
    lscale = float(meta["length_scale"]) / max(0.25, speed)
    wf = np.exp(np.clip(logw, -10.0, 6.0)) * lscale
    # v7 uses exact unbiased round(wf) with floor=1 on non-blank tokens (no ceil inflation!)
    w_int = np.floor(wf + 0.5).astype(np.int32)
    for i in range(L):
        if ids[i] != 0 and w_int[i] < 1:
            w_int[i] = 1
    w_int = np.clip(w_int, 0, 128)
    T = int(np.sum(w_int))
    if T <= 0:
        w_int[0] = 1
        T = 1

    # ---- 3. Expand Prior & Sample z_p ----
    m_exp = np.repeat(m_p, w_int, axis=0)
    logs_exp = np.repeat(logs_p, w_int, axis=0)
    eps = deterministic_gaussian(T * D, float(meta["noise_scale"])).reshape(T, D)
    z = m_exp + eps * np.exp(np.clip(logs_exp, -10.0, 6.0))

    # ---- 4. ResidualCouplingBlock (reverse: 4 layers x 3 WaveNet) ----
    for fl in range(n_flows):
        z = z[:, ::-1].copy()
        x0 = z[:, :half]
        x1 = z[:, half:]
        h = _linear(x0, tensors[f"fl.{fl}.pre.w"], tensors[f"fl.{fl}.pre.b"])
        out_acc = np.zeros((T, D), dtype=np.float32)
        for l in range(wn_layers):
            acts = _conv1d_im2col(h, tensors[f"fl.{fl}.in.{l}.w"], tensors[f"fl.{fl}.in.{l}.b"], k=5, dilation=1)
            t_act = np.tanh(acts[:, :D])
            s_act = 1.0 / (1.0 + np.exp(-np.clip(acts[:, D:], -20.0, 20.0)))
            a = t_act * s_act
            rs = _linear(a, tensors[f"fl.{fl}.rs.{l}.w"], tensors[f"fl.{fl}.rs.{l}.b"])
            if l < wn_layers - 1:
                h = h + rs[:, :D]
                out_acc = out_acc + rs[:, D:]
            else:
                out_acc = out_acc + rs
        m_shift = _linear(out_acc, tensors[f"fl.{fl}.post.w"], tensors[f"fl.{fl}.post.b"])
        z = np.concatenate([x0, x1 - m_shift], axis=1)

    # ---- 5. MB-iSTFTNet Generator (ups=[4,4], C_init=192, 6 ResBlock2) ----
    h = _conv1d_im2col(z, tensors["dc.pre.w"], tensors["dc.pre.b"], k=7, dilation=1)
    ups = meta["ups"]
    ks = [3, 5, 7]
    dils = [1, 3]
    for u_idx, u in enumerate(ups):
        h = np.where(h > 0.0, h, h * 0.1)
        h = _convt1d_scatter(h, tensors[f"dc.up.{u_idx}.w"], tensors[f"dc.up.{u_idx}.b"], stride=u, k=u * 2)
        rb_sum = np.zeros_like(h)
        for j, k in enumerate(ks):
            r_idx = u_idx * 3 + j
            xr = h
            for c_idx, dil in enumerate(dils):
                xt = np.where(xr > 0.0, xr, xr * 0.1)
                xt = _conv1d_im2col(xt, tensors[f"dc.rb.{r_idx}.{c_idx}.w"], tensors[f"dc.rb.{r_idx}.{c_idx}.b"], k=k, dilation=dil)
                xr = xr + xt
            rb_sum += xr
        h = rb_sum * (1.0 / 3.0)

    # LeakyReLU(0.01) + ReflectionPad1d((1, 0)) + conv_post(48 -> 72, k=7)
    h = np.where(h > 0.0, h, h * 0.01)
    if h.shape[0] > 1:
        h = np.concatenate([h[1:2, :], h], axis=0)
    else:
        h = np.concatenate([h[0:1, :], h], axis=0)
    post = _conv1d_im2col(h, tensors["dc.post.w"], tensors["dc.post.b"], k=7, dilation=1)  # [T16+1, 72]

    # 4-band iSTFT(n_fft=16, hop=4) -> [4, 4*T16]
    F = post.shape[0]
    sub_wavs = np.zeros((subbands, (F - 1) * istft_hop), dtype=np.float32)
    stride_ch = n_fft + 2  # 18
    for b in range(subbands):
        x_mag = post[:, b * stride_ch : b * stride_ch + n_bins].T          # [9, F]
        x_phs = post[:, b * stride_ch + n_bins : (b + 1) * stride_ch].T    # [9, F]
        spec = np.exp(np.clip(x_mag, -10.0, 6.0))
        phase = math.pi * np.sin(x_phs)
        re = spec * np.cos(phase)
        im = spec * np.sin(phase)
        sub_wavs[b] = _istft_small_np(re, im, n_fft=n_fft, hop=istft_hop)

    # 4-band PQMF synthesis -> [16*T16 = 256*T_mel]
    y = _pqmf_synthesis_np(sub_wavs, tensors["dc.pqmf.g"])
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def generate_random_vtts_v7(out_fp32: Path, out_q8: Path, out_q4q8: Path, out_q4: Path, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    raw: dict[str, np.ndarray] = {}

    def r(shape: tuple[int, ...], s: float = 0.04) -> np.ndarray:
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def z(shape: tuple[int, ...]) -> np.ndarray:
        return np.zeros(shape, dtype=np.float32)

    def ones(shape: tuple[int, ...]) -> np.ndarray:
        return np.ones(shape, dtype=np.float32)

    D, F, H, hd = 128, 384, 2, 64
    raw["enc_p.emb.weight"] = r((256, D), 0.1)
    for i in range(6):
        pa = f"enc_p.encoder.attn_layers.{i}"
        for p in ("q", "k", "v", "o"):
            raw[f"{pa}.conv_{p}.weight"] = r((D, D, 1))
            raw[f"{pa}.conv_{p}.bias"] = z((D,))
        raw[f"{pa}.emb_rel_k"] = r((1, 9, hd), 0.05)
        raw[f"{pa}.emb_rel_v"] = r((1, 9, hd), 0.05)
        raw[f"enc_p.encoder.norm_layers_1.{i}.gamma"] = ones((D,))
        raw[f"enc_p.encoder.norm_layers_1.{i}.beta"] = z((D,))
        pf = f"enc_p.encoder.ffn_layers.{i}"
        raw[f"{pf}.conv_1.weight"] = r((F, D, 3))
        raw[f"{pf}.conv_1.bias"] = z((F,))
        raw[f"{pf}.conv_2.weight"] = r((D, F, 3))
        raw[f"{pf}.conv_2.bias"] = z((D,))
        raw[f"enc_p.encoder.norm_layers_2.{i}.gamma"] = ones((D,))
        raw[f"enc_p.encoder.norm_layers_2.{i}.beta"] = z((D,))
    raw["enc_p.proj.weight"] = r((2 * D, D, 1))
    raw["enc_p.proj.bias"] = z((2 * D,))

    def add_dds(prefix: str) -> None:
        for l in range(3):
            raw[f"{prefix}.convs_sep.{l}.weight"] = r((D, 1, 3))
            raw[f"{prefix}.convs_sep.{l}.bias"] = z((D,))
            raw[f"{prefix}.norms_1.{l}.gamma"] = ones((D,))
            raw[f"{prefix}.norms_1.{l}.beta"] = z((D,))
            raw[f"{prefix}.convs_1x1.{l}.weight"] = r((D, D, 1))
            raw[f"{prefix}.convs_1x1.{l}.bias"] = z((D,))
            raw[f"{prefix}.norms_2.{l}.gamma"] = ones((D,))
            raw[f"{prefix}.norms_2.{l}.beta"] = z((D,))

    raw["dp.pre.weight"] = r((D, D, 1))
    raw["dp.pre.bias"] = z((D,))
    add_dds("dp.convs")
    raw["dp.proj.weight"] = r((D, D, 1))
    raw["dp.proj.bias"] = z((D,))
    raw["dp.flows.0.m"] = np.array([-1.0, 0.0], dtype=np.float32)
    raw["dp.flows.0.logs"] = np.array([0.0, 0.0], dtype=np.float32)
    for src_idx in (7, 5, 3):
        sp = f"dp.flows.{src_idx}"
        raw[f"{sp}.pre.weight"] = r((D, 1, 1))
        raw[f"{sp}.pre.bias"] = z((D,))
        add_dds(f"{sp}.convs")
        raw[f"{sp}.proj.weight"] = r((29, D, 1))
        raw[f"{sp}.proj.bias"] = z((29,))

    for src_idx in (6, 4, 2, 0):
        sp = f"flow.flows.{src_idx}"
        raw[f"{sp}.pre.weight"] = r((D, D // 2, 1))
        raw[f"{sp}.pre.bias"] = z((D,))
        for l in range(3):
            raw[f"{sp}.enc.in_layers.{l}.weight"] = r((2 * D, D, 5))
            raw[f"{sp}.enc.in_layers.{l}.bias"] = z((2 * D,))
            oc = 2 * D if l < 2 else D
            raw[f"{sp}.enc.res_skip_layers.{l}.weight"] = r((oc, D, 1))
            raw[f"{sp}.enc.res_skip_layers.{l}.bias"] = z((oc,))
        raw[f"{sp}.post.weight"] = r((D // 2, D, 1))
        raw[f"{sp}.post.bias"] = z((D // 2,))

    raw["dec.conv_pre.weight"] = r((192, D, 7))
    raw["dec.conv_pre.bias"] = z((192,))
    ch = 192
    for u_idx, u in enumerate((4, 4)):
        nxt = ch // 2
        raw[f"dec.ups.{u_idx}.weight"] = r((ch, nxt, u * 2))
        raw[f"dec.ups.{u_idx}.bias"] = z((nxt,))
        for j, k in enumerate((3, 5, 7)):
            r_idx = u_idx * 3 + j
            for c_idx in range(2):
                raw[f"dec.resblocks.{r_idx}.convs.{c_idx}.weight"] = r((nxt, nxt, k))
                raw[f"dec.resblocks.{r_idx}.convs.{c_idx}.bias"] = z((nxt,))
        ch = nxt
    raw["dec.conv_post.weight"] = r((72, ch, 7), 0.02)
    raw["dec.conv_post.bias"] = np.concatenate([np.full(9, -3.0, dtype=np.float32), np.zeros(9, dtype=np.float32)] * 4)
    _, g_syn = design_pqmf_filters(subbands=4, taps=62, cutoff_ratio=0.142, beta=9.0)
    raw["dec.pqmf_g"] = g_syn

    tensors = prepare_tensors_v7(raw)
    write_vtts_v7_binary(tensors, out_fp32, quant="fp32")
    write_vtts_v7_binary(tensors, out_q8, quant="q8")
    write_vtts_v7_binary(tensors, out_q4q8, quant="q4q8")
    write_vtts_v7_binary(tensors, out_q4, quant="q4")
