"""Pure-NumPy reference implementation of VietTTS-C99 v5 (Piper VITS medium) for exact C99 parity."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from export_bin import DTYPE_FP32, DTYPE_INT8_PER_CH, VTTS_MAGIC
from export_bin_v5 import DTYPE_INT4_G32, VTTS_VERSION_5, prepare_tensors_v5, write_vtts_v5_binary
from ref_numpy_v2 import _conv1d_dw_dilated, _layernorm_affine, _linear
from ref_numpy_v3 import deterministic_gaussian

# Exact PyTorch F.gelu (exact erf, NOT tanh approx!) used by Piper VITS DDSConv
def _gelu_exact(x: np.ndarray) -> np.ndarray:
    # Fast vectorized erf via math.erf
    flat = x.reshape(-1)
    out = np.empty_like(flat, dtype=np.float32)
    inv_sqrt2 = 0.7071067811865475
    for i in range(flat.size):
        v = float(flat[i])
        out[i] = 0.5 * v * (1.0 + math.erf(v * inv_sqrt2))
    return out.reshape(x.shape)


def _conv1d_im2col(x: np.ndarray, w_2d: np.ndarray, b: np.ndarray | None, k: int, dilation: int = 1) -> np.ndarray:
    """Exact same-padding dilated Conv1d using pre-transposed [out_c, K*in_c] weight."""
    T, C = x.shape
    pad = (k // 2) * dilation
    cols = np.zeros((T, k * C), dtype=np.float32)
    for ki in range(k):
        off = ki * dilation - pad
        if off == 0:
            cols[:, ki * C : (ki + 1) * C] = x
        elif off > 0:
            if T > off:
                cols[: T - off, ki * C : (ki + 1) * C] = x[off:]
        else:
            s = -off
            if T > s:
                cols[s:, ki * C : (ki + 1) * C] = x[: T - s]
    return cols @ w_2d.T + (b if b is not None else 0.0)


def _convt1d_scatter(x: np.ndarray, w_2d: np.ndarray, b: np.ndarray, stride: int, k: int) -> np.ndarray:
    """Exact ConvTranspose1d(stride=u, k=2u, pad=u//2) via [K*out_c, in_c] scatter-GEMM."""
    T_in, C_in = x.shape
    out_c = b.shape[0]
    pad = (k - stride) // 2
    T_out = (T_in - 1) * stride - 2 * pad + k
    # [T_in, K * out_c]
    cols = (x @ w_2d.T).reshape(T_in, k, out_c)
    y = np.broadcast_to(b[None, :], (T_out, out_c)).copy()
    for ki in range(k):
        # For input frame t, writes to pos = t * stride + ki - pad
        # Valid when 0 <= pos < T_out
        t_start = max(0, (pad - ki + stride - 1) // stride)
        t_end = min(T_in, (T_out - 1 + pad - ki) // stride + 1)
        if t_start < t_end:
            pos = np.arange(t_start, t_end) * stride + ki - pad
            y[pos] += cols[t_start:t_end, ki, :]
    return y


def _rel_self_attn(
    x: np.ndarray,
    q_w: np.ndarray, q_b: np.ndarray,
    k_w: np.ndarray, k_b: np.ndarray,
    v_w: np.ndarray, v_b: np.ndarray,
    o_w: np.ndarray, o_b: np.ndarray,
    rk: np.ndarray, rv: np.ndarray,
    n_heads: int = 2, window_size: int = 4,
) -> np.ndarray:
    L, D = x.shape
    hd = D // n_heads
    inv_s = 1.0 / math.sqrt(hd)
    q = _linear(x, q_w, q_b).reshape(L, n_heads, hd).transpose(1, 0, 2)  # [H, L, hd]
    k = _linear(x, k_w, k_b).reshape(L, n_heads, hd).transpose(1, 0, 2)
    v = _linear(x, v_w, v_b).reshape(L, n_heads, hd).transpose(1, 0, 2)

    qs = q * inv_s
    scores = np.matmul(qs, k.transpose(0, 2, 1))  # [H, L, L]
    # Add relative key bias: distance j - i outside [-window_size, window_size] is ZERO-padded (Piper attentions.py!)
    for i in range(L):
        for j in range(L):
            r = j - i + window_size
            if 0 <= r <= 2 * window_size:
                # heads_share=True: rk[r] is [hd]
                for h in range(n_heads):
                    scores[h, i, j] += float(np.dot(qs[h, i], rk[r]))

    scores = scores - scores.max(axis=-1, keepdims=True)
    e = np.exp(scores)
    attn = e / e.sum(axis=-1, keepdims=True)  # [H, L, L]
    out = np.matmul(attn, v)  # [H, L, hd]

    # Add relative value contribution (zero-padded outside [-window_size, window_size])
    for i in range(L):
        for j in range(L):
            r = j - i + window_size
            if 0 <= r <= 2 * window_size:
                for h in range(n_heads):
                    out[h, i] += attn[h, i, j] * rv[r]

    out = out.transpose(1, 0, 2).reshape(L, D)
    return _linear(out, o_w, o_b)


def _dds_conv(x: np.ndarray, tensors: dict[str, np.ndarray], p: str, g: np.ndarray | None = None) -> np.ndarray:
    h = x + g if g is not None else x.copy()
    for l in range(3):
        dil = 3 ** l
        y = _conv1d_dw_dilated(h, tensors[f"{p}.{l}.dw.w"], tensors[f"{p}.{l}.dw.b"], dilation=dil)
        y = _gelu_exact(_layernorm_affine(y, tensors[f"{p}.{l}.n1.g"], tensors[f"{p}.{l}.n1.b"]))
        y = _linear(y, tensors[f"{p}.{l}.pw.w"], tensors[f"{p}.{l}.pw.b"])
        y = _gelu_exact(_layernorm_affine(y, tensors[f"{p}.{l}.n2.g"], tensors[f"{p}.{l}.n2.b"]))
        h = h + y
    return h


def _rqs_inverse_scalar(y_in: float, uw: np.ndarray, uh: np.ndarray, ud: np.ndarray, tail_bound: float = 5.0) -> float:
    if y_in < -tail_bound or y_in > tail_bound:
        return y_in
    num_bins = 10
    min_bw, min_bh, min_d = 1e-3, 1e-3, 1e-3

    # Softmax widths
    w = np.exp(uw - np.max(uw))
    w = w / np.sum(w)
    w = min_bw + (1.0 - min_bw * num_bins) * w
    cw = np.zeros(num_bins + 1, dtype=np.float64)
    cw[1:] = np.cumsum(w)
    cw = (2.0 * tail_bound) * cw - tail_bound
    cw[0], cw[-1] = -tail_bound, tail_bound
    w = cw[1:] - cw[:-1]

    # Softmax heights
    h = np.exp(uh - np.max(uh))
    h = h / np.sum(h)
    h = min_bh + (1.0 - min_bh * num_bins) * h
    ch = np.zeros(num_bins + 1, dtype=np.float64)
    ch[1:] = np.cumsum(h)
    ch = (2.0 * tail_bound) * ch - tail_bound
    ch[0], ch[-1] = -tail_bound, tail_bound
    h = ch[1:] - ch[:-1]

    # Softplus derivatives with linear tail boundary constant
    const = math.log(math.exp(1.0 - min_d) - 1.0)
    ud_pad = np.empty(num_bins + 1, dtype=np.float64)
    ud_pad[0] = const
    ud_pad[1:num_bins] = ud
    ud_pad[num_bins] = const
    deriv = min_d + np.log1p(np.exp(np.clip(ud_pad, -30.0, 30.0)))

    # searchsorted on cumheights
    ch_s = ch.copy()
    ch_s[-1] += 1e-6
    bidx = int(np.sum(y_in >= ch_s)) - 1
    bidx = max(0, min(num_bins - 1, bidx))

    icw, ibw = float(cw[bidx]), float(w[bidx])
    ich, ibh = float(ch[bidx]), float(h[bidx])
    delta = ibh / ibw
    dk, dk1 = float(deriv[bidx]), float(deriv[bidx + 1])

    dy = y_in - ich
    a = dy * (dk + dk1 - 2.0 * delta) + ibh * (delta - dk)
    b = ibh * dk - dy * (dk + dk1 - 2.0 * delta)
    c = -delta * dy
    disc = max(0.0, b * b - 4.0 * a * c)
    root = (2.0 * c) / (-b - math.sqrt(disc))
    return float(root * ibw + icw)


def _wn_forward(x: np.ndarray, tensors: dict[str, np.ndarray], p: str) -> np.ndarray:
    T, H = x.shape
    out = np.zeros_like(x)
    cur = x.copy()
    for l in range(4):
        xin = _conv1d_im2col(cur, tensors[f"{p}.in.{l}.w"], tensors[f"{p}.in.{l}.b"], k=5, dilation=1)
        t_act = np.tanh(xin[:, :H])
        s_act = 1.0 / (1.0 + np.exp(-np.clip(xin[:, H:], -30.0, 30.0)))
        acts = t_act * s_act
        rs = _linear(acts, tensors[f"{p}.rs.{l}.w"], tensors[f"{p}.rs.{l}.b"])
        if l < 3:
            cur = cur + rs[:, :H]
            out = out + rs[:, H:]
        else:
            out = out + rs
    return out


def load_vtts_v5_binary(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    data = path.read_bytes()
    hdr = struct.unpack_from("<4s12I3f", data, 0)
    magic, ver, qt, sr, hop, nv, u5, u6, u7, u8, n_tensors, _, _, ns, ls, nsw = hdr
    assert magic == VTTS_MAGIC and ver in (VTTS_VERSION_5, 6)
    meta = {
        "version": ver, "quant_type": qt, "sample_rate": sr, "hop_length": hop, "n_vocab": nv,
        "inter_ch": u5 & 0xFFFF, "hidden_ch": (u5 >> 16) & 0xFFFF,
        "filter_ch": u6 & 0xFFFF, "n_heads": (u6 >> 16) & 0xFF, "n_layers": (u6 >> 24) & 0xFF,
        "up_init_ch": u7 & 0xFFFF, "n_flows": (u7 >> 16) & 0xFF, "wn_layers": (u7 >> 24) & 0xFF,
        "ups": [u8 & 0xFF, (u8 >> 8) & 0xFF, (u8 >> 16) & 0xFF],
        "noise_scale": float(ns), "length_scale": float(ls), "noise_scale_w": float(nsw),
    }
    tensors: dict[str, np.ndarray] = {}
    for i in range(n_tensors):
        off = 64 + i * 64
        nb, dc, nd, s0, s1, s2, do, so = struct.unpack_from("<28s5I2Q", data, off)
        name = nb.split(b"\x00", 1)[0].decode("ascii")
        shape = (s0, s1, s2)[:nd]
        cnt = int(np.prod(shape))
        if dc == DTYPE_FP32:
            arr = np.frombuffer(data, dtype=np.float32, count=cnt, offset=do).reshape(shape).copy()
        elif dc == DTYPE_INT8_PER_CH:
            q = np.frombuffer(data, dtype=np.int8, count=cnt, offset=do).reshape(shape).astype(np.float32)
            sc = np.frombuffer(data, dtype=np.float32, count=shape[0], offset=so)
            arr = q * sc[:, None]
        elif dc == DTYPE_INT4_G32:
            oc, ic = shape
            ng = ic // 32
            packed = np.frombuffer(data, dtype=np.uint8, count=oc * (ic // 2), offset=do).reshape(oc, ng, 16)
            lo = (packed & 0x0F).astype(np.int16) - 8
            hi = (packed >> 4).astype(np.int16) - 8
            q = np.concatenate([lo, hi], axis=-1).astype(np.float32)
            sc = np.frombuffer(data, dtype=np.float16, count=oc * ng, offset=so).reshape(oc, ng).astype(np.float32)
            arr = (q * sc[:, :, None]).reshape(oc, ic)
        else:
            raise ValueError(f"Unknown dtype code {dc}")
        tensors[name] = arr
    return meta, tensors


def forward_v5_numpy(meta: dict[str, Any], tensors: dict[str, np.ndarray], token_ids: list[int], speed: float = 1.0) -> np.ndarray:
    L = len(token_ids)
    D = meta["hidden_ch"]
    scale_emb = math.sqrt(float(D))

    # ---- 1. TextEncoder ----
    emb = tensors["ep.emb.w"]
    x = np.stack([emb[tid if 0 <= tid < meta["n_vocab"] else 6] for tid in token_ids], axis=0) * scale_emb
    for i in range(meta["n_layers"]):
        p = f"ep.{i}"
        y = _rel_self_attn(
            x,
            tensors[f"{p}.q.w"], tensors[f"{p}.q.b"],
            tensors[f"{p}.k.w"], tensors[f"{p}.k.b"],
            tensors[f"{p}.v.w"], tensors[f"{p}.v.b"],
            tensors[f"{p}.o.w"], tensors[f"{p}.o.b"],
            tensors[f"{p}.rk.w"], tensors[f"{p}.rv.w"],
            n_heads=meta["n_heads"], window_size=4,
        )
        x = _layernorm_affine(x + y, tensors[f"{p}.n1.g"], tensors[f"{p}.n1.b"])
        fy = np.maximum(0.0, _conv1d_im2col(x, tensors[f"{p}.f1.w"], tensors[f"{p}.f1.b"], k=3, dilation=1))
        fy = _conv1d_im2col(fy, tensors[f"{p}.f2.w"], tensors[f"{p}.f2.b"], k=3, dilation=1)
        x = _layernorm_affine(x + fy, tensors[f"{p}.n2.g"], tensors[f"{p}.n2.b"])

    stats = _linear(x, tensors["ep.proj.w"], tensors["ep.proj.b"])
    m_p = stats[:, :D]
    logs_p = stats[:, D:]

    # ---- 2. StochasticDurationPredictor (reverse) ----
    dx = _linear(x, tensors["dp.pre.w"], tensors["dp.pre.b"])
    dx = _dds_conv(dx, tensors, "dp.c")
    dx = _linear(dx, tensors["dp.proj.w"], tensors["dp.proj.b"])

    # z: [L, 2] deterministic gaussian * noise_scale_w
    z_dp = deterministic_gaussian(L * 2, meta["noise_scale_w"]).reshape(L, 2)
    inv_sqrt_f = 1.0 / math.sqrt(float(D))
    for slot in range(3):
        # Flip channels: [z0, z1] -> [z1, z0]
        z_dp = z_dp[:, ::-1].copy()
        z0 = z_dp[:, 0:1]
        z1 = z_dp[:, 1]
        fp = f"dp.f{slot}"
        fh = _linear(z0, tensors[f"{fp}.pre.w"], tensors[f"{fp}.pre.b"])
        fh = _dds_conv(fh, tensors, f"{fp}.c", g=dx)
        fh = _linear(fh, tensors[f"{fp}.proj.w"], tensors[f"{fp}.proj.b"])  # [L, 29]
        z1_out = np.empty(L, dtype=np.float32)
        for i in range(L):
            uw = fh[i, :10] * inv_sqrt_f
            uh = fh[i, 10:20] * inv_sqrt_f
            ud = fh[i, 20:29]
            z1_out[i] = _rqs_inverse_scalar(float(z1[i]), uw, uh, ud, tail_bound=5.0)
        z_dp[:, 1] = z1_out
    # Final Flip + ElementwiseAffine inverse
    z_dp = z_dp[:, ::-1].copy()
    z_dp = (z_dp - tensors["dp.aff.m"][None, :]) * np.exp(-tensors["dp.aff.ls"][None, :])
    logw = z_dp[:, 0]

    lscale = meta["length_scale"] / max(speed, 0.25)
    w_ceil = np.ceil(np.exp(np.clip(logw, -10.0, 6.0)) * lscale).astype(np.int32)
    w_ceil = np.clip(w_ceil, 0, 128)
    T = int(np.sum(w_ceil))
    if T <= 0:
        w_ceil[0] = 1
        T = 1

    # Length regulate m_p & logs_p
    m_exp = np.repeat(m_p, w_ceil, axis=0)
    logs_exp = np.repeat(logs_p, w_ceil, axis=0)

    # Sample z_p = m_p + eps * exp(logs_p) * noise_scale (deterministic seed offset)
    eps = deterministic_gaussian(T * D, meta["noise_scale"]).reshape(T, D)
    z = (m_exp + eps * np.exp(np.clip(logs_exp, -10.0, 6.0))).astype(np.float32)

    # ---- 3. ResidualCouplingBlock (reverse, slots 0..3 correspond to flows 6,4,2,0) ----
    half = D // 2
    for slot in range(4):
        # Flip along channels! Note PyTorch torch.flip(x, [1]) reverses ALL 192 channels!
        z = z[:, ::-1].copy()
        x0 = z[:, :half]
        x1 = z[:, half:]
        fp = f"fl.{slot}"
        h = _linear(x0, tensors[f"{fp}.pre.w"], tensors[f"{fp}.pre.b"])
        h = _wn_forward(h, tensors, fp)
        m_fl = _linear(h, tensors[f"{fp}.post.w"], tensors[f"{fp}.post.b"])
        z = np.concatenate([x0, x1 - m_fl], axis=-1)

    # ---- 4. HiFi-GAN Generator (dec, medium resblock='2') ----
    h = _conv1d_im2col(z, tensors["dc.pre.w"], tensors["dc.pre.b"], k=7, dilation=1)
    up_rates = [8, 8, 4]
    up_ks = [16, 16, 8]
    rb_ks = [3, 5, 7]
    rb_dils = [(1, 2), (2, 6), (3, 12)]

    for u in range(3):
        h = np.where(h > 0.0, h, 0.1 * h)
        h = _convt1d_scatter(h, tensors[f"dc.up.{u}.w"], tensors[f"dc.up.{u}.b"], stride=up_rates[u], k=up_ks[u])
        xs = np.zeros_like(h)
        for j in range(3):
            r = u * 3 + j
            rb = h.copy()
            for c in range(2):
                xt = np.where(rb > 0.0, rb, 0.1 * rb)
                xt = _conv1d_im2col(xt, tensors[f"dc.rb.{r}.{c}.w"], tensors[f"dc.rb.{r}.{c}.b"], k=rb_ks[j], dilation=rb_dils[j][c])
                rb = rb + xt
            xs += rb
        h = xs / 3.0

    h = np.where(h > 0.0, h, 0.01 * h)
    audio = np.tanh(_conv1d_im2col(h, tensors["dc.post.w"], None, k=7, dilation=1))[:, 0]
    return audio.astype(np.float32)


def generate_random_vtts_v5(out_fp32: Path, out_q8: Path, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)

    def rn(*sh: int, s: float = 0.04) -> np.ndarray:
        return (rng.standard_normal(sh) * s).astype(np.float32)

    raw: dict[str, np.ndarray] = {"enc_p.emb.weight": rn(256, 192, s=0.1)}
    for i in range(6):
        pa = f"enc_p.encoder.attn_layers.{i}"
        for qk in ("q", "k", "v", "o"):
            raw[f"{pa}.conv_{qk}.weight"], raw[f"{pa}.conv_{qk}.bias"] = rn(192, 192, 1), rn(192, s=0.01)
        raw[f"{pa}.emb_rel_k"], raw[f"{pa}.emb_rel_v"] = rn(1, 9, 96), rn(1, 9, 96)
        raw[f"enc_p.encoder.norm_layers_1.{i}.gamma"] = np.ones(192, dtype=np.float32)
        raw[f"enc_p.encoder.norm_layers_1.{i}.beta"] = np.zeros(192, dtype=np.float32)
        pf = f"enc_p.encoder.ffn_layers.{i}"
        raw[f"{pf}.conv_1.weight"], raw[f"{pf}.conv_1.bias"] = rn(768, 192, 3), rn(768, s=0.01)
        raw[f"{pf}.conv_2.weight"], raw[f"{pf}.conv_2.bias"] = rn(192, 768, 3), rn(192, s=0.01)
        raw[f"enc_p.encoder.norm_layers_2.{i}.gamma"] = np.ones(192, dtype=np.float32)
        raw[f"enc_p.encoder.norm_layers_2.{i}.beta"] = np.zeros(192, dtype=np.float32)
    raw["enc_p.proj.weight"], raw["enc_p.proj.bias"] = rn(384, 192, 1), rn(384, s=0.01)

    def add_dds(p: str) -> None:
        for l in range(3):
            raw[f"{p}.convs_sep.{l}.weight"], raw[f"{p}.convs_sep.{l}.bias"] = rn(192, 1, 3), rn(192, s=0.01)
            raw[f"{p}.norms_1.{l}.gamma"], raw[f"{p}.norms_1.{l}.beta"] = np.ones(192, dtype=np.float32), np.zeros(192, dtype=np.float32)
            raw[f"{p}.convs_1x1.{l}.weight"], raw[f"{p}.convs_1x1.{l}.bias"] = rn(192, 192, 1), rn(192, s=0.01)
            raw[f"{p}.norms_2.{l}.gamma"], raw[f"{p}.norms_2.{l}.beta"] = np.ones(192, dtype=np.float32), np.zeros(192, dtype=np.float32)

    raw["dp.pre.weight"], raw["dp.pre.bias"] = rn(192, 192, 1), rn(192, s=0.01)
    add_dds("dp.convs")
    raw["dp.proj.weight"], raw["dp.proj.bias"] = rn(192, 192, 1), rn(192, s=0.01)
    raw["dp.flows.0.m"] = np.array([[-0.5], [0.0]], dtype=np.float32)
    raw["dp.flows.0.logs"] = np.zeros((2, 1), dtype=np.float32)
    for idx in (7, 5, 3):
        sp = f"dp.flows.{idx}"
        raw[f"{sp}.pre.weight"], raw[f"{sp}.pre.bias"] = rn(192, 1, 1), rn(192, s=0.01)
        add_dds(f"{sp}.convs")
        raw[f"{sp}.proj.weight"], raw[f"{sp}.proj.bias"] = rn(29, 192, 1, s=0.02), np.zeros(29, dtype=np.float32)

    for idx in (6, 4, 2, 0):
        sp = f"flow.flows.{idx}"
        raw[f"{sp}.pre.weight"], raw[f"{sp}.pre.bias"] = rn(192, 96, 1), rn(192, s=0.01)
        for l in range(4):
            raw[f"{sp}.enc.in_layers.{l}.weight"], raw[f"{sp}.enc.in_layers.{l}.bias"] = rn(384, 192, 5), rn(384, s=0.01)
            rs_out = 384 if l < 3 else 192
            raw[f"{sp}.enc.res_skip_layers.{l}.weight"], raw[f"{sp}.enc.res_skip_layers.{l}.bias"] = rn(rs_out, 192, 1), rn(rs_out, s=0.01)
        raw[f"{sp}.post.weight"], raw[f"{sp}.post.bias"] = rn(96, 192, 1, s=0.02), np.zeros(96, dtype=np.float32)

    raw["dec.conv_pre.weight"], raw["dec.conv_pre.bias"] = rn(256, 192, 7), rn(256, s=0.01)
    for u, (ic, oc, k) in enumerate([(256, 128, 16), (128, 64, 16), (64, 32, 8)]):
        raw[f"dec.ups.{u}.weight"], raw[f"dec.ups.{u}.bias"] = rn(ic, oc, k), rn(oc, s=0.01)
        for j, rk in enumerate([3, 5, 7]):
            r = u * 3 + j
            for c in range(2):
                raw[f"dec.resblocks.{r}.convs.{c}.weight"], raw[f"dec.resblocks.{r}.convs.{c}.bias"] = rn(oc, oc, rk), rn(oc, s=0.01)
    raw["dec.conv_post.weight"] = rn(1, 32, 7)

    prepped = prepare_tensors_v5(raw)
    write_vtts_v5_binary(prepped, out_fp32, quant="fp32")
    write_vtts_v5_binary(prepped, out_q8, quant="q8")
