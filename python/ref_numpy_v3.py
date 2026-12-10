"""Pure-NumPy reference for VietTTS-C99 v3 (Self-Attention + 6-step CFM + Studio Vocos)."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from export_bin import DTYPE_FP32, DTYPE_INT8_PER_CH, VTTS_MAGIC
from export_bin_v3 import VTTS_VERSION_3, prepare_folded_tensors_v3, write_vtts_v3_binary
from ref_numpy import _gelu_tanh, _istft_periodic_hann, _layernorm_no_affine, _linear, _sinusoidal_pe
from ref_numpy_v2 import _conv1d_dw_dilated, _layernorm_affine

ACOUSTIC_DILATIONS = (1, 2, 4, 1)
CFM_DILATIONS = (1, 2, 4, 1, 2, 4)


def deterministic_gaussian(n: int, temp: float, seed: int = 123456789) -> np.ndarray:
    """Exact xorshift32 + Box-Muller Gaussian matching C99 vtts.c bit-for-bit."""
    state = seed & 0xFFFFFFFF

    def next_u32() -> int:
        nonlocal state
        x = state
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= (x >> 17) & 0xFFFFFFFF
        x ^= (x << 5) & 0xFFFFFFFF
        state = x & 0xFFFFFFFF
        return state

    out = np.zeros(n, dtype=np.float32)
    i = 0
    while i < n:
        u1 = (next_u32() + 1.0) / 4294967296.0
        u2 = (next_u32() + 1.0) / 4294967296.0
        r = math.sqrt(-2.0 * math.log(u1)) * temp
        theta = 2.0 * math.pi * u2
        out[i] = r * math.cos(theta)
        if i + 1 < n:
            out[i + 1] = r * math.sin(theta)
        i += 2
    return out


def _time_sinusoidal_emb(t: float, dim: int = 64) -> np.ndarray:
    half = dim // 2
    freqs = np.exp(np.arange(half, dtype=np.float32) * (-math.log(10000.0) / max(half - 1, 1)))
    args = np.float32(t * 1000.0) * freqs
    return np.concatenate([np.sin(args), np.cos(args)], axis=0).astype(np.float32)


def _self_attn_1d(x: np.ndarray, qkv_w: np.ndarray, qkv_b: np.ndarray, out_w: np.ndarray, out_b: np.ndarray, n_heads: int) -> np.ndarray:
    L, D = x.shape
    hd = D // n_heads
    h = _layernorm_no_affine(x)
    qkv = _linear(h, qkv_w, qkv_b).reshape(L, 3, n_heads, hd)
    q = qkv[:, 0].transpose(1, 0, 2)  # [H, L, hd]
    k = qkv[:, 1].transpose(1, 0, 2)
    v = qkv[:, 2].transpose(1, 0, 2)

    scale = 1.0 / math.sqrt(hd)
    scores = np.matmul(q, k.transpose(0, 2, 1)) * scale  # [H, L, L]
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    attn = np.exp(scores)
    attn /= np.sum(attn, axis=-1, keepdims=True)
    ctx = np.matmul(attn, v).transpose(1, 0, 2).reshape(L, D)
    return x + _linear(ctx, out_w, out_b)


def load_vtts_v3_binary(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    data = Path(path).read_bytes()
    hdr = struct.unpack_from("<4s13I2f", data, 0)
    assert hdr[0] == VTTS_MAGIC and hdr[1] == VTTS_VERSION_3, f"Bad v3 header: {hdr[:2]}"
    u5, u6, u7, u8, u9, u10 = hdr[6], hdr[7], hdr[8], hdr[9], hdr[10], hdr[11]
    meta = {
        "version": hdr[1],
        "quant_type": hdr[2],
        "sample_rate": hdr[3],
        "n_fft": hdr[4],
        "hop_length": hdr[5],
        "n_mels": u5 & 0xFFFF,
        "vocab_size": (u5 >> 16) & 0xFFFF,
        "d_acoustic": u6 & 0xFFFF,
        "n_heads": (u6 >> 16) & 0xFFFF,
        "d_cfm": u7 & 0xFFFF,
        "cfm_mlp_expansion": (u7 >> 16) & 0xFFFF,
        "d_vocoder": u8 & 0xFFFF,
        "mlp_expansion": (u8 >> 16) & 0xFFFF,
        "n_enc_blocks": u9 & 0xFF,
        "n_cfm_blocks": (u9 >> 8) & 0xFF,
        "n_voc_blocks": (u9 >> 16) & 0xFF,
        "cfm_steps": (u9 >> 24) & 0xFF,
        "conv_kernel": u10 & 0xFFFF,
        "dur_kernel": (u10 >> 16) & 0xFFFF,
        "n_tensors": hdr[12],
        "cfm_temp": hdr[13] / 1000.0,
        "mel_mean": hdr[14],
        "mel_std": hdr[15],
    }

    tensors: dict[str, np.ndarray] = {}
    for idx in range(meta["n_tensors"]):
        off = 64 + idx * 64
        name_b, dtype, ndims, s0, s1, s2, data_off, scale_off = struct.unpack_from("<28s5I2Q", data, off)
        name = name_b.split(b"\x00", 1)[0].decode("ascii")
        shape = tuple([s0, s1, s2][:ndims])
        numel = int(np.prod(shape))
        if dtype == DTYPE_FP32:
            arr = np.frombuffer(data, dtype=np.float32, count=numel, offset=data_off).reshape(shape).copy()
        elif dtype == DTYPE_INT8_PER_CH:
            q = np.frombuffer(data, dtype=np.int8, count=numel, offset=data_off).reshape(shape)
            scales = np.frombuffer(data, dtype=np.float32, count=shape[0], offset=scale_off)
            arr = q.astype(np.float32) * scales[:, None]
        else:
            raise ValueError(f"Unsupported dtype {dtype}")
        tensors[name] = arr
    return meta, tensors


def forward_v3_numpy(meta: dict[str, Any], tensors: dict[str, np.ndarray], token_ids: list[int], speed: float = 1.0) -> dict[str, np.ndarray]:
    Da = meta["d_acoustic"]
    M = meta["n_mels"]
    L = len(token_ids)
    tok = np.array(token_ids, dtype=np.int32)

    # ---- Stage 1A: Encoder ----
    x = tensors["ac.emb.w"][tok] + _sinusoidal_pe(L, Da)
    for i in range(meta["n_enc_blocks"]):
        p = f"ac.enc.{i}"
        dil = ACOUSTIC_DILATIONS[i % len(ACOUSTIC_DILATIONS)]
        h = _conv1d_dw_dilated(x, tensors[f"{p}.dw.w"], tensors[f"{p}.dw.b"], dilation=dil)
        h = _layernorm_no_affine(h)
        h = _gelu_tanh(_linear(h, tensors[f"{p}.pw1.w"], tensors[f"{p}.pw1.b"]))
        h = _linear(h, tensors[f"{p}.pw2.w"], tensors[f"{p}.pw2.b"])
        x = x + h
        x = _self_attn_1d(x, tensors[f"{p}.qkv.w"], tensors[f"{p}.qkv.b"], tensors[f"{p}.out.w"], tensors[f"{p}.out.b"], meta["n_heads"])

    dh = x
    for j in range(2):
        p = f"ac.dur.{j}"
        dh = _conv1d_dw_dilated(dh, tensors[f"{p}.dw.w"], tensors[f"{p}.dw.b"], dilation=1)
        dh = _layernorm_no_affine(dh)
        dh = _gelu_tanh(_linear(dh, tensors[f"{p}.pw.w"], tensors[f"{p}.pw.b"]))
    log_dur = _linear(dh, tensors["ac.dur.proj.w"], tensors["ac.dur.proj.b"])[:, 0]

    dur_float = (np.exp(np.clip(log_dur, -5.0, 5.0)) - 1.0) / max(speed, 0.25)
    dur_int = np.clip(np.floor(dur_float + 0.5), 1.0, 64.0).astype(np.int32)
    for i, tid in enumerate(token_ids):
        if tid in (0, 1, 2):
            dur_int[i] = 0

    T = max(int(np.sum(dur_int)), 1)
    cond = np.zeros((T, Da), dtype=np.float32)
    pos_feat = np.zeros((T, 2), dtype=np.float32)
    cursor = 0
    for i in range(L):
        d = int(dur_int[i])
        if d <= 0:
            continue
        cond[cursor : cursor + d] = x[i]
        denom = max(float(d - 1), 1.0)
        for k in range(d):
            pos_feat[cursor + k, 0] = k / denom
            pos_feat[cursor + k, 1] = math.log1p(float(d))
        cursor += d
    cond = cond + _linear(pos_feat, tensors["ac.pos.w"], tensors["ac.pos.b"])
    mu = _linear(_layernorm_no_affine(cond), tensors["ac.prior.w"], tensors["ac.prior.b"])

    # ---- Stage 1B: Flow Matching ODE ----
    n_steps = meta["cfm_steps"]
    dt = 1.0 / float(n_steps)
    xt = deterministic_gaussian(T * M, meta["cfm_temp"]).reshape(T, M)
    for s in range(n_steps):
        t = float(s) * dt
        inp = np.concatenate([xt, mu, cond], axis=-1)
        h = _linear(inp, tensors["cfm.in.w"], tensors["cfm.in.b"])
        te = _time_sinusoidal_emb(t, 64)[None, :]
        te = _linear(_gelu_tanh(_linear(te, tensors["cfm.t1.w"], tensors["cfm.t1.b"])), tensors["cfm.t2.w"], tensors["cfm.t2.b"])
        h = h + te
        for i in range(meta["n_cfm_blocks"]):
            p = f"cfm.{i}"
            dil = CFM_DILATIONS[i % len(CFM_DILATIONS)]
            z = _conv1d_dw_dilated(h, tensors[f"{p}.dw.w"], tensors[f"{p}.dw.b"], dilation=dil)
            z = _layernorm_no_affine(z)
            z = _gelu_tanh(_linear(z, tensors[f"{p}.pw1.w"], tensors[f"{p}.pw1.b"]))
            z = _linear(z, tensors[f"{p}.pw2.w"], tensors[f"{p}.pw2.b"])
            h = h + z
        v_pred = _linear(_layernorm_no_affine(h), tensors["cfm.out.w"], tensors["cfm.out.b"])
        xt = xt + dt * v_pred

    log_mel = xt * meta["mel_std"] + meta["mel_mean"]

    # ---- Stage 2: Vocos ----
    v = _linear(log_mel, tensors["voc.in.w"], tensors["voc.in.b"])
    v = _conv1d_dw_dilated(v, tensors["voc.in_dw.w"], tensors["voc.in_dw.b"], dilation=1)
    v = _layernorm_affine(v, tensors["voc.in_ln.w"], tensors["voc.in_ln.b"])
    for i in range(meta["n_voc_blocks"]):
        p = f"voc.{i}"
        z = _conv1d_dw_dilated(v, tensors[f"{p}.dw.w"], tensors[f"{p}.dw.b"], dilation=1)
        z = _layernorm_no_affine(z)
        z = _gelu_tanh(_linear(z, tensors[f"{p}.pw1.w"], tensors[f"{p}.pw1.b"]))
        z = _linear(z, tensors[f"{p}.pw2.w"], tensors[f"{p}.pw2.b"])
        v = v + z
    head_out = _linear(_layernorm_no_affine(v), tensors["voc.head.w"], tensors["voc.head.b"])
    n_bins = meta["n_fft"] // 2 + 1
    mag = np.exp(np.clip(head_out[:, :n_bins], -10.0, 6.0))
    audio = _istft_periodic_hann(mag * np.cos(head_out[:, n_bins:]), mag * np.sin(head_out[:, n_bins:]), meta["n_fft"], meta["hop_length"])
    return {"mel": log_mel, "audio": audio}


def generate_random_vtts_v3(cfg: dict[str, Any], out_fp32: Path, out_q8: Path, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    mcfg, acfg = cfg["model"], cfg["audio"]
    V = int(mcfg["vocab_size"])
    Da = int(mcfg["d_acoustic"])
    Fa = Da * int(mcfg["mlp_expansion"])
    Dc = int(mcfg["d_cfm"])
    Fc = Dc * int(mcfg["cfm_mlp_expansion"])
    Dv = int(mcfg["d_vocoder"])
    Fv = Dv * int(mcfg["mlp_expansion"])
    K, Kd = int(mcfg["conv_kernel_size"]), int(mcfg["dur_kernel_size"])
    M = int(acfg["n_mels"])
    B = int(acfg["n_fft"]) // 2 + 1

    def rn(*sh: int, scale: float = 0.06) -> np.ndarray:
        return (rng.standard_normal(sh) * scale).astype(np.float32)

    raw: dict[str, np.ndarray] = {"acoustic.emb.weight": rn(V, Da, scale=0.2)}
    for i in range(int(mcfg["n_enc_blocks"])):
        pc = f"acoustic.enc.{i}.conv"
        raw[f"{pc}.dw.weight"], raw[f"{pc}.dw.bias"] = rn(Da, 1, K), rn(Da, scale=0.02)
        raw[f"{pc}.ln.weight"], raw[f"{pc}.ln.bias"] = (1.0 + rn(Da, scale=0.05)).astype(np.float32), rn(Da, scale=0.02)
        raw[f"{pc}.pw1.weight"], raw[f"{pc}.pw1.bias"] = rn(Fa, Da), rn(Fa, scale=0.02)
        raw[f"{pc}.pw2.weight"], raw[f"{pc}.pw2.bias"] = rn(Da, Fa), rn(Da, scale=0.02)
        raw[f"{pc}.gamma"] = np.full((Da,), 0.1, dtype=np.float32)

        pa = f"acoustic.enc.{i}.attn"
        raw[f"{pa}.ln.weight"], raw[f"{pa}.ln.bias"] = (1.0 + rn(Da, scale=0.05)).astype(np.float32), rn(Da, scale=0.02)
        raw[f"{pa}.qkv.weight"], raw[f"{pa}.qkv.bias"] = rn(3 * Da, Da), rn(3 * Da, scale=0.02)
        raw[f"{pa}.proj.weight"], raw[f"{pa}.proj.bias"] = rn(Da, Da), rn(Da, scale=0.02)

    for j in range(2):
        pd = f"acoustic.dur.blocks.{j}"
        raw[f"{pd}.dw.weight"], raw[f"{pd}.dw.bias"] = rn(Da, 1, Kd), rn(Da, scale=0.02)
        raw[f"{pd}.ln.weight"], raw[f"{pd}.ln.bias"] = (1.0 + rn(Da, scale=0.05)).astype(np.float32), rn(Da, scale=0.02)
        raw[f"{pd}.pw.weight"], raw[f"{pd}.pw.bias"] = rn(Da, Da), rn(Da, scale=0.02)
    raw["acoustic.dur.proj.weight"], raw["acoustic.dur.proj.bias"] = rn(1, Da, scale=0.04), np.array([1.5], dtype=np.float32)
    raw["acoustic.pos_proj.weight"], raw["acoustic.pos_proj.bias"] = rn(Da, 2, scale=0.05), rn(Da, scale=0.01)
    raw["acoustic.prior_ln.weight"], raw["acoustic.prior_ln.bias"] = (1.0 + rn(Da, scale=0.05)).astype(np.float32), rn(Da, scale=0.02)
    raw["acoustic.prior_proj.weight"], raw["acoustic.prior_proj.bias"] = rn(M, Da, scale=0.05), rn(M, scale=0.02)

    raw["acoustic.cfm.in_proj.weight"], raw["acoustic.cfm.in_proj.bias"] = rn(Dc, 2 * M + Da), rn(Dc, scale=0.02)
    raw["acoustic.cfm.t_proj1.weight"], raw["acoustic.cfm.t_proj1.bias"] = rn(Dc, 64), rn(Dc, scale=0.02)
    raw["acoustic.cfm.t_proj2.weight"], raw["acoustic.cfm.t_proj2.bias"] = rn(Dc, Dc), rn(Dc, scale=0.02)
    for i in range(int(mcfg["n_cfm_blocks"])):
        pc = f"acoustic.cfm.blocks.{i}"
        raw[f"{pc}.dw.weight"], raw[f"{pc}.dw.bias"] = rn(Dc, 1, K), rn(Dc, scale=0.02)
        raw[f"{pc}.ln.weight"], raw[f"{pc}.ln.bias"] = (1.0 + rn(Dc, scale=0.05)).astype(np.float32), rn(Dc, scale=0.02)
        raw[f"{pc}.pw1.weight"], raw[f"{pc}.pw1.bias"] = rn(Fc, Dc), rn(Fc, scale=0.02)
        raw[f"{pc}.pw2.weight"], raw[f"{pc}.pw2.bias"] = rn(Dc, Fc), rn(Dc, scale=0.02)
        raw[f"{pc}.gamma"] = np.full((Dc,), 0.1, dtype=np.float32)
    raw["acoustic.cfm.final_ln.weight"], raw["acoustic.cfm.final_ln.bias"] = (1.0 + rn(Dc, scale=0.05)).astype(np.float32), rn(Dc, scale=0.02)
    raw["acoustic.cfm.out_proj.weight"], raw["acoustic.cfm.out_proj.bias"] = rn(M, Dc, scale=0.05), rn(M, scale=0.02)

    raw["vocoder.in_proj.weight"], raw["vocoder.in_proj.bias"] = rn(Dv, M, scale=0.05), rn(Dv, scale=0.02)
    raw["vocoder.in_dw.weight"], raw["vocoder.in_dw.bias"] = rn(Dv, 1, K), rn(Dv, scale=0.02)
    raw["vocoder.in_ln.weight"], raw["vocoder.in_ln.bias"] = (1.0 + rn(Dv, scale=0.05)).astype(np.float32), rn(Dv, scale=0.02)
    for i in range(int(mcfg["n_voc_blocks"])):
        pv = f"vocoder.blocks.{i}"
        raw[f"{pv}.dw.weight"], raw[f"{pv}.dw.bias"] = rn(Dv, 1, K), rn(Dv, scale=0.02)
        raw[f"{pv}.ln.weight"], raw[f"{pv}.ln.bias"] = (1.0 + rn(Dv, scale=0.05)).astype(np.float32), rn(Dv, scale=0.02)
        raw[f"{pv}.pw1.weight"], raw[f"{pv}.pw1.bias"] = rn(Fv, Dv), rn(Fv, scale=0.02)
        raw[f"{pv}.pw2.weight"], raw[f"{pv}.pw2.bias"] = rn(Dv, Fv), rn(Dv, scale=0.02)
        raw[f"{pv}.gamma"] = np.full((Dv,), 0.1, dtype=np.float32)
    raw["vocoder.final_ln.weight"], raw["vocoder.final_ln.bias"] = (1.0 + rn(Dv, scale=0.05)).astype(np.float32), rn(Dv, scale=0.02)
    raw["vocoder.head.weight"] = rn(2 * B, Dv, scale=0.05)
    hb = np.zeros((2 * B,), dtype=np.float32)
    hb[:B] = -3.0
    raw["vocoder.head.bias"] = hb

    folded = prepare_folded_tensors_v3(raw, cfg)
    write_vtts_v3_binary(folded, cfg, out_fp32, quant="fp32")
    write_vtts_v3_binary(folded, cfg, out_q8, quant="q8")
