"""Pure-NumPy reference implementation of VietTTS-C99 inference & .vtts reader.

Used for local 100% bit/numerical parity testing against csrc/vtts.c without requiring PyTorch.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from export_bin import DTYPE_FP32, DTYPE_INT8_PER_CH, VTTS_MAGIC, prepare_folded_tensors, write_vtts_binary


def load_vtts_binary(path: str | Path) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    data = Path(path).read_bytes()
    hdr = struct.unpack_from("<4s15I", data, 0)
    assert hdr[0] == VTTS_MAGIC, f"Bad magic: {hdr[0]!r}"
    meta = {
        "version": hdr[1],
        "quant_type": hdr[2],
        "flags": hdr[3],
        "sample_rate": hdr[4],
        "n_fft": hdr[5],
        "hop_length": hdr[6],
        "vocab_size": hdr[7],
        "d_model": hdr[8],
        "d_ff": hdr[9],
        "n_enc_blocks": hdr[10],
        "n_dec_blocks": hdr[11],
        "conv_kernel": hdr[12],
        "dur_kernel": hdr[13],
        "n_tensors": hdr[14],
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


def _sinusoidal_pe(length: int, d_model: int) -> np.ndarray:
    pos = np.arange(length, dtype=np.float32)[:, None]
    div = np.exp(np.arange(0, d_model, 2, dtype=np.float32) * (-math.log(10000.0) / d_model))
    pe = np.zeros((length, d_model), dtype=np.float32)
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return pe


def _conv1d_dw(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    # x: [T, D], w: [D, K], b: [D]
    T, D = x.shape
    K = w.shape[1]
    pad = K // 2
    x_pad = np.pad(x, ((pad, pad), (0, 0)), mode="constant")
    out = np.broadcast_to(b, (T, D)).copy()
    for k in range(K):
        out += x_pad[k : k + T] * w[:, k][None, :]
    return out


def _layernorm_no_affine(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    return x @ w.T + b


def _istft_periodic_hann(spec_re: np.ndarray, spec_im: np.ndarray, n_fft: int, hop_length: int) -> np.ndarray:
    # spec_re, spec_im: [T, n_bins]
    T, _ = spec_re.shape
    spec = spec_re + 1j * spec_im
    frames = np.fft.irfft(spec, n=n_fft, axis=-1).astype(np.float32)  # [T, n_fft]

    n = np.arange(n_fft, dtype=np.float32)
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / n_fft)  # periodic Hann window

    full_len = n_fft + (T - 1) * hop_length
    y = np.zeros(full_len, dtype=np.float32)
    win_sq = np.zeros(full_len, dtype=np.float32)

    for t in range(T):
        start = t * hop_length
        y[start : start + n_fft] += frames[t] * win
        win_sq[start : start + n_fft] += win * win

    # Match torch.istft(center=True): crop n_fft // 2 on both sides
    pad = n_fft // 2
    y_crop = y[pad : full_len - pad]
    w_crop = win_sq[pad : full_len - pad]
    out = np.where(w_crop > 1e-8, y_crop / w_crop, 0.0).astype(np.float32)
    return out


def forward_numpy(
    meta: dict[str, int],
    tensors: dict[str, np.ndarray],
    token_ids: list[int],
    speed: float = 1.0,
) -> dict[str, np.ndarray]:
    D = meta["d_model"]
    L = len(token_ids)
    tok = np.array(token_ids, dtype=np.int32)

    x = tensors["emb.weight"][tok] + _sinusoidal_pe(L, D)

    for i in range(meta["n_enc_blocks"]):
        p = f"enc.{i}"
        h = _conv1d_dw(x, tensors[f"{p}.dw.weight"], tensors[f"{p}.dw.bias"])
        h = _layernorm_no_affine(h)
        h = _gelu_tanh(_linear(h, tensors[f"{p}.pw1.weight"], tensors[f"{p}.pw1.bias"]))
        h = _linear(h, tensors[f"{p}.pw2.weight"], tensors[f"{p}.pw2.bias"])
        x = x + h

    # Duration predictor
    dh = x
    for j in range(2):
        p = f"dur.{j}"
        dh = _conv1d_dw(dh, tensors[f"{p}.dw.weight"], tensors[f"{p}.dw.bias"])
        dh = _layernorm_no_affine(dh)
        dh = _gelu_tanh(_linear(dh, tensors[f"{p}.pw.weight"], tensors[f"{p}.pw.bias"]))
    log_dur = _linear(dh, tensors["dur.proj.weight"], tensors["dur.proj.bias"])[:, 0]

    dur_float = (np.exp(np.clip(log_dur, -5.0, 5.0)) - 1.0) / max(speed, 0.25)
    dur_int = np.clip(np.floor(dur_float + 0.5), 1.0, 64.0).astype(np.int32)
    for i, tid in enumerate(token_ids):
        if tid in (0, 1, 2):
            dur_int[i] = 0

    T = max(int(np.sum(dur_int)), 1)
    dec_in = np.zeros((T, D), dtype=np.float32)
    pos_feat = np.zeros((T, 2), dtype=np.float32)
    cursor = 0
    for i in range(L):
        d = int(dur_int[i])
        if d <= 0:
            continue
        dec_in[cursor : cursor + d] = x[i]
        denom = max(float(d - 1), 1.0)
        for k in range(d):
            pos_feat[cursor + k, 0] = k / denom
            pos_feat[cursor + k, 1] = math.log1p(float(d))
        cursor += d

    dec_in = dec_in + _linear(pos_feat, tensors["pos.proj.weight"], tensors["pos.proj.bias"])

    h = dec_in
    for i in range(meta["n_dec_blocks"]):
        p = f"dec.{i}"
        z = _conv1d_dw(h, tensors[f"{p}.dw.weight"], tensors[f"{p}.dw.bias"])
        z = _layernorm_no_affine(z)
        z = _gelu_tanh(_linear(z, tensors[f"{p}.pw1.weight"], tensors[f"{p}.pw1.bias"]))
        z = _linear(z, tensors[f"{p}.pw2.weight"], tensors[f"{p}.pw2.bias"])
        h = h + z

    h = _layernorm_no_affine(h)
    head_out = _linear(h, tensors["head.weight"], tensors["head.bias"])

    n_bins = meta["n_fft"] // 2 + 1
    mag_raw = head_out[:, :n_bins]
    phase_raw = head_out[:, n_bins:]
    mag = np.exp(np.clip(mag_raw, -10.0, 6.0))
    re = mag * np.cos(phase_raw)
    im = mag * np.sin(phase_raw)

    audio = _istft_periodic_hann(re, im, meta["n_fft"], meta["hop_length"])
    return {
        "enc_out": x,
        "log_dur": log_dur,
        "dur_int": dur_int,
        "head_out": head_out,
        "audio": audio,
    }


def generate_random_vtts(cfg: dict[str, Any], out_fp32: Path, out_q8: Path, seed: int = 42) -> None:
    """Create deterministic random-weight .vtts files (both FP32 & Q8) for C99 parity testing."""
    rng = np.random.default_rng(seed)
    mcfg = cfg["model"]
    acfg = cfg["audio"]

    V = int(mcfg["vocab_size"])
    D = int(mcfg["d_model"])
    F = D * int(mcfg.get("mlp_expansion", 3))
    K = int(mcfg.get("conv_kernel_size", 7))
    Kd = int(mcfg.get("dur_kernel_size", 3))
    n_bins = int(acfg["n_fft"]) // 2 + 1

    def rn(*shape: int, scale: float = 0.08) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    raw: dict[str, np.ndarray] = {"emb.weight": rn(V, D, scale=0.2)}
    for prefix, count in (("enc", int(mcfg["n_enc_blocks"])), ("dec", int(mcfg["n_dec_blocks"]))):
        for i in range(count):
            p = f"{prefix}.{i}"
            raw[f"{p}.dw.weight"] = rn(D, 1, K)
            raw[f"{p}.dw.bias"] = rn(D, scale=0.02)
            raw[f"{p}.ln.weight"] = (1.0 + rn(D, scale=0.05)).astype(np.float32)
            raw[f"{p}.ln.bias"] = rn(D, scale=0.02)
            raw[f"{p}.pw1.weight"] = rn(F, D)
            raw[f"{p}.pw1.bias"] = rn(F, scale=0.02)
            raw[f"{p}.pw2.weight"] = rn(D, F)
            raw[f"{p}.pw2.bias"] = rn(D, scale=0.02)
            raw[f"{p}.gamma"] = np.full((D,), 0.1, dtype=np.float32)

    for j in range(2):
        p = f"dur.blocks.{j}"
        raw[f"{p}.dw.weight"] = rn(D, 1, Kd)
        raw[f"{p}.dw.bias"] = rn(D, scale=0.02)
        raw[f"{p}.ln.weight"] = (1.0 + rn(D, scale=0.05)).astype(np.float32)
        raw[f"{p}.ln.bias"] = rn(D, scale=0.02)
        raw[f"{p}.pw.weight"] = rn(D, D)
        raw[f"{p}.pw.bias"] = rn(D, scale=0.02)

    raw["dur.proj.weight"] = rn(1, D, scale=0.05)
    raw["dur.proj.bias"] = np.array([1.6], dtype=np.float32)  # ~4 frames per token
    raw["pos_proj.weight"] = rn(D, 2, scale=0.05)
    raw["pos_proj.bias"] = rn(D, scale=0.01)
    raw["final_ln.weight"] = (1.0 + rn(D, scale=0.05)).astype(np.float32)
    raw["final_ln.bias"] = rn(D, scale=0.02)
    raw["head.weight"] = rn(2 * n_bins, D, scale=0.05)
    head_b = np.zeros((2 * n_bins,), dtype=np.float32)
    head_b[:n_bins] = -3.0  # reasonable log-mag scale
    raw["head.bias"] = head_b

    folded = prepare_folded_tensors(raw, cfg)
    write_vtts_binary(folded, cfg, out_fp32, quant="fp32")
    write_vtts_binary(folded, cfg, out_q8, quant="q8")
