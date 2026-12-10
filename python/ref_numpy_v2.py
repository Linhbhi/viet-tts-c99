"""Pure-NumPy reference implementation of VietTTS-C99 v2 (2-Stage Acoustic + Vocos) for local parity tests."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from export_bin import DTYPE_FP32, DTYPE_INT8_PER_CH, VTTS_MAGIC
from export_bin_v2 import VTTS_VERSION_2, prepare_folded_tensors_v2, write_vtts_v2_binary
from ref_numpy import _gelu_tanh, _istft_periodic_hann, _layernorm_no_affine, _linear, _sinusoidal_pe

ACOUSTIC_DILATIONS = (1, 2, 4, 1)


def load_vtts_v2_binary(path: str | Path) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    data = Path(path).read_bytes()
    hdr = struct.unpack_from("<4s15I", data, 0)
    assert hdr[0] == VTTS_MAGIC and hdr[1] == VTTS_VERSION_2, f"Bad v2 header: {hdr[:2]}"
    kernels_packed = hdr[14]
    meta = {
        "version": hdr[1],
        "quant_type": hdr[2],
        "sample_rate": hdr[3],
        "n_fft": hdr[4],
        "hop_length": hdr[5],
        "n_mels": hdr[6],
        "vocab_size": hdr[7],
        "d_acoustic": hdr[8],
        "d_vocoder": hdr[9],
        "mlp_expansion": hdr[10],
        "n_enc_blocks": hdr[11],
        "n_ac_dec_blocks": hdr[12],
        "n_voc_blocks": hdr[13],
        "conv_kernel": kernels_packed & 0xFFFF,
        "dur_kernel": (kernels_packed >> 16) & 0xFFFF,
        "n_tensors": hdr[15],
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


def _conv1d_dw_dilated(x: np.ndarray, w: np.ndarray, b: np.ndarray, dilation: int = 1) -> np.ndarray:
    T, D = x.shape
    K = w.shape[1]
    pad = (K // 2) * dilation
    out = np.broadcast_to(b, (T, D)).copy()
    for k in range(K):
        shift = k * dilation - pad
        if shift == 0:
            out += x * w[:, k][None, :]
        elif shift > 0:
            if shift < T:
                out[: T - shift] += x[shift:] * w[:, k][None, :]
        else:
            s = -shift
            if s < T:
                out[s:] += x[: T - s] * w[:, k][None, :]
    return out


def _layernorm_affine(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return _layernorm_no_affine(x, eps=eps) * gamma[None, :] + beta[None, :]


def forward_v2_numpy(
    meta: dict[str, int],
    tensors: dict[str, np.ndarray],
    token_ids: list[int],
    speed: float = 1.0,
) -> dict[str, np.ndarray]:
    D_ac = meta["d_acoustic"]
    L = len(token_ids)
    tok = np.array(token_ids, dtype=np.int32)

    # ---- Stage 1: Acoustic ----
    x = tensors["ac.emb.w"][tok] + _sinusoidal_pe(L, D_ac)
    for i in range(meta["n_enc_blocks"]):
        p = f"ac.enc.{i}"
        dil = ACOUSTIC_DILATIONS[i % len(ACOUSTIC_DILATIONS)]
        h = _conv1d_dw_dilated(x, tensors[f"{p}.dw.w"], tensors[f"{p}.dw.b"], dilation=dil)
        h = _layernorm_no_affine(h)
        h = _gelu_tanh(_linear(h, tensors[f"{p}.pw1.w"], tensors[f"{p}.pw1.b"]))
        h = _linear(h, tensors[f"{p}.pw2.w"], tensors[f"{p}.pw2.b"])
        x = x + h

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
    dec_in = np.zeros((T, D_ac), dtype=np.float32)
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

    dec_in = dec_in + _linear(pos_feat, tensors["ac.pos.w"], tensors["ac.pos.b"])
    h = dec_in
    for i in range(meta["n_ac_dec_blocks"]):
        p = f"ac.dec.{i}"
        dil = ACOUSTIC_DILATIONS[i % len(ACOUSTIC_DILATIONS)]
        z = _conv1d_dw_dilated(h, tensors[f"{p}.dw.w"], tensors[f"{p}.dw.b"], dilation=dil)
        z = _layernorm_no_affine(z)
        z = _gelu_tanh(_linear(z, tensors[f"{p}.pw1.w"], tensors[f"{p}.pw1.b"]))
        z = _linear(z, tensors[f"{p}.pw2.w"], tensors[f"{p}.pw2.b"])
        h = h + z

    h = _layernorm_no_affine(h)
    mel = _linear(h, tensors["ac.mel.w"], tensors["ac.mel.b"])

    # ---- Stage 2: Vocos Vocoder ----
    v = _linear(mel, tensors["voc.in.w"], tensors["voc.in.b"])
    v = _conv1d_dw_dilated(v, tensors["voc.in_dw.w"], tensors["voc.in_dw.b"], dilation=1)
    v = _layernorm_affine(v, tensors["voc.in_ln.w"], tensors["voc.in_ln.b"])
    for i in range(meta["n_voc_blocks"]):
        p = f"voc.{i}"
        z = _conv1d_dw_dilated(v, tensors[f"{p}.dw.w"], tensors[f"{p}.dw.b"], dilation=1)
        z = _layernorm_no_affine(z)
        z = _gelu_tanh(_linear(z, tensors[f"{p}.pw1.w"], tensors[f"{p}.pw1.b"]))
        z = _linear(z, tensors[f"{p}.pw2.w"], tensors[f"{p}.pw2.b"])
        v = v + z

    v = _layernorm_no_affine(v)
    head_out = _linear(v, tensors["voc.head.w"], tensors["voc.head.b"])

    n_bins = meta["n_fft"] // 2 + 1
    mag = np.exp(np.clip(head_out[:, :n_bins], -10.0, 6.0))
    re = mag * np.cos(head_out[:, n_bins:])
    im = mag * np.sin(head_out[:, n_bins:])
    audio = _istft_periodic_hann(re, im, meta["n_fft"], meta["hop_length"])

    return {"mel": mel, "dur_int": dur_int, "head_out": head_out, "audio": audio}


def generate_random_vtts_v2(cfg: dict[str, Any], out_fp32: Path, out_q8: Path, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    mcfg = cfg["model"]
    acfg = cfg["audio"]

    V = int(mcfg["vocab_size"])
    D_ac = int(mcfg["d_acoustic"])
    F_ac = D_ac * int(mcfg.get("mlp_expansion", 3))
    D_voc = int(mcfg["d_vocoder"])
    F_voc = D_voc * int(mcfg.get("mlp_expansion", 3))
    K = int(mcfg.get("conv_kernel_size", 7))
    Kd = int(mcfg.get("dur_kernel_size", 3))
    n_mels = int(acfg["n_mels"])
    n_bins = int(acfg["n_fft"]) // 2 + 1

    def rn(*shape: int, scale: float = 0.08) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    raw: dict[str, np.ndarray] = {"acoustic.emb.weight": rn(V, D_ac, scale=0.2)}

    for prefix, count in (("acoustic.enc", int(mcfg["n_enc_blocks"])), ("acoustic.dec", int(mcfg["n_ac_dec_blocks"]))):
        for i in range(count):
            p = f"{prefix}.{i}"
            raw[f"{p}.dw.weight"] = rn(D_ac, 1, K)
            raw[f"{p}.dw.bias"] = rn(D_ac, scale=0.02)
            raw[f"{p}.ln.weight"] = (1.0 + rn(D_ac, scale=0.05)).astype(np.float32)
            raw[f"{p}.ln.bias"] = rn(D_ac, scale=0.02)
            raw[f"{p}.pw1.weight"] = rn(F_ac, D_ac)
            raw[f"{p}.pw1.bias"] = rn(F_ac, scale=0.02)
            raw[f"{p}.pw2.weight"] = rn(D_ac, F_ac)
            raw[f"{p}.pw2.bias"] = rn(D_ac, scale=0.02)
            raw[f"{p}.gamma"] = np.full((D_ac,), 0.1, dtype=np.float32)

    for j in range(2):
        p = f"acoustic.dur.blocks.{j}"
        raw[f"{p}.dw.weight"] = rn(D_ac, 1, Kd)
        raw[f"{p}.dw.bias"] = rn(D_ac, scale=0.02)
        raw[f"{p}.ln.weight"] = (1.0 + rn(D_ac, scale=0.05)).astype(np.float32)
        raw[f"{p}.ln.bias"] = rn(D_ac, scale=0.02)
        raw[f"{p}.pw.weight"] = rn(D_ac, D_ac)
        raw[f"{p}.pw.bias"] = rn(D_ac, scale=0.02)

    raw["acoustic.dur.proj.weight"] = rn(1, D_ac, scale=0.05)
    raw["acoustic.dur.proj.bias"] = np.array([1.6], dtype=np.float32)
    raw["acoustic.pos_proj.weight"] = rn(D_ac, 2, scale=0.05)
    raw["acoustic.pos_proj.bias"] = rn(D_ac, scale=0.01)
    raw["acoustic.final_ln.weight"] = (1.0 + rn(D_ac, scale=0.05)).astype(np.float32)
    raw["acoustic.final_ln.bias"] = rn(D_ac, scale=0.02)
    raw["acoustic.mel_proj.weight"] = rn(n_mels, D_ac, scale=0.05)
    raw["acoustic.mel_proj.bias"] = np.full((n_mels,), -5.0, dtype=np.float32)

    # Vocoder
    raw["vocoder.in_proj.weight"] = rn(D_voc, n_mels, scale=0.05)
    raw["vocoder.in_proj.bias"] = rn(D_voc, scale=0.02)
    raw["vocoder.in_dw.weight"] = rn(D_voc, 1, K)
    raw["vocoder.in_dw.bias"] = rn(D_voc, scale=0.02)
    raw["vocoder.in_ln.weight"] = (1.0 + rn(D_voc, scale=0.05)).astype(np.float32)
    raw["vocoder.in_ln.bias"] = rn(D_voc, scale=0.02)

    for i in range(int(mcfg["n_voc_blocks"])):
        p = f"vocoder.blocks.{i}"
        raw[f"{p}.dw.weight"] = rn(D_voc, 1, K)
        raw[f"{p}.dw.bias"] = rn(D_voc, scale=0.02)
        raw[f"{p}.ln.weight"] = (1.0 + rn(D_voc, scale=0.05)).astype(np.float32)
        raw[f"{p}.ln.bias"] = rn(D_voc, scale=0.02)
        raw[f"{p}.pw1.weight"] = rn(F_voc, D_voc)
        raw[f"{p}.pw1.bias"] = rn(F_voc, scale=0.02)
        raw[f"{p}.pw2.weight"] = rn(D_voc, F_voc)
        raw[f"{p}.pw2.bias"] = rn(D_voc, scale=0.02)
        raw[f"{p}.gamma"] = np.full((D_voc,), 0.1, dtype=np.float32)

    raw["vocoder.final_ln.weight"] = (1.0 + rn(D_voc, scale=0.05)).astype(np.float32)
    raw["vocoder.final_ln.bias"] = rn(D_voc, scale=0.02)
    raw["vocoder.head.weight"] = rn(2 * n_bins, D_voc, scale=0.05)
    hb = np.zeros((2 * n_bins,), dtype=np.float32)
    hb[:n_bins] = -3.0
    raw["vocoder.head.bias"] = hb

    folded = prepare_folded_tensors_v2(raw, cfg)
    write_vtts_v2_binary(folded, cfg, out_fp32, quant="fp32")
    write_vtts_v2_binary(folded, cfg, out_q8, quant="q8")
