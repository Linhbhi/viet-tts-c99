"""Export VietTTS-C99 weights to a 64-byte-aligned .vtts binary for C99/WASM mmap inference.

Features (inspired by spelabs-ai/tstt):
- Exact LayerNorm folding (--fold-ln) into adjacent Linear layers (zero math error).
- Exact ConvNeXt residual layer-scale folding into pw2.
- Supports both FP32 (quant=fp32) and per-channel symmetric INT8 (quant=q8) for 2D Linear weights
  while keeping tiny 1D weights (dwconv, biases, embeddings, dur.proj, pos.proj) in FP32 for high SNR.
- Works directly from NumPy dicts OR PyTorch checkpoints (.pt).
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

VTTS_MAGIC = b"VTTS"
VTTS_VERSION = 1

DTYPE_FP32 = 0
DTYPE_INT8_PER_CH = 1

FLAG_LN_FOLDED = 1 << 0
ALIGN = 64


def _align_up(offset: int, align: int = ALIGN) -> int:
    return (offset + align - 1) & ~(align - 1)


def fold_layernorm_into_linear(
    ln_weight: np.ndarray,
    ln_bias: np.ndarray,
    lin_weight: np.ndarray,
    lin_bias: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold y = (u * gamma + beta) @ W^T + b into u @ W_eff^T + b_eff."""
    w = lin_weight.astype(np.float64)
    b = lin_bias.astype(np.float64)
    g = ln_weight.astype(np.float64)
    beta = ln_bias.astype(np.float64)

    w_eff = w * g[None, :]
    b_eff = b + (w @ beta)
    return w_eff.astype(np.float32), b_eff.astype(np.float32)


def fold_layer_scale(
    gamma: np.ndarray, lin_weight: np.ndarray, lin_bias: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    g = gamma.astype(np.float64)
    w_eff = lin_weight.astype(np.float64) * g[:, None]
    b_eff = lin_bias.astype(np.float64) * g
    return w_eff.astype(np.float32), b_eff.astype(np.float32)


def quantize_int8_per_channel(weight_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel INT8 quantization: w_fp32 ~= w_q8 * scale[:, None]."""
    assert weight_2d.ndim == 2
    w = weight_2d.astype(np.float32)
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def prepare_folded_tensors(raw_tensors: dict[str, np.ndarray], cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Fold LayerNorms and ConvNeXt residual scales into linear layers."""
    mcfg = cfg["model"]
    n_enc = int(mcfg["n_enc_blocks"])
    n_dec = int(mcfg["n_dec_blocks"])

    out: dict[str, np.ndarray] = {}
    out["emb.weight"] = raw_tensors["emb.weight"].astype(np.float32)

    for prefix, count in (("enc", n_enc), ("dec", n_dec)):
        for i in range(count):
            p = f"{prefix}.{i}"
            # Squeeze PyTorch Conv1d [D, 1, K] -> [D, K]
            dw_w = raw_tensors[f"{p}.dw.weight"].astype(np.float32)
            if dw_w.ndim == 3:
                dw_w = dw_w[:, 0, :]
            out[f"{p}.dw.weight"] = dw_w
            out[f"{p}.dw.bias"] = raw_tensors[f"{p}.dw.bias"].astype(np.float32)

            pw1_w, pw1_b = fold_layernorm_into_linear(
                raw_tensors[f"{p}.ln.weight"],
                raw_tensors[f"{p}.ln.bias"],
                raw_tensors[f"{p}.pw1.weight"],
                raw_tensors[f"{p}.pw1.bias"],
            )
            out[f"{p}.pw1.weight"] = pw1_w
            out[f"{p}.pw1.bias"] = pw1_b

            pw2_w, pw2_b = fold_layer_scale(
                raw_tensors[f"{p}.gamma"],
                raw_tensors[f"{p}.pw2.weight"],
                raw_tensors[f"{p}.pw2.bias"],
            )
            out[f"{p}.pw2.weight"] = pw2_w
            out[f"{p}.pw2.bias"] = pw2_b

    for j in range(2):
        p = f"dur.blocks.{j}"
        dw_w = raw_tensors[f"{p}.dw.weight"].astype(np.float32)
        if dw_w.ndim == 3:
            dw_w = dw_w[:, 0, :]
        out[f"dur.{j}.dw.weight"] = dw_w
        out[f"dur.{j}.dw.bias"] = raw_tensors[f"{p}.dw.bias"].astype(np.float32)

        pw_w, pw_b = fold_layernorm_into_linear(
            raw_tensors[f"{p}.ln.weight"],
            raw_tensors[f"{p}.ln.bias"],
            raw_tensors[f"{p}.pw.weight"],
            raw_tensors[f"{p}.pw.bias"],
        )
        out[f"dur.{j}.pw.weight"] = pw_w
        out[f"dur.{j}.pw.bias"] = pw_b

    out["dur.proj.weight"] = raw_tensors["dur.proj.weight"].astype(np.float32)
    out["dur.proj.bias"] = raw_tensors["dur.proj.bias"].astype(np.float32)

    out["pos.proj.weight"] = raw_tensors["pos_proj.weight"].astype(np.float32)
    out["pos.proj.bias"] = raw_tensors["pos_proj.bias"].astype(np.float32)

    head_w, head_b = fold_layernorm_into_linear(
        raw_tensors["final_ln.weight"],
        raw_tensors["final_ln.bias"],
        raw_tensors["head.weight"],
        raw_tensors["head.bias"],
    )
    out["head.weight"] = head_w
    out["head.bias"] = head_b
    return out


def _should_quantize_q8(name: str, arr: np.ndarray) -> bool:
    if arr.ndim != 2:
        return False
    # Quantize large 2D linear matrices (pw1, pw2, dur.pw, head)
    return name.endswith(".pw1.weight") or name.endswith(".pw2.weight") or name.endswith(".pw.weight") or name == "head.weight"


def write_vtts_binary(
    folded_tensors: dict[str, np.ndarray],
    cfg: dict[str, Any],
    out_path: str | Path,
    quant: str = "q8",
) -> Path:
    """Write folded tensors into a 64-byte aligned .vtts binary file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    mcfg = cfg["model"]
    acfg = cfg["audio"]
    quant_type = DTYPE_INT8_PER_CH if quant == "q8" else DTYPE_FP32

    names = list(folded_tensors.keys())
    n_tensors = len(names)

    # Header: 64 bytes (4s + 15I = 4 + 60 = 64 bytes)
    # Tensor directory: n_tensors * 64 bytes (36s + 5I + 2Q = 36 + 20 + 16? Wait: 36 + 20 + 16 = 72! Let's make name 28 bytes -> 28 + 20 + 16 = 64 bytes!)
    header_size = 64
    dir_entry_size = 64
    data_cursor = _align_up(header_size + n_tensors * dir_entry_size)

    entries: list[bytes] = []
    blobs: list[tuple[int, bytes]] = []

    for name in names:
        arr = np.ascontiguousarray(folded_tensors[name], dtype=np.float32)
        name_bytes = name.encode("ascii")
        if len(name_bytes) >= 28:
            raise ValueError(f"Tensor name too long (>=28 bytes): {name}")
        name_padded = name_bytes + b"\x00" * (28 - len(name_bytes))

        ndims = arr.ndim
        shape = [1, 1, 1]
        for k in range(ndims):
            shape[k] = int(arr.shape[k])

        if quant_type == DTYPE_INT8_PER_CH and _should_quantize_q8(name, arr):
            q_arr, scales = quantize_int8_per_channel(arr)
            q_bytes = q_arr.tobytes()
            s_bytes = scales.tobytes()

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

        # 28s + 5I (dtype, ndims, s0, s1, s2) + 2Q (data_offset, scale_offset) = 28 + 20 + 16 = 64 bytes
        entry = struct.pack(
            "<28s5I2Q",
            name_padded,
            dtype_code,
            ndims,
            shape[0],
            shape[1],
            shape[2],
            data_offset,
            scale_offset,
        )
        assert len(entry) == 64
        entries.append(entry)

    d_model = int(mcfg["d_model"])
    d_ff = d_model * int(mcfg.get("mlp_expansion", 3))
    header = struct.pack(
        "<4s15I",
        VTTS_MAGIC,
        VTTS_VERSION,
        quant_type,
        FLAG_LN_FOLDED,
        int(acfg["sample_rate"]),
        int(acfg["n_fft"]),
        int(acfg["hop_length"]),
        int(mcfg["vocab_size"]),
        d_model,
        d_ff,
        int(mcfg["n_enc_blocks"]),
        int(mcfg["n_dec_blocks"]),
        int(mcfg.get("conv_kernel_size", 7)),
        int(mcfg.get("dur_kernel_size", 3)),
        n_tensors,
        0,
    )
    assert len(header) == 64

    with open(out_path, "wb") as f:
        f.write(header)
        for e in entries:
            f.write(e)
        for offset, blob in blobs:
            cur = f.tell()
            if offset > cur:
                f.write(b"\x00" * (offset - cur))
            f.write(blob)

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PyTorch VietTTS checkpoint to .vtts binary.")
    parser.add_argument("--ckpt", required=True, help="Path to PyTorch .pt checkpoint")
    parser.add_argument("--config", required=True, help="Path to train_t4.json")
    parser.add_argument("--out", required=True, help="Output .vtts file path")
    parser.add_argument("--quant", choices=["fp32", "q8"], default="q8")
    args = parser.parse_args()

    import torch  # Deferred so export utilities can be used with NumPy locally

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    raw = {k: v.detach().cpu().numpy() for k, v in sd.items()}

    folded = prepare_folded_tensors(raw, cfg)
    out = write_vtts_binary(folded, cfg, args.out, quant=args.quant)
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"Exported {out} ({args.quant}, {size_mb:.2f} MiB, {len(folded)} tensors)")


if __name__ == "__main__":
    main()
