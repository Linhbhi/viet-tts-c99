"""Export VietTTS-C99 v5 (Piper VITS medium) inference weights (.npz or state_dict) to .vtts v5 binary.

All dense Conv1d [out_c, in_c, K] are transposed to [out_c, K * in_c] (im2col GEMM) and all
ConvTranspose1d [in_c, out_c, K] are transposed to [K * out_c, in_c] (scatter-GEMM) so EVERY
compute-heavy op in C99 runs on our unified ARM64 NEON + pthreads Q8/FP32 Linear kernel!
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

from export_bin import DTYPE_FP32, DTYPE_INT8_PER_CH, VTTS_MAGIC, _align_up, quantize_int8_per_channel

VTTS_VERSION_5 = 5
DTYPE_INT4_G32 = 2


def quantize_int4_g32(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric 4-bit group-32 quantization (range [-7, +7] stored as +8 in split lo/hi nibbles + FP16 scales)."""
    assert arr.ndim == 2 and (arr.shape[1] % 32) == 0, f"Invalid shape for Q4_G32: {arr.shape}"
    oc, ic = arr.shape
    ng = ic // 32
    g = arr.reshape(oc, ng, 32).astype(np.float32)
    amax = np.max(np.abs(g), axis=-1)  # [oc, ng]
    scales_f16 = (amax / 7.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    safe_s = np.where(scales_f32 > 1e-12, scales_f32, 1.0)
    q = np.clip(np.rint(g / safe_s[:, :, None]), -7, 7).astype(np.int16)
    q = np.where(scales_f32[:, :, None] > 1e-12, q, 0)
    u = (q + 8).astype(np.uint8)  # [oc, ng, 32], values in 1..15
    packed = (u[:, :, :16] & 0x0F) | ((u[:, :, 16:] & 0x0F) << 4)  # [oc, ng, 16]
    return np.ascontiguousarray(packed.reshape(oc, ic // 2)), np.ascontiguousarray(scales_f16.view(np.uint16))


def _conv1d_to_im2col(w: np.ndarray) -> np.ndarray:
    """[out_c, in_c, K] -> [out_c, K * in_c] in [k, in_c] layout."""
    assert w.ndim == 3
    oc, ic, k = w.shape
    return np.ascontiguousarray(w.transpose(0, 2, 1).reshape(oc, k * ic), dtype=np.float32)


def _conv1d_k1(w: np.ndarray) -> np.ndarray:
    """[out_c, in_c, 1] -> [out_c, in_c]."""
    assert w.ndim == 3 and w.shape[2] == 1
    return np.ascontiguousarray(w[:, :, 0], dtype=np.float32)


def _convt1d_to_linear(w: np.ndarray) -> np.ndarray:
    """PyTorch ConvTranspose1d [in_c, out_c, K] -> [K * out_c, in_c] in [k, out_c] row layout."""
    assert w.ndim == 3
    ic, oc, k = w.shape
    return np.ascontiguousarray(w.transpose(2, 1, 0).reshape(k * oc, ic), dtype=np.float32)


def prepare_tensors_v5(raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}

    def get(k: str) -> np.ndarray:
        return np.asarray(raw[k], dtype=np.float32)

    # ---- 1. TextEncoder (enc_p) ----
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
        out[f"ep.{i}.rk.w"] = np.ascontiguousarray(get(f"{pa}.emb_rel_k")[0])  # [9, 96]
        out[f"ep.{i}.rv.w"] = np.ascontiguousarray(get(f"{pa}.emb_rel_v")[0])  # [9, 96]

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

    # ---- 2. StochasticDurationPredictor (dp, reverse inference path only) ----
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

    # Reverse path executes ConvFlows at indices 7, 5, 3 (index 1 is skipped by flows[:-2] + [flows[-1]])
    for slot, src_idx in enumerate([7, 5, 3]):
        sp = f"dp.flows.{src_idx}"
        dp = f"dp.f{slot}"
        out[f"{dp}.pre.w"] = _conv1d_k1(get(f"{sp}.pre.weight"))
        out[f"{dp}.pre.b"] = get(f"{sp}.pre.bias")
        export_dds(f"{sp}.convs", f"{dp}.c")
        out[f"{dp}.proj.w"] = _conv1d_k1(get(f"{sp}.proj.weight"))
        out[f"{dp}.proj.b"] = get(f"{sp}.proj.bias")

    # ---- 3. ResidualCouplingBlock (flow, reverse order: indices 6, 4, 2, 0) ----
    for slot, src_idx in enumerate([6, 4, 2, 0]):
        sp = f"flow.flows.{src_idx}"
        dp = f"fl.{slot}"
        out[f"{dp}.pre.w"] = _conv1d_k1(get(f"{sp}.pre.weight"))
        out[f"{dp}.pre.b"] = get(f"{sp}.pre.bias")
        for l in range(4):
            out[f"{dp}.in.{l}.w"] = _conv1d_to_im2col(get(f"{sp}.enc.in_layers.{l}.weight"))
            out[f"{dp}.in.{l}.b"] = get(f"{sp}.enc.in_layers.{l}.bias")
            out[f"{dp}.rs.{l}.w"] = _conv1d_k1(get(f"{sp}.enc.res_skip_layers.{l}.weight"))
            out[f"{dp}.rs.{l}.b"] = get(f"{sp}.enc.res_skip_layers.{l}.bias")
        out[f"{dp}.post.w"] = _conv1d_k1(get(f"{sp}.post.weight"))
        out[f"{dp}.post.b"] = get(f"{sp}.post.bias")

    # ---- 4. HiFi-GAN Generator (dec, medium resblock='2', ups=[8,8,4]) ----
    out["dc.pre.w"] = _conv1d_to_im2col(get("dec.conv_pre.weight"))
    out["dc.pre.b"] = get("dec.conv_pre.bias")
    for u in range(3):
        out[f"dc.up.{u}.w"] = _convt1d_to_linear(get(f"dec.ups.{u}.weight"))
        out[f"dc.up.{u}.b"] = get(f"dec.ups.{u}.bias")
    for r in range(9):
        for c in range(2):
            out[f"dc.rb.{r}.{c}.w"] = _conv1d_to_im2col(get(f"dec.resblocks.{r}.convs.{c}.weight"))
            out[f"dc.rb.{r}.{c}.b"] = get(f"dec.resblocks.{r}.convs.{c}.bias")
    out["dc.post.w"] = _conv1d_to_im2col(get("dec.conv_post.weight"))
    return out


def _should_q8_v5(name: str, arr: np.ndarray) -> bool:
    if arr.ndim != 2:
        return False
    # Keep tiny/sensitive layers (embeddings, rel pos, SDP 1-ch pre/proj, final conv_post) in FP32
    if name in ("ep.emb.w", "dc.post.w") or ".rk." in name or ".rv." in name or ".dw." in name:
        return False
    if arr.shape[0] < 32 or arr.shape[1] < 32:
        return False
    return True


def write_vtts_v5_binary(
    tensors: dict[str, np.ndarray],
    out_path: str | Path,
    quant: str = "q8",
    sample_rate: int = 22050,
    hop_length: int = 256,
    noise_scale: float = 0.667,
    length_scale: float = 1.0,
    noise_scale_w: float = 0.8,
    version: int = VTTS_VERSION_5,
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
            _should_q8_v5(name, arr)
            and (arr.shape[1] % 32 == 0)
            and ((quant == "q4") or (quant == "q4q8" and not name.startswith("dc.") and not name.startswith("dp.")))
        )
        use_q8 = (
            _should_q8_v5(name, arr)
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

    # Header v5 (64 bytes = 4s + 12I + 3f = 4 + 48 + 12 = 64 bytes!)
    # u0=version(5), u1=quant_type, u2=sample_rate, u3=hop_length, u4=n_vocab(256)
    # u5=inter_ch(192)|(hidden_ch(192)<<16)
    # u6=filter_ch(768)|(n_heads(2)<<16)|(n_layers(6)<<24)
    # u7=up_init_ch(256)|(n_flows(4)<<16)|(wn_layers(4)<<24)
    # u8=up0(8)|(up1(8)<<8)|(up2(4)<<16)|(resblock_type(2)<<24)
    # u9=n_tensors
    # u10=reserved(0), u11=reserved(0)
    # f0=noise_scale, f1=length_scale, f2=noise_scale_w
    u5 = 192 | (192 << 16)
    u6 = 768 | (2 << 16) | (6 << 24)
    u7 = 256 | (4 << 16) | (4 << 24)
    u8 = 8 | (8 << 8) | (4 << 16) | (2 << 24)

    header = struct.pack(
        "<4s12I3f",
        VTTS_MAGIC,
        int(version),
        quant_type,
        sample_rate,
        hop_length,
        256,
        u5, u6, u7, u8,
        n_tensors,
        0, 0,
        float(noise_scale),
        float(length_scale),
        float(noise_scale_w),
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


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Convert vits_v5/v6_infer.npz to .vtts FP32/Q8/Q4Q8/Q4.")
    p.add_argument("npz", help="Input vits_v5_infer.npz or vits_v6_infer.npz")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--version", type=int, default=5, choices=[5, 6])
    p.add_argument("--noise-scale", type=float, default=0.667)
    p.add_argument("--noise-w", type=float, default=0.8)
    args = p.parse_args()

    raw = dict(np.load(args.npz))
    prepped = prepare_tensors_v5(raw)
    od = Path(args.out_dir)
    pfx = f"viet_tts_v{args.version}"
    kw = dict(version=args.version, noise_scale=args.noise_scale, noise_scale_w=args.noise_w)
    p_q4 = write_vtts_v5_binary(prepped, od / f"{pfx}_q4.vtts", quant="q4", **kw)
    p_q4q8 = write_vtts_v5_binary(prepped, od / f"{pfx}_q4q8.vtts", quant="q4q8", **kw)
    p_q8 = write_vtts_v5_binary(prepped, od / f"{pfx}_q8.vtts", quant="q8", **kw)
    p_f32 = write_vtts_v5_binary(prepped, od / f"{pfx}_fp32.vtts", quant="fp32", **kw)
    print(
        f"Exported v{args.version}: Q4={p_q4.stat().st_size/1e6:.2f} MB | Q4Q8={p_q4q8.stat().st_size/1e6:.2f} MB | "
        f"Q8={p_q8.stat().st_size/1e6:.2f} MB | FP32={p_f32.stat().st_size/1e6:.2f} MB"
    )
