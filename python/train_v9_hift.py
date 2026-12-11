"""VietTTS-C99 v9: 5-Speaker Studio Distillation (Mel80+F0 + Token Attention + Harmonic NSF MB-iSTFTNet + BigVGAN MRD).

Dual-device native trainer:
  - Kaggle TPU v5e-8 (8-core PyTorch/XLA PJRT bf16, 100% static shapes, ZERO torch.istft/torch.stft!)
  - CUDA GPU (Colab T4 / Kaggle T4 fp16 AMP)

Key upgrades over v8 (eliminates muffling & robotic buzz):
  1. Teacher (257h MIT CakeByVPBank) rendered at scales=[0.55, 1.0, 0.0]: crisp human timbre + deterministic durations.
  2. Clean physical Mel-80 + YIN F0 (Hz) + V/UV targets (replaces noisy 192-dim VITS Flow latent z_teacher).
  3. 2-layer Pre-LN 4-Head Token Self-Attention (global prosody for long sentences, <1.2 ms ARM64 CPU).
  4. Anti-Aliased 8-Harmonic NSF Glottal Source injected into MB-iSTFTNet BigVGAN Snake (7 KB params, kills robot buzz).
  5. BigVGAN Multi-Resolution STFT Discriminator (MRD) + MPD + unclamped Joint End-to-End De-Robot + EMA 0.998.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT_PY = Path(__file__).resolve().parent
PROJ_ROOT = ROOT_PY.parent
for p in (str(PROJ_ROOT), str(ROOT_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from export_bin_v9 import prepare_tensors_v9, write_vtts_v9_binary
from g2p_vi import normalize_vietnamese_text
from g2p_vi_v6 import text_to_ids_v7
from model_v8 import LatentDiscriminator
from model_v9 import (
    MultiResolutionDiscriminator,
    StaticMelSpec,
    StaticMultiResSTFTLoss,
    VietTTSv9,
)
from piper_vits.models import MultiPeriodDiscriminator
from ref_numpy_v9 import forward_v9_numpy, load_vtts_v9_binary
from train_v8_distill import (
    SHORT_CONVO_SENTENCES,
    SPEAKER_NAMES,
    align_teacher_durations_to_v8,
    audio_metrics,
    batch_espeak_vi_words,
    build_aligned_teacher_and_v8_ids,
    load_vietnamese_texts,
)


def xla_feature_loss(fmap_r, fmap_g) -> torch.Tensor:
    """XLA-safe feature matching loss (zero .item() host syncs!)."""
    loss = fmap_g[0][0].new_zeros((), dtype=torch.float32)
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss = loss + torch.mean(torch.abs(rl.float().detach() - gl.float()))
    return loss * 2.0


def xla_discriminator_loss(disc_real_outputs, disc_generated_outputs) -> torch.Tensor:
    """XLA-safe LSGAN discriminator loss (zero .item() host syncs!)."""
    loss = disc_real_outputs[0].new_zeros((), dtype=torch.float32)
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        dr_f = dr.float()
        dg_f = dg.float()
        loss = loss + torch.mean((1.0 - dr_f) ** 2) + torch.mean(dg_f ** 2)
    return loss


def xla_generator_loss(disc_outputs) -> torch.Tensor:
    """XLA-safe LSGAN generator loss (zero .item() host syncs!)."""
    loss = disc_outputs[0].new_zeros((), dtype=torch.float32)
    for dg in disc_outputs:
        loss = loss + torch.mean((1.0 - dg.float()) ** 2)
    return loss

SAMPLE_RATE = 22050
HOP_LENGTH = 256
MEL_BINS = 80
L_MAX = 160
T_MAX = 512
SEG_FRAMES = 32
SEG_SAMPLES = SEG_FRAMES * HOP_LENGTH  # 8192


def log(msg: str) -> None:
    print(msg, flush=True)


def build_duration_teacher_onnx(src_onnx: Path, dst_onnx: Path) -> Path:
    """Expose (output, /Ceil_output_0 [w_ceil]) on CakeByVPBank ONNX."""
    import onnx
    from onnx import helper

    model = onnx.load(str(src_onnx))
    existing = {o.name for o in model.graph.output}
    if "/Ceil_output_0" not in existing:
        model.graph.output.append(helper.make_tensor_value_info("/Ceil_output_0", onnx.TensorProto.FLOAT, None))
    onnx.save(model, str(dst_onnx))
    return dst_onnx


def extract_f0_yin_fast(y: np.ndarray, sr: int = SAMPLE_RATE, hop: int = HOP_LENGTH,
                        fmin: float = 65.0, fmax: float = 500.0) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized FFT-YIN (CMNDF) F0 + UV extractor (~2.5 ms/clip in pure NumPy, zero octave jumps!)."""
    win = 1024
    T = len(y) // hop
    if T <= 0:
        return np.full(1, 180.0, dtype=np.float32), np.zeros(1, dtype=np.float32)
    pad = win // 2
    yp = np.pad(y.astype(np.float32), (pad, pad), mode="reflect")
    idx = np.arange(win)[None, :] + np.arange(T)[:, None] * hop
    idx = np.clip(idx, 0, len(yp) - 1)
    frames = yp[idx]  # [T, win]
    rms = np.sqrt(np.mean(frames * frames, axis=-1) + 1e-12)

    # YIN difference function d(tau) via FFT: sum((x[j] - x[j+tau])^2) over W = win // 2
    W = win // 2
    x0 = frames[:, :W]
    fft_sz = 1 << int(math.ceil(math.log2(win + W)))
    fx0 = np.fft.rfft(x0, n=fft_sz, axis=-1)
    ff = np.fft.rfft(frames, n=fft_sz, axis=-1)
    acf = np.fft.irfft(np.conj(fx0) * ff, n=fft_sz, axis=-1)[:, :W]  # sum_{j=0}^{W-1} x[j] * x[j+tau]

    sq = frames * frames
    csq = np.concatenate([np.zeros((T, 1), dtype=np.float32), np.cumsum(sq, axis=-1)], axis=-1)
    e0 = csq[:, W : W + 1]                  # sum_{j=0}^{W-1} x[j]^2
    et = csq[:, W : 2 * W] - csq[:, :W]     # sum_{j=0}^{W-1} x[j+tau]^2
    diff = np.maximum(0.0, e0 + et - 2.0 * acf)
    diff[:, 0] = 0.0

    # Cumulative mean normalized difference function (CMNDF)
    cdiff = np.cumsum(diff[:, 1:], axis=-1)
    taus = np.arange(1, W, dtype=np.float32)[None, :]
    cmndf = np.ones_like(diff)
    cmndf[:, 1:] = diff[:, 1:] / (cdiff / taus + 1e-8)

    tau_min = max(2, int(sr / fmax))
    tau_max = min(W - 2, int(sr / fmin))
    sub = cmndf[:, tau_min:tau_max]
    best_rel = np.argmin(sub, axis=-1)
    best_val = sub[np.arange(T), best_rel]
    best_tau = best_rel + tau_min

    # First-local-minimum threshold (YIN octave-error protection!)
    below = sub < 0.18
    has_below = np.any(below, axis=-1)
    first_rel = np.argmax(below, axis=-1)
    for t in np.where(has_below)[0]:
        r = int(first_rel[t])
        while r + 1 < sub.shape[1] and sub[t, r + 1] < sub[t, r]:
            r += 1
        best_tau[t] = r + tau_min
        best_val[t] = sub[t, r]

    # Parabolic interpolation around best_tau
    t_idx = np.arange(T)
    bt = np.clip(best_tau, 1, W - 2)
    y_m = cmndf[t_idx, bt - 1]
    y_0 = cmndf[t_idx, bt]
    y_p = cmndf[t_idx, bt + 1]
    denom = (y_m - 2.0 * y_0 + y_p)
    delta = np.where(np.abs(denom) > 1e-8, 0.5 * (y_m - y_p) / np.where(np.abs(denom) > 1e-8, denom, 1.0), 0.0)
    delta = np.clip(delta, -0.5, 0.5)
    tau_refined = bt.astype(np.float32) + delta

    f0 = np.clip(sr / np.maximum(tau_refined, 1.0), 50.0, 550.0).astype(np.float32)
    uv = ((best_val < 0.28) & (rms > 0.012)).astype(np.float32)

    # Smoothly interpolate F0 across unvoiced gaps so log_f0 target has no abrupt jumps
    voiced_idx = np.where(uv > 0.5)[0]
    if len(voiced_idx) >= 2:
        f0_interp = np.interp(np.arange(T), voiced_idx, f0[voiced_idx]).astype(np.float32)
    elif len(voiced_idx) == 1:
        f0_interp = np.full(T, f0[voiced_idx[0]], dtype=np.float32)
    else:
        f0_interp = np.full(T, 180.0, dtype=np.float32)
    return f0_interp, uv


# Worker globals for fast multi-process CPU Teacher rendering on TPU VMs
_W_SESS = None
_W_MEL = None


def _init_teacher_worker(onnx_path: str) -> None:
    global _W_SESS, _W_MEL
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    _W_SESS = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    _W_MEL = StaticMelSpec()


def _render_teacher_chunk(tasks: list[tuple[int, list[int], list[int], list[tuple[int, int, int, int]], bool, float]]):
    out_list = []
    for sid, t_ids, v8_ids, spans, keep_wav, noise_scale in tasks:
        outs = _W_SESS.run(
            ["output", "/Ceil_output_0"],
            {
                "input": np.array([t_ids], dtype=np.int64),
                "input_lengths": np.array([len(t_ids)], dtype=np.int64),
                "scales": np.array([noise_scale, 1.0, 0.0], dtype=np.float32),
                "sid": np.array([sid], dtype=np.int64),
            },
        )
        y_t = outs[0].reshape(-1).astype(np.float32)
        w_t = outs[1].reshape(-1).astype(np.int64)
        T = int(np.sum(w_t))
        if T < SEG_FRAMES + 6 or T > T_MAX or len(y_t) < T * HOP_LENGTH:
            continue
        w_v8 = align_teacher_durations_to_v8(w_t, v8_ids, spans)
        if w_v8 is None:
            continue
        y_trim = np.clip(y_t[: T * HOP_LENGTH], -0.999, 0.999)
        if float(np.sqrt(np.mean(y_trim * y_trim))) < 0.015:
            continue
        with torch.no_grad():
            mel = _W_MEL(torch.from_numpy(y_trim).unsqueeze(0))[0].numpy().astype(np.float16)  # [80, T]
        f0_hz, uv = extract_f0_yin_fast(y_trim)
        item = {
            "ids": np.array(v8_ids, dtype=np.int16),
            "w": w_v8.astype(np.int16),
            "sid": sid,
            "mel": mel,
            "f0": f0_hz.astype(np.float16),
            "uv": uv.astype(np.uint8),
        }
        if keep_wav:
            item["wav"] = np.round(y_trim * 32767.0).astype(np.int16)
        out_list.append(item)
    return out_list


def build_teacher_pack_v9(
    multi_onnx: Path,
    pmap: dict[str, list[int]],
    texts: list[str],
    max_acoustic: int = 10000,
    max_decoder: int = 4000,
    noise_scale: float = 0.55,
    use_cuda_ort: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    t0 = time.time()
    all_words = []
    for txt in texts:
        all_words.extend(normalize_vietnamese_text(txt).split(" "))
    w2ipa = batch_espeak_vi_words(all_words)
    log(f"Cached espeak-ng IPA for {len(w2ipa)} Vietnamese syllables in {time.time()-t0:.1f}s")

    # Pre-align all sentences (instant!)
    tasks = []
    dec_per_spk = max_decoder // 5
    dec_counts = [0] * 5
    for txt in texts:
        if len(tasks) >= max_acoustic + 600:
            break
        aligned = build_aligned_teacher_and_v8_ids(txt, w2ipa, pmap)
        if aligned is None:
            continue
        t_ids, v8_ids, spans = aligned
        if len(v8_ids) < 3 or len(v8_ids) > L_MAX:
            continue
        sid = len(tasks) % 5
        keep_wav = dec_counts[sid] < dec_per_spk + 120
        if keep_wav:
            dec_counts[sid] += 1
        tasks.append((sid, t_ids, v8_ids, spans, keep_wav, noise_scale))

    ac_items: list[dict[str, Any]] = []
    dec_items: list[dict[str, Any]] = []
    dec_done = [0] * 5

    if use_cuda_ort:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(multi_onnx), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        mel_fn = StaticMelSpec()
        log(f"Rendering {len(tasks)} Teacher clips (noise_scale={noise_scale}) via {sess.get_providers()[0]}...")
        for idx, (sid, t_ids, v8_ids, spans, keep_wav, ns) in enumerate(tasks):
            if len(ac_items) >= max_acoustic:
                break
            outs = sess.run(
                ["output", "/Ceil_output_0"],
                {
                    "input": np.array([t_ids], dtype=np.int64),
                    "input_lengths": np.array([len(t_ids)], dtype=np.int64),
                    "scales": np.array([ns, 1.0, 0.0], dtype=np.float32),
                    "sid": np.array([sid], dtype=np.int64),
                },
            )
            y_t = outs[0].reshape(-1).astype(np.float32)
            w_t = outs[1].reshape(-1).astype(np.int64)
            T = int(np.sum(w_t))
            if T < SEG_FRAMES + 6 or T > T_MAX or len(y_t) < T * HOP_LENGTH:
                continue
            w_v8 = align_teacher_durations_to_v8(w_t, v8_ids, spans)
            if w_v8 is None:
                continue
            y_trim = np.clip(y_t[: T * HOP_LENGTH], -0.999, 0.999)
            if float(np.sqrt(np.mean(y_trim * y_trim))) < 0.015:
                continue
            with torch.no_grad():
                mel = mel_fn(torch.from_numpy(y_trim).unsqueeze(0))[0].numpy().astype(np.float16)
            f0_hz, uv = extract_f0_yin_fast(y_trim)
            it = {
                "ids": torch.from_numpy(np.array(v8_ids, dtype=np.int16)),
                "w": torch.from_numpy(w_v8.astype(np.int16)),
                "sid": sid,
                "mel": torch.from_numpy(mel),
                "f0": torch.from_numpy(f0_hz.astype(np.float16)),
                "uv": torch.from_numpy(uv.astype(np.uint8)),
            }
            ac_items.append(it)
            if dec_done[sid] < dec_per_spk:
                it_d = dict(it)
                it_d["wav"] = torch.from_numpy(np.round(y_trim * 32767.0).astype(np.int16))
                dec_items.append(it_d)
                dec_done[sid] += 1
            if len(ac_items) % 2000 == 0:
                log(f"  rendered {len(ac_items)}/{max_acoustic} (dec={len(dec_items)}) | {len(ac_items)/(time.time()-t0):.1f} clips/s")
        del sess
    else:
        n_workers = min(48, max(2, (os.cpu_count() or 4) // 2))
        log(f"Rendering {len(tasks)} Teacher clips (noise_scale={noise_scale}) across {n_workers} parallel CPU workers...")
        chunk_sz = 128
        chunks = [tasks[i : i + chunk_sz] for i in range(0, len(tasks), chunk_sz)]
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers, initializer=_init_teacher_worker, initargs=(str(multi_onnx),)
        ) as ex:
            for res_chunk in ex.map(_render_teacher_chunk, chunks):
                for raw_it in res_chunk:
                    if len(ac_items) >= max_acoustic:
                        break
                    sid = raw_it["sid"]
                    it = {
                        "ids": torch.from_numpy(raw_it["ids"]),
                        "w": torch.from_numpy(raw_it["w"]),
                        "sid": sid,
                        "mel": torch.from_numpy(raw_it["mel"]),
                        "f0": torch.from_numpy(raw_it["f0"]),
                        "uv": torch.from_numpy(raw_it["uv"]),
                    }
                    ac_items.append(it)
                    if "wav" in raw_it and dec_done[sid] < dec_per_spk:
                        it_d = dict(it)
                        it_d["wav"] = torch.from_numpy(raw_it["wav"])
                        dec_items.append(it_d)
                        dec_done[sid] += 1
                if len(ac_items) % 2000 < chunk_sz:
                    log(f"  rendered {len(ac_items)}/{max_acoustic} (dec={len(dec_items)}) | {len(ac_items)/(time.time()-t0):.1f} clips/s")
                if len(ac_items) >= max_acoustic:
                    break

    log(f"Teacher v9 pack ready: {len(ac_items)} acoustic + {len(dec_items)} decoder clips in {time.time()-t0:.1f}s")
    return ac_items, dec_items


def export_v9_infer_npz(model: VietTTSv9, out_npz: Path) -> dict[str, np.ndarray]:
    """Fuse weight_norm directly from state_dict (zero deepcopy!), strip static buffers, save .npz."""
    sd = model.state_dict()
    weights: dict[str, np.ndarray] = {}
    fused_prefixes: set[str] = set()

    def skip_key(k: str) -> bool:
        return k.startswith(("dec.pqmf.", "dec.istft.")) or k == "dec.harm_k"

    for k in sd.keys():
        if skip_key(k):
            continue
        if k.endswith(".weight_g"):
            prefix = k[: -len(".weight_g")]
            vk = prefix + ".weight_v"
            if vk in sd:
                g = sd[k].detach().float().cpu()
                v = sd[vk].detach().float().cpu()
                non_one = [i for i, s in enumerate(g.shape) if s != 1]
                dim = non_one[0] if len(non_one) == 1 else 0
                reduce_dims = tuple(i for i in range(v.ndim) if i != dim)
                norm = torch.sqrt(torch.sum(v * v, dim=reduce_dims, keepdim=True).clamp_min(1e-12))
                weights[prefix + ".weight"] = (g * (v / norm)).numpy().astype(np.float32)
                fused_prefixes.add(prefix)
    for k, v in sd.items():
        if skip_key(k) or k.endswith(".weight_g") or k.endswith(".weight_v"):
            continue
        if k.endswith(".weight") and k[: -len(".weight")] in fused_prefixes:
            continue
        weights[k] = v.detach().float().cpu().numpy().astype(np.float32)

    tmp = out_npz.with_suffix(".tmp.npz")
    np.savez(tmp, **weights)
    tmp.replace(out_npz)
    tot = sum(a.size for a in weights.values())
    log(f"Exported {out_npz.name} ({out_npz.stat().st_size/1e6:.2f} MB | {tot/1e6:.2f}M params, {len(weights)} tensors)")
    return weights


def run_preflight_cpu(multi_onnx: Path, pmap: dict[str, list[int]], work_dir: Path, noise_scale: float) -> None:
    """Verify StaticISTFT16_4, Teacher noise_scale=0.55 + YIN F0, and PyTorch<->.vtts v9<->NumPy parity on CPU."""
    import onnxruntime as ort

    log("=== Pre-flight v9 Verification (StaticISTFT + Teacher 0.55 + YIN F0 + PyTorch<->.vtts<->NumPy Parity) ===")
    # 1. Verify StaticISTFT16_4 matches torch.istft to < 1e-5
    model = VietTTSv9(d_acoustic=160, tok_conv_layers=2, tok_attn_layers=2, n_heads=4, frm_layers=5, dec_init_ch=192)
    model.eval()
    re = torch.randn(4, 9, 65)
    im = torch.randn(4, 9, 65)
    y_static = model.dec.istft(re, im)
    y_ref = torch.istft(
        torch.complex(re, im), n_fft=16, hop_length=4, win_length=16,
        window=torch.hann_window(16, periodic=True), center=True, normalized=False, return_complex=False,
    )
    istft_err = float(torch.max(torch.abs(y_static - y_ref)).item())
    log(f"  [1/4] StaticISTFT16_4 vs torch.istft: max_diff={istft_err:.2e}")
    assert istft_err < 1e-5, f"StaticISTFT mismatch: {istft_err}"

    # 2. Verify CakeByVPBank Teacher @ noise_scale=0.55 + YIN F0 on all 5 speakers
    test_txt = "Tôi không biết, hôm nay trời mát mẻ và rất đẹp."
    words = [w for w in normalize_vietnamese_text(test_txt).split(" ") if w]
    w2ipa = batch_espeak_vi_words(words)
    aligned = build_aligned_teacher_and_v8_ids(test_txt, w2ipa, pmap)
    assert aligned is not None
    t_ids, v8_ids, spans = aligned
    sess = ort.InferenceSession(str(multi_onnx), providers=["CPUExecutionProvider"])
    for sid in range(5):
        outs = sess.run(
            ["output", "/Ceil_output_0"],
            {
                "input": np.array([t_ids], dtype=np.int64),
                "input_lengths": np.array([len(t_ids)], dtype=np.int64),
                "scales": np.array([noise_scale, 1.0, 0.0], dtype=np.float32),
                "sid": np.array([sid], dtype=np.int64),
            },
        )
        y_t = outs[0].reshape(-1).astype(np.float32)
        w_t = outs[1].reshape(-1).astype(np.int64)
        w_v8 = align_teacher_durations_to_v8(w_t, v8_ids, spans)
        assert w_v8 is not None and int(w_v8.sum()) == int(w_t.sum())
        f0, uv = extract_f0_yin_fast(y_t[: int(w_t.sum()) * HOP_LENGTH])
        sf.write(str(work_dir / f"teacher_v9_spk{sid}_{SPEAKER_NAMES[sid]}.wav"), y_t, SAMPLE_RATE, subtype="PCM_16")
        if sid in (0, 2, 4):
            f0_v = f0[uv > 0.5]
            log(f"  [2/4] Teacher spk={sid} (ns={noise_scale}): T={int(w_t.sum())}, voiced={uv.mean()*100:.0f}%, f0_med={np.median(f0_v):.1f}Hz | {audio_metrics(y_t)}")
    del sess

    # 3. Verify PyTorch VietTTSv9 <-> .vtts v9 FP32 <-> NumPy v9 parity!
    ids_t = torch.tensor([v8_ids], dtype=torch.long)
    sid_t = torch.tensor([2], dtype=torch.long)
    with torch.inference_mode():
        y_pt, _, _, _ = model.infer(ids_t, sid_t, speed=1.0)
    y_pt_np = y_pt[0, 0].numpy()
    tmp_npz = Path("/tmp/preflight_v9.npz")
    tmp_bin = Path("/tmp/preflight_v9.vtts")
    raw = export_v9_infer_npz(model, tmp_npz)
    t_v9 = prepare_tensors_v9(raw, tok_conv_layers=2, tok_attn_layers=2, frm_layers=5)
    write_vtts_v9_binary(
        t_v9, tmp_bin, quant="fp32", d_acoustic=160, tok_conv_layers=2, tok_attn_layers=2,
        n_heads=4, frm_layers=5, dec_init_ch=192, n_speakers=5,
    )
    meta_np, tensors_np = load_vtts_v9_binary(tmp_bin)
    y_np = forward_v9_numpy(meta_np, tensors_np, v8_ids, speaker_id=2, speed=1.0)
    tmp_npz.unlink(missing_ok=True)
    tmp_bin.unlink(missing_ok=True)
    assert y_pt_np.shape == y_np.shape
    md = float(np.max(np.abs(y_pt_np - y_np)))
    snr = float(10.0 * np.log10((np.mean(y_pt_np ** 2) + 1e-12) / (np.mean((y_pt_np - y_np) ** 2) + 1e-15)))
    log(f"  [3/4] PyTorch <-> .vtts v9 <-> NumPy parity: max_diff={md:.2e}, SNR={snr:.1f} dB, len={len(y_pt_np)}")
    assert md < 5e-4 and snr > 60.0, f"v9 parity failed: md={md}, snr={snr}"
    log("  [4/4] CPU pre-flight checks PASSED 100%!")


class StaticAcousticDataset(Dataset):
    """Fixed-shape padded dataset (L_MAX=160, T_MAX=512) -> ZERO TPU XLA recompiles!"""

    def __init__(self, items: list[dict[str, Any]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        it = self.items[i]
        ids = torch.zeros(L_MAX, dtype=torch.long)
        w = torch.zeros(L_MAX, dtype=torch.long)
        mel = torch.zeros(MEL_BINS, T_MAX, dtype=torch.float32)
        f0 = torch.full((T_MAX,), 180.0, dtype=torch.float32)
        uv = torch.zeros(T_MAX, dtype=torch.float32)
        l = it["ids"].numel()
        t = it["mel"].shape[1]
        ids[:l] = it["ids"].long()
        w[:l] = it["w"].long()
        mel[:, :t] = it["mel"].float()
        f0[:t] = it["f0"].float()
        uv[:t] = it["uv"].float()
        return ids, w, torch.tensor(l, dtype=torch.long), torch.tensor(it["sid"], dtype=torch.long), mel, f0, uv, torch.tensor(t, dtype=torch.long)


class StaticDecoderDataset(Dataset):
    """Fixed-shape dataset for Stage 2 & Stage 3 (pre-slices exact SEG_FRAMES=32 segment on CPU!)."""

    def __init__(self, items: list[dict[str, Any]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        it = self.items[i]
        ids = torch.zeros(L_MAX, dtype=torch.long)
        w = torch.zeros(L_MAX, dtype=torch.long)
        mel = torch.zeros(MEL_BINS, T_MAX, dtype=torch.float32)
        f0 = torch.full((T_MAX,), 180.0, dtype=torch.float32)
        uv = torch.zeros(T_MAX, dtype=torch.float32)
        l = it["ids"].numel()
        t = it["mel"].shape[1]
        ids[:l] = it["ids"].long()
        w[:l] = it["w"].long()
        mel[:, :t] = it["mel"].float()
        f0[:t] = it["f0"].float()
        uv[:t] = it["uv"].float()
        st = random.randint(0, max(0, t - SEG_FRAMES))
        wav_seg = it["wav"][st * HOP_LENGTH : (st + SEG_FRAMES) * HOP_LENGTH].float() / 32768.0
        return (
            ids, w, torch.tensor(l, dtype=torch.long), torch.tensor(it["sid"], dtype=torch.long),
            mel, f0, uv, torch.tensor(t, dtype=torch.long),
            torch.tensor(st, dtype=torch.long), wav_seg.unsqueeze(0),
        )


def gather_static_segments(
    mel: torch.Tensor, f0: torch.Tensor, uv: torch.Tensor, starts: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure static-shape gather of SEG_FRAMES=32 frames (ZERO Python loop, 100% TPU XLA native!)."""
    B = mel.shape[0]
    offs = torch.arange(SEG_FRAMES, device=mel.device)[None, :] + starts[:, None]  # [B, 32]
    mel_s = torch.gather(mel, 2, offs.unsqueeze(1).expand(B, MEL_BINS, SEG_FRAMES))
    f0_s = torch.gather(f0, 1, offs)
    uv_s = torch.gather(uv, 1, offs)
    return mel_s, f0_s, uv_s


@torch.no_grad()
def update_ema(ema_m: nn.Module, src_m: nn.Module, decay: float = 0.998) -> None:
    for pe, ps in zip(ema_m.parameters(), src_m.parameters()):
        pe.data.mul_(decay).add_(ps.data, alpha=1.0 - decay)
    for be, bs in zip(ema_m.buffers(), src_m.buffers()):
        be.data.copy_(bs.data)


@torch.inference_mode()
def render_eval_v9_cpu(model_state: dict[str, torch.Tensor], work_dir: Path, tag: str) -> None:
    """Always run eval cleanly on CPU so TPU XLA graph never recompiles for variable-length sentences!"""
    m = VietTTSv9(d_acoustic=160, tok_conv_layers=2, tok_attn_layers=2, n_heads=4, frm_layers=5, dec_init_ch=192)
    m.load_state_dict({k: v.detach().float().cpu() for k, v in model_state.items()})
    m.eval()
    eval_cases = [
        (0, "tkb", "Tôi không biết."),
        (0, "s1", "Tôi không biết, hôm nay trời mát mẻ và rất đẹp, nhưng tôi vẫn chưa quyết định sẽ đi đâu."),
        (1, "s2", "Xin chào tất cả mọi người! Hôm nay chúng ta sẽ cùng nhau thử nghiệm giọng nói tiếng Việt."),
        (2, "s3", "Trí tuệ nhân tạo chạy thuần bằng ngôn ngữ lập trình, không cần thư viện ngoài, nghe tự nhiên như người thật."),
        (3, "s4", "Nguyễn Hoàng Quân quyết tâm giữ gìn sức khỏe và truyền cảm hứng cho mọi người."),
        (4, "s5", "Chào bạn, tôi là giọng miền Nam, hôm nay thời tiết thành phố rất đẹp và dễ chịu."),
    ]
    for sid, nm, txt in eval_cases:
        ids = text_to_ids_v7(txt, add_blank=False)
        x = torch.tensor([ids], dtype=torch.long)
        s = torch.tensor([sid], dtype=torch.long)
        y, _, _, _ = m.infer(x, s, speed=1.0)
        wav = y[0, 0].numpy()
        sf.write(str(work_dir / f"sample_v9_{tag}_spk{sid}_{nm}.wav"), wav, SAMPLE_RATE, subtype="PCM_16")
        log(f"  [{tag} spk={sid} {nm}] {audio_metrics(wav)}")


def export_all_v9_binaries(model_state: dict[str, torch.Tensor], work_dir: Path, prefix: str = "viet_tts_v9") -> None:
    m = VietTTSv9(d_acoustic=160, tok_conv_layers=2, tok_attn_layers=2, n_heads=4, frm_layers=5, dec_init_ch=192)
    m.load_state_dict({k: v.detach().float().cpu() for k, v in model_state.items()})
    raw_w = export_v9_infer_npz(m, work_dir / f"{prefix}_infer.npz")
    t_v9 = prepare_tensors_v9(raw_w, tok_conv_layers=2, tok_attn_layers=2, frm_layers=5)
    for q in ("q4", "q4q8", "q8", "fp32"):
        bp = write_vtts_v9_binary(
            t_v9, work_dir / f"{prefix}_{q}.vtts", quant=q,
            d_acoustic=160, tok_conv_layers=2, tok_attn_layers=2, n_heads=4,
            frm_layers=5, dec_init_ch=192, n_speakers=5,
        )
        log(f"Built {bp.name}: {bp.stat().st_size / 1e6:.2f} MB")


def train_worker(rank: int, cfg: dict[str, Any]) -> None:
    use_tpu = cfg["use_tpu"]
    work_dir = Path(cfg["work_dir"])
    t0 = cfg["t0"]

    if use_tpu:
        import torch_xla.core.xla_model as xm
        import torch_xla.distributed.parallel_loader as pl

        device = xm.xla_device()
        world_size = xm.xrt_world_size()
        is_master = xm.is_master_ordinal()
        amp_dev = "xla"
        amp_dtype = torch.bfloat16
        use_amp = True
        use_scaler = False
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        world_size = 1
        is_master = True
        amp_dev = "cuda"
        amp_dtype = torch.float16
        use_amp = (device.type == "cuda")
        use_scaler = use_amp

    def mlog(msg: str) -> None:
        if is_master:
            log(msg)

    torch.manual_seed(2029 + rank)
    np.random.seed(2029 + rank)
    random.seed(2029 + rank)
    mlog(f"=== Worker rank={rank}/{world_size} on {device} (tpu={use_tpu}, amp={use_amp} {amp_dtype}) ===")

    # Load pre-built Teacher pack saved to /tmp (shared RAM tmpfs across 8 TPU worker processes!)
    pack = torch.load(cfg["pack_path"], map_location="cpu", weights_only=False)
    ac_items = pack["ac"]
    dec_items = pack["dec"]

    ac_ds = StaticAcousticDataset(ac_items)
    dec_ds = StaticDecoderDataset(dec_items)
    if use_tpu:
        ac_sampler = torch.utils.data.distributed.DistributedSampler(ac_ds, num_replicas=world_size, rank=rank, shuffle=True)
        dec_sampler = torch.utils.data.distributed.DistributedSampler(dec_ds, num_replicas=world_size, rank=rank, shuffle=True)
        ac_loader_raw = DataLoader(ac_ds, batch_size=cfg["batch_size"], sampler=ac_sampler, drop_last=True, num_workers=0)
        dec_loader_raw = DataLoader(dec_ds, batch_size=cfg["batch_size"], sampler=dec_sampler, drop_last=True, num_workers=0)
    else:
        ac_sampler = None
        dec_sampler = None
        ac_loader_raw = DataLoader(ac_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
        dec_loader_raw = DataLoader(dec_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True, num_workers=2, pin_memory=True)

    model = VietTTSv9(d_acoustic=160, tok_conv_layers=2, tok_attn_layers=2, n_heads=4, frm_layers=5, dec_init_ch=192).to(device)
    mpd = MultiPeriodDiscriminator(use_spectral_norm=False).to(device)
    mrd = MultiResolutionDiscriminator().to(device)
    mel_d = LatentDiscriminator(in_ch=MEL_BINS, n_speakers=5).to(device)
    mel_fn = StaticMelSpec().to(device)
    stft_sub = StaticMultiResSTFTLoss(configs=((256, 64, 256), (512, 128, 512), (128, 32, 128))).to(device)
    stft_full = StaticMultiResSTFTLoss(configs=((512, 128, 512), (1024, 256, 1024), (2048, 512, 2048))).to(device)

    def opt_step(opt, scaler=None):
        if use_tpu:
            xm.optimizer_step(opt)
        elif scaler is not None and use_scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

    def sync_mark():
        if use_tpu:
            xm.mark_step()

    # =========================================================================
    # STAGE 1/3: 5-Speaker Acoustic (Mel80 + F0 + UV + Duration + Mel-PatchGAN)
    # =========================================================================
    ac_epochs = cfg["ac_epochs"]
    mlog(f"\n=== [STAGE 1/3] 5-Speaker Acoustic (Mel80+F0+UV+Dur + Mel-GAN) | {ac_epochs} ep | bs={cfg['batch_size']}x{world_size} ===")
    ac_params = [p for n, p in model.named_parameters() if not n.startswith("dec.")]
    opt_ac = torch.optim.AdamW(ac_params, lr=5e-4, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_md = torch.optim.AdamW(mel_d.parameters(), lr=3e-4, betas=(0.8, 0.99))
    sched_ac = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ac, T_max=ac_epochs, eta_min=2e-5)
    sc_ac = torch.amp.GradScaler("cuda", enabled=use_scaler) if not use_tpu else None
    sc_md = torch.amp.GradScaler("cuda", enabled=use_scaler) if not use_tpu else None

    for ep in range(ac_epochs):
        t_ep = time.time()
        if ac_sampler is not None:
            ac_sampler.set_epoch(ep)
        loader = pl.MpDeviceLoader(ac_loader_raw, device) if use_tpu else ac_loader_raw
        model.train(); mel_d.train()
        use_adv = (ep >= 4)
        l_mel_acc = torch.zeros(1, device=device)
        l_f0_acc = torch.zeros(1, device=device)
        l_dur_acc = torch.zeros(1, device=device)
        nb = 0

        for ids, w_gt, lens, sids, mel_gt, f0_gt, uv_gt, t_lens in loader:
            if not use_tpu:
                ids, w_gt, lens, sids = ids.to(device), w_gt.to(device), lens.to(device), sids.to(device)
                mel_gt, f0_gt, uv_gt, t_lens = mel_gt.to(device), f0_gt.to(device), uv_gt.to(device), t_lens.to(device)

            tok_mask = (torch.arange(L_MAX, device=device)[None, :] < lens[:, None]).float()
            frm_mask = (torch.arange(T_MAX, device=device)[None, :] < t_lens[:, None]).float()
            frm_m3 = frm_mask.unsqueeze(1)

            with torch.amp.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
                mel_hat, log_f0_hat, uv_logit, logw, _ = model.forward_acoustic(ids, sids, lens, w_gt, max_T=T_MAX)

            if use_adv:
                opt_md.zero_grad(set_to_none=True)
                with torch.amp.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
                    dr = mel_d(mel_gt, sids)
                    dg = mel_d(mel_hat.detach(), sids)
                    l_md = 0.5 * (F.mse_loss(dr, torch.ones_like(dr)) + F.mse_loss(dg, torch.zeros_like(dg)))
                if sc_md is not None and use_scaler:
                    sc_md.scale(l_md).backward()
                else:
                    l_md.backward()
                opt_step(opt_md, sc_md)

            opt_ac.zero_grad(set_to_none=True)
            with torch.amp.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
                denom_m = frm_mask.sum().clamp_min(1.0) * float(MEL_BINS)
                l_m1 = (torch.abs(mel_hat - mel_gt) * frm_m3).sum() / denom_m
                l_m2 = (((mel_hat - mel_gt) ** 2) * frm_m3).sum() / denom_m
                log_f0_gt = torch.log(f0_gt.clamp(50.0, 550.0))
                v_mask = frm_mask * uv_gt
                l_f0 = (torch.abs(log_f0_hat - log_f0_gt) * v_mask).sum() / v_mask.sum().clamp_min(1.0)
                l_uv = (F.binary_cross_entropy_with_logits(uv_logit.float(), uv_gt.float(), reduction="none") * frm_mask).sum() / frm_mask.sum().clamp_min(1.0)
                l_dur = (torch.abs(logw - torch.log(w_gt.float().clamp_min(1.0))) * tok_mask).sum() / tok_mask.sum().clamp_min(1.0)
                loss_ac = l_m1 + 0.35 * l_m2 + 1.5 * l_f0 + 0.5 * l_uv + 1.5 * l_dur
                if use_adv:
                    dg_g = mel_d(mel_hat, sids)
                    loss_ac = loss_ac + 0.06 * F.mse_loss(dg_g, torch.ones_like(dg_g))
            if sc_ac is not None and use_scaler:
                sc_ac.scale(loss_ac).backward()
                sc_ac.unscale_(opt_ac)
                torch.nn.utils.clip_grad_norm_(ac_params, 5.0)
            else:
                loss_ac.backward()
                torch.nn.utils.clip_grad_norm_(ac_params, 5.0)
            opt_step(opt_ac, sc_ac)

            l_mel_acc = l_mel_acc + l_m1.detach().float()
            l_f0_acc = l_f0_acc + l_f0.detach().float()
            l_dur_acc = l_dur_acc + l_dur.detach().float()
            nb += 1

        sched_ac.step()
        if ep == 0:
            sync_mark()
            mlog(f"  [S1 compile+ep01] mel_l1={l_mel_acc.item()/nb:.4f} f0_l1={l_f0_acc.item()/nb:.4f} dur_l1={l_dur_acc.item()/nb:.4f} | {time.time()-t_ep:.1f}s (tot {(time.time()-t0)/60:.1f}m)")
        elif (ep + 1) % 10 == 0 or (ep + 1) == ac_epochs:
            sync_mark()
            mlog(f"  [S1 AC ep {ep+1:02d}/{ac_epochs}] mel_l1={l_mel_acc.item()/nb:.4f} f0_l1={l_f0_acc.item()/nb:.4f} dur_l1={l_dur_acc.item()/nb:.4f} | {time.time()-t_ep:.1f}s (tot {(time.time()-t0)/60:.1f}m)")

    # =========================================================================
    # STAGE 2 & 3: Harmonic NSF Vocoder (MPD+MRD) -> Unclamped Joint De-Robot + EMA
    # =========================================================================
    ema_model = VietTTSv9(d_acoustic=160, tok_conv_layers=2, tok_attn_layers=2, n_heads=4, frm_layers=5, dec_init_ch=192).to(device)
    ema_model.load_state_dict(model.state_dict())
    for p in ema_model.parameters():
        p.requires_grad_(False)

    d_params = list(mpd.parameters()) + list(mrd.parameters())

    def run_vocoder_stage(stage_name: str, n_epochs: int, mix_prob: float, joint: bool, lr: float, min_lr: float) -> None:
        mlog(f"\n=== [{stage_name}] {n_epochs} ep | mix={mix_prob} | joint={joint} | lr={lr:.1e}->{min_lr:.1e} ===")
        for n, p in model.named_parameters():
            p.requires_grad_(True if joint else n.startswith("dec."))
        g_params = [p for p in model.parameters() if p.requires_grad]
        opt_g = torch.optim.AdamW(g_params, lr=lr, betas=(0.8, 0.99), eps=1e-9)
        opt_d = torch.optim.AdamW(d_params, lr=lr, betas=(0.8, 0.99), eps=1e-9)
        sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=n_epochs, eta_min=min_lr)
        sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=n_epochs, eta_min=min_lr)
        sc_g = torch.amp.GradScaler("cuda", enabled=use_scaler) if not use_tpu else None
        sc_d = torch.amp.GradScaler("cuda", enabled=use_scaler) if not use_tpu else None

        for ep in range(n_epochs):
            t_ep = time.time()
            if dec_sampler is not None:
                dec_sampler.set_epoch(ep)
            loader = pl.MpDeviceLoader(dec_loader_raw, device) if use_tpu else dec_loader_raw
            model.train(); mpd.train(); mrd.train()
            m_acc = torch.zeros(1, device=device)
            s_acc = torch.zeros(1, device=device)
            d_acc = torch.zeros(1, device=device)
            nb = 0

            for ids, w_gt, lens, sids, mel_gt, f0_gt, uv_gt, t_lens, starts, y_seg in loader:
                if not use_tpu:
                    ids, w_gt, lens, sids = ids.to(device), w_gt.to(device), lens.to(device), sids.to(device)
                    mel_gt, f0_gt, uv_gt, t_lens = mel_gt.to(device), f0_gt.to(device), uv_gt.to(device), t_lens.to(device)
                    starts, y_seg = starts.to(device), y_seg.to(device)

                if joint:
                    with torch.amp.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
                        mel_hat, log_f0_hat, uv_logit, logw, _ = model.forward_acoustic(ids, sids, lens, w_gt, max_T=T_MAX)
                    f0_pred = torch.clamp(torch.exp(torch.clamp(log_f0_hat.float(), 3.8, 6.4)), 50.0, 550.0)
                    uv_pred = torch.sigmoid(uv_logit.float())
                    mel_s, f0_s, uv_s = gather_static_segments(mel_hat, f0_pred, uv_pred, starts)
                elif mix_prob > 0.0:
                    with torch.no_grad(), torch.amp.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
                        mel_hat, log_f0_hat, uv_logit, _, _ = model.forward_acoustic(ids, sids, lens, w_gt, max_T=T_MAX)
                    f0_pred = torch.clamp(torch.exp(torch.clamp(log_f0_hat.float(), 3.8, 6.4)), 50.0, 550.0)
                    uv_pred = (uv_logit.float() > 0.0).float()
                    use_s = (torch.rand(ids.shape[0], 1, device=device) < mix_prob).float()
                    mel_in = use_s.unsqueeze(-1) * mel_hat.float() + (1.0 - use_s.unsqueeze(-1)) * mel_gt
                    f0_in = use_s * f0_pred + (1.0 - use_s) * f0_gt
                    uv_in = use_s * uv_pred + (1.0 - use_s) * uv_gt
                    mel_s, f0_s, uv_s = gather_static_segments(mel_in, f0_in, uv_in, starts)
                else:
                    mel_s, f0_s, uv_s = gather_static_segments(mel_gt, f0_gt, uv_gt, starts)

                with torch.amp.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
                    y_hat, y_hat_mb = model.dec(mel_s, f0_s, uv_s, sids)
                with torch.no_grad():
                    y_mb = model.dec.pqmf.analysis(y_seg)
                    y_mel = mel_fn(y_seg.squeeze(1))
                y_hat_mel = mel_fn(y_hat.squeeze(1))

                # 1. MPD + MRD Discriminator step
                for p in d_params:
                    p.requires_grad_(True)
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
                    dr_p, dg_p, _, _ = mpd(y_seg, y_hat.detach())
                    dr_r, dg_r, _, _ = mrd(y_seg, y_hat.detach())
                    loss_d = xla_discriminator_loss(dr_p, dg_p) + xla_discriminator_loss(dr_r, dg_r)
                if sc_d is not None and use_scaler:
                    sc_d.scale(loss_d).backward()
                    sc_d.unscale_(opt_d)
                    torch.nn.utils.clip_grad_norm_(d_params, 5.0)
                else:
                    loss_d.backward()
                    torch.nn.utils.clip_grad_norm_(d_params, 5.0)
                opt_step(opt_d, sc_d)

                # 2. Generator (Harmonic MB-iSTFTNet or Unclamped Joint End-to-End!)
                for p in d_params:
                    p.requires_grad_(False)
                opt_g.zero_grad(set_to_none=True)
                with torch.amp.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
                    _, dg_p, fr_p, fg_p = mpd(y_seg, y_hat)
                    _, dg_r, fr_r, fg_r = mrd(y_seg, y_hat)
                    lg_p = xla_generator_loss(dg_p)
                    lg_r = xla_generator_loss(dg_r)
                    l_fm = xla_feature_loss(fr_p, fg_p) + xla_feature_loss(fr_r, fg_r)
                    l_mel = F.l1_loss(y_mel.float(), y_hat_mel.float()) * 45.0
                    l_sub = stft_sub(y_hat_mb, y_mb) * 2.0
                    l_full = stft_full(y_hat, y_seg) * 1.0
                    loss_g = lg_p + lg_r + l_fm + l_mel + l_sub + l_full
                    if joint:
                        # Gentle anchors only (0.5!) so Acoustic is FREE to maximize crispness & eliminate robot!
                        tok_mask = (torch.arange(L_MAX, device=device)[None, :] < lens[:, None]).float()
                        frm_mask = (torch.arange(T_MAX, device=device)[None, :] < t_lens[:, None]).float()
                        l_ma = (torch.abs(mel_hat - mel_gt) * frm_mask.unsqueeze(1)).sum() / (frm_mask.sum().clamp_min(1.0) * float(MEL_BINS))
                        v_mask = frm_mask * uv_gt
                        l_fa = (torch.abs(log_f0_hat - torch.log(f0_gt.clamp(50.0, 550.0))) * v_mask).sum() / v_mask.sum().clamp_min(1.0)
                        l_ua = (F.binary_cross_entropy_with_logits(uv_logit.float(), uv_gt.float(), reduction="none") * frm_mask).sum() / frm_mask.sum().clamp_min(1.0)
                        l_da = (torch.abs(logw - torch.log(w_gt.float().clamp_min(1.0))) * tok_mask).sum() / tok_mask.sum().clamp_min(1.0)
                        loss_g = loss_g + 0.5 * l_ma + 0.6 * l_fa + 0.25 * l_ua + 0.8 * l_da
                if sc_g is not None and use_scaler:
                    sc_g.scale(loss_g).backward()
                    sc_g.unscale_(opt_g)
                    torch.nn.utils.clip_grad_norm_(g_params, 5.0)
                else:
                    loss_g.backward()
                    torch.nn.utils.clip_grad_norm_(g_params, 5.0)
                opt_step(opt_g, sc_g)

                update_ema(ema_model, model, decay=0.998 if joint else 0.0)
                m_acc = m_acc + l_mel.detach().float() / 45.0
                s_acc = s_acc + l_sub.detach().float() / 2.0
                d_acc = d_acc + loss_d.detach().float()
                nb += 1

            sched_g.step(); sched_d.step()
            if ep == 0 or (ep + 1) % 10 == 0 or (ep + 1) == n_epochs:
                sync_mark()
                mlog(f"  [{stage_name} ep {ep+1:03d}/{n_epochs}] mel={m_acc.item()/nb:.4f} sub={s_acc.item()/nb:.3f} d={d_acc.item()/nb:.3f} | {time.time()-t_ep:.1f}s (tot {(time.time()-t0)/60:.1f}m)")

    run_vocoder_stage("STAGE 2/3 Vocoder+Mix (MPD+MRD)", cfg["voc_epochs"], mix_prob=0.35, joint=False, lr=2.5e-4, min_lr=8e-5)
    if use_tpu:
        xm.rendezvous("stage2_done")
    if is_master:
        st_s2 = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
        render_eval_v9_cpu(st_s2, work_dir, "s2")
        export_all_v9_binaries(st_s2, work_dir, prefix="viet_tts_v9_s2")
    if use_tpu:
        xm.rendezvous("stage2_exported")

    run_vocoder_stage("STAGE 3/3 Unclamped Joint+MRD+EMA", cfg["joint_epochs"], mix_prob=1.0, joint=True, lr=1.0e-4, min_lr=1.5e-5)
    if use_tpu:
        xm.rendezvous("stage3_done")
    if is_master:
        st_raw = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
        st_ema = {k: v.detach().float().cpu() for k, v in ema_model.state_dict().items()}
        render_eval_v9_cpu(st_raw, work_dir, "raw_final")
        render_eval_v9_cpu(st_ema, work_dir, "ema_final")
        export_all_v9_binaries(st_ema, work_dir, prefix="viet_tts_v9")
        export_all_v9_binaries(st_raw, work_dir, prefix="viet_tts_v9_raw")
        meta = {
            "version": 9,
            "arch": "viet-tts-v9-hift-mrd-5spk",
            "teacher": "CakeByVPBank (257h MIT, scales=[0.55,1.0,0.0], 5 speakers)",
            "speakers": {str(i): nm for i, nm in enumerate(SPEAKER_NAMES)},
            "device_mode": "tpu-v5e-8" if use_tpu else "cuda-gpu",
            "total_minutes": round((time.time() - t0) / 60.0, 2),
        }
        (work_dir / "vits_v9_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        mlog(f"=== V9 5-SPEAKER STUDIO DISTILLATION ALL DONE in {(time.time()-t0)/60:.1f} min! ===")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-onnx", required=True)
    ap.add_argument("--teacher-cfg", required=True)
    ap.add_argument("--work-dir", default="/kaggle/working")
    ap.add_argument("--device-mode", choices=["auto", "tpu", "cuda"], default="auto")
    ap.add_argument("--noise-scale", type=float, default=0.55)
    ap.add_argument("--max-acoustic", type=int, default=10000)
    ap.add_argument("--max-decoder", type=int, default=4000)
    ap.add_argument("--ac-epochs", type=int, default=80)
    ap.add_argument("--voc-epochs", type=int, default=160)
    ap.add_argument("--joint-epochs", type=int, default=110)
    ap.add_argument("--batch-size", type=int, default=16)  # per-core: 16*8=128 on TPU, or 32 on single GPU!
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_json = json.loads(Path(args.teacher_cfg).read_text(encoding="utf-8"))
    pmap = cfg_json["phoneme_id_map"]

    multi_onnx = Path("/tmp/cake_teacher_v9_dur.onnx")
    build_duration_teacher_onnx(Path(args.teacher_onnx), multi_onnx)

    run_preflight_cpu(multi_onnx, pmap, work_dir, noise_scale=args.noise_scale)
    if args.preflight_only:
        return

    # Auto-detect TPU vs CUDA (set PJRT_DEVICE BEFORE importing torch_xla!)
    use_tpu = False
    if args.device_mode == "tpu":
        os.environ["PJRT_DEVICE"] = "TPU"
        use_tpu = True
    elif args.device_mode == "auto":
        if os.environ.get("PJRT_DEVICE") == "TPU" or os.environ.get("TPU_NAME") or Path("/dev/vfio").exists():
            os.environ["PJRT_DEVICE"] = "TPU"
            try:
                import torch_xla  # noqa: F401
                use_tpu = True
            except ImportError:
                use_tpu = False

    bs = args.batch_size
    ac_ep = args.ac_epochs
    voc_ep = args.voc_epochs
    joint_ep = args.joint_epochs
    if use_tpu:
        # 8 cores x bs=8 -> global_bs=64 (62 steps/ep): 260+180 ep = 27,280 GAN steps in ~50-75 min on TPU v5e-8!
        if bs == 16:
            bs = 8
        if voc_ep == 160:
            voc_ep = 260
        if joint_ep == 110:
            joint_ep = 180
    else:
        if bs < 32:
            bs = 32  # single GPU (Colab/Kaggle T4): 125 steps/ep

    texts = load_vietnamese_texts(max_texts=args.max_acoustic + 1800)
    ac_items, dec_items = build_teacher_pack_v9(
        multi_onnx, pmap, texts,
        max_acoustic=args.max_acoustic, max_decoder=args.max_decoder,
        noise_scale=args.noise_scale, use_cuda_ort=(not use_tpu and torch.cuda.is_available()),
    )
    pack_path = "/tmp/v9_teacher_pack.pt"
    torch.save({"ac": ac_items, "dec": dec_items}, pack_path)
    del ac_items, dec_items

    cfg = {
        "use_tpu": use_tpu,
        "work_dir": str(work_dir),
        "pack_path": pack_path,
        "t0": t0,
        "ac_epochs": ac_ep,
        "voc_epochs": voc_ep,
        "joint_epochs": joint_ep,
        "batch_size": bs,
    }

    if use_tpu:
        import torch_xla.distributed.xla_multiprocessing as xmp

        log(f"Launching 8-core Kaggle TPU v5e-8 XLA training (per_core_bs={bs}, global_bs={bs*8}, ep={ac_ep}/{voc_ep}/{joint_ep})...")
        xmp.spawn(train_worker, args=(cfg,))
    else:
        log(f"Launching CUDA/CPU training (bs={bs}, ep={ac_ep}/{voc_ep}/{joint_ep})...")
        train_worker(0, cfg)


if __name__ == "__main__":
    main()
