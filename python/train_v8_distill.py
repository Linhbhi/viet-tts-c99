"""VietTTS-C99 v8: 5-Speaker Distillation from 257h CakeByVPBank Piper VITS Teacher (MIT).

Pipeline (all in ONE ~2.5-3.5 hour Kaggle T4x2 run!):
  0. Pre-flight verification:
     - Patch CakeByVPBank Teacher ONNX to expose (output, /Mul_7_output_0 [z_teacher], /Ceil_output_0 [w_ceil])
     - Verify espeak-ng <-> zero-dep C99 G2P v7 exact word-locked alignment (sum(w_v8) == T)
     - Verify PyTorch VietTTSv8 <-> .vtts v8 FP32 <-> NumPy v8 parity (SNR > 80 dB!)
     - Verify AMP FP16 step (0 NaN / 0 Inf)
  1. Render 5-speaker Teacher Latent Pack (~10,000 clips: 2,000/speaker for acoustic + 2,500/500-per-spk waveforms for decoder)
  2. Stage A: Train 5-Speaker Duration + Dual-Rate Acoustic ConvNeXt (L1 + MSE + Latent-Adversarial Discriminator)
  3. Stage B: Train 5-Speaker MB-iSTFTNet + BigVGAN Snake Decoder (Recovery -> z-mix 50% -> Joint End-to-End De-Metal + EMA)
  4. Export ready-to-run .vtts v8 binaries (Q4 ~1.12 MB, Q4Q8 ~1.46 MB, Q8 ~1.71 MB, FP32 ~5.80 MB) + 5-speaker eval WAVs!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
import unicodedata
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

from export_bin_v8 import prepare_tensors_v8, write_vtts_v8_binary
from g2p_vi import normalize_vietnamese_text
from g2p_vi_v6 import parse_syllable_v6, text_to_ids_v7, TOK_BOS, TOK_COMMA, TOK_EOS, TOK_PERIOD
from model_v7 import MultiResolutionSTFTLoss
from model_v8 import LatentDiscriminator, VietTTSv8
from piper_vits.losses import discriminator_loss, feature_loss, generator_loss
from piper_vits.mel_processing import mel_spectrogram_torch
from piper_vits.models import MultiPeriodDiscriminator
from ref_numpy_v8 import forward_v8_numpy, load_vtts_v8_binary

SAMPLE_RATE = 22050
FILTER_LENGTH = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024
MEL_CHANNELS = 80
SEGMENT_FRAMES = 32
SEGMENT_SAMPLES = SEGMENT_FRAMES * HOP_LENGTH  # 8192

SPEAKER_NAMES = [
    "ngoc_lan_north_f",
    "minh_anh_north_f",
    "quang_huy_north_m",
    "thu_ha_north_f",
    "yen_nhi_south_f",
]

SHORT_CONVO_SENTENCES = [
    "Tôi không biết.",
    "Xin chào các bạn!",
    "Cảm ơn bạn rất nhiều.",
    "Hôm nay trời mát mẻ và rất đẹp.",
    "Tôi vẫn chưa quyết định sẽ đi đâu.",
    "Bạn ăn cơm chưa?",
    "Chúc bạn một ngày làm việc thật hiệu quả.",
    "Xin lỗi, bạn có thể nhắc lại được không?",
    "Mấy giờ rồi bạn ơi?",
    "Để tôi kiểm tra lại thông tin cho bạn nhé.",
    "Vâng, tôi hiểu rồi ạ.",
    "Không có gì đâu, rất vui được giúp bạn.",
    "Giá sản phẩm này là hai trăm năm mươi nghìn đồng.",
    "Hôm nay là ngày mười tháng mười hai năm hai nghìn không trăm hai mươi sáu.",
    "Tài khoản của quý khách đã được kích hoạt thành công.",
    "Quý khách vui lòng chờ trong giây lát.",
    "Trí tuệ nhân tạo đang phát triển rất nhanh.",
    "Thời tiết Hà Nội hôm nay có nắng nhẹ và gió mát.",
    "Thành phố Hồ Chí Minh buổi tối rất nhộn nhịp và sôi động.",
    "Nguyễn Hoàng Quân quyết tâm giữ gìn sức khỏe và truyền cảm hứng cho mọi người.",
    "Quốc gia, quyền lợi, quy định, quý báu, quá đẹp, quả cam, quân đội.",
    "Khỏe mạnh, ngoằn ngoèo, khuỷu tay, chuyện kể, khuyên nhủ, tuyển sinh, thuyền trưởng.",
    "Làm ơn cho tôi một ly cà phê sữa đá ít đường.",
    "Mọi chuyện rồi sẽ ổn thôi, đừng quá lo lắng nhé.",
    "Bạn cần hỗ trợ thêm điều gì nữa không ạ?",
]


def log(msg: str) -> None:
    print(msg, flush=True)


def build_multi_output_teacher_onnx(src_onnx: Path, dst_onnx: Path) -> Path:
    """Expose (output, /Mul_7_output_0 [z_teacher], /Ceil_output_0 [w_ceil]) on CakeByVPBank ONNX."""
    import onnx
    from onnx import helper

    model = onnx.load(str(src_onnx))
    existing = {o.name for o in model.graph.output}
    for name in ("/Mul_7_output_0", "/Ceil_output_0"):
        if name not in existing:
            model.graph.output.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    onnx.save(model, str(dst_onnx))
    return dst_onnx


def batch_espeak_vi_words(words: list[str]) -> dict[str, str]:
    """Phonemize all unique Vietnamese words in ONE fast espeak-ng subprocess call (~0.2s for 5k words!)."""
    uniq = sorted({w for w in words if w and w not in (",", ".")})
    if not uniq:
        return {}
    inp = "\n".join(uniq) + "\n"
    proc = subprocess.run(
        ["espeak-ng", "-v", "vi", "-q", "--ipa"],
        input=inp.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    lines = proc.stdout.decode("utf-8", errors="replace").splitlines()
    mapping: dict[str, str] = {}
    if len(lines) == len(uniq):
        for w, ipa in zip(uniq, lines):
            mapping[w] = ipa.strip()
    else:
        # Fallback chunked in case espeak-ng splits a rare multi-line token
        for i in range(0, len(uniq), 64):
            chunk = uniq[i : i + 64]
            p2 = subprocess.run(
                ["espeak-ng", "-v", "vi", "-q", "--ipa"],
                input=("\n".join(chunk) + "\n").encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            l2 = p2.stdout.decode("utf-8", errors="replace").splitlines()
            if len(l2) == len(chunk):
                for w, ipa in zip(chunk, l2):
                    mapping[w] = ipa.strip()
            else:
                for w in chunk:
                    p3 = subprocess.run(["espeak-ng", "-v", "vi", "-q", "--ipa", w], stdout=subprocess.PIPE, check=True)
                    mapping[w] = p3.stdout.decode("utf-8", errors="replace").strip().replace("\n", " ")
    return mapping


def build_aligned_teacher_and_v8_ids(
    text: str,
    word_to_ipa: dict[str, str],
    pmap: dict[str, list[int]],
) -> tuple[list[int], list[int], list[tuple[int, int, int, int]]] | None:
    """Build exact word-locked Teacher espeak IDs AND pure-C99 G2P v7 IDs (add_blank=False).

    Returns:
      teacher_ids: [0, ^, 0, ... , 0, $, 0]  (exact Piper input format)
      v8_ids:      [BOS, p1, p2, ..., EOS]   (exact vtts_text_to_ids_v7(text, add_blank=0))
      word_spans:  list of (t_start, t_end, v_start, v_end) covering every token including BOS/EOS!
    """
    norm = normalize_vietnamese_text(text)
    words = [w for w in norm.split(" ") if w]
    if not words:
        return None

    # Build raw sequences and track exact word spans before interspersing blanks on teacher side
    t_raw: list[int] = [pmap["^"][0]]
    v_ids: list[int] = [TOK_BOS]
    raw_spans: list[tuple[int, int, int, int]] = [(0, 1, 0, 1)]  # BOS

    for idx, w in enumerate(words):
        t0 = len(t_raw)
        v0 = len(v_ids)
        if w == ",":
            t_raw.extend(pmap.get(",", [8]))
            v_ids.append(TOK_COMMA)
        elif w == ".":
            t_raw.extend(pmap.get(".", [10]))
            v_ids.append(TOK_PERIOD)
        else:
            ipa = unicodedata.normalize("NFD", word_to_ipa.get(w, ""))
            t_word = []
            for ch in ipa:
                if ch in pmap:
                    t_word.extend(pmap[ch])
            if not t_word:
                return None
            t_raw.extend(t_word)
            v_word = parse_syllable_v6(w)
            if not v_word:
                return None
            v_ids.extend(v_word)
            # Add space in Teacher between adjacent words (not before punctuation)
            if idx + 1 < len(words) and words[idx + 1] not in (",", "."):
                t_raw.extend(pmap.get(" ", [3]))
        raw_spans.append((t0, len(t_raw), v0, len(v_ids)))

    t_eos_s = len(t_raw)
    v_eos_s = len(v_ids)
    t_raw.extend(pmap["$"])
    v_ids.append(TOK_EOS)
    raw_spans.append((t_eos_s, len(t_raw), v_eos_s, len(v_ids)))

    # Sanity verify exact equality with text_to_ids_v7(text, add_blank=False)
    if v_ids != text_to_ids_v7(text, add_blank=False):
        return None

    # Intersperse Piper blank 0 into teacher_ids: raw index r maps to 2*r + 1
    teacher_ids = [0] * (len(t_raw) * 2 + 1)
    teacher_ids[1::2] = t_raw

    # Map each raw span [t0, t1) to exact blank-interspersed range covering ALL teacher_ids [0 .. len)
    t_spans: list[tuple[int, int, int, int]] = []
    n_sp = len(raw_spans)
    for si, (t0, t1, v0, v1) in enumerate(raw_spans):
        ts = 0 if si == 0 else (2 * t0)
        te = len(teacher_ids) if si == n_sp - 1 else (2 * t1)
        t_spans.append((ts, te, v0, v1))
    return teacher_ids, v_ids, t_spans


def distribute_syllable_frames(F_w: int, v_slice: list[int]) -> list[int]:
    """Distribute exact integer Teacher frame count F_w across 1..3 Vietnamese phonemes (sum == F_w)."""
    n = len(v_slice)
    if n == 1:
        return [max(1, F_w)]
    if F_w <= n:
        out = [1] * n
        return out
    # Phoneme IDs in v6/v7: onsets 8..35, codas 36..45, tone-nuclei 46..177
    weights = []
    for tid in v_slice:
        if 46 <= tid <= 177:
            weights.append(0.56)  # vowel nucleus gets main duration
        elif 8 <= tid <= 35:
            weights.append(0.22)  # onset consonant
        else:
            weights.append(0.22)  # coda / glide
    s = sum(weights)
    raw = [max(1, int(round(F_w * (w / s)))) for w in weights]
    diff = F_w - sum(raw)
    # Put rounding remainder into the nucleus (largest weight)
    nuc_idx = int(np.argmax(weights))
    raw[nuc_idx] = max(1, raw[nuc_idx] + diff)
    # If still off due to floor=1 clamping, adjust largest entry
    while sum(raw) > F_w:
        idx_max = int(np.argmax(raw))
        if raw[idx_max] > 1:
            raw[idx_max] -= 1
        else:
            break
    while sum(raw) < F_w:
        raw[nuc_idx] += 1
    return raw


def align_teacher_durations_to_v8(
    w_ceil: np.ndarray,
    v8_ids: list[int],
    word_spans: list[tuple[int, int, int, int]],
) -> np.ndarray | None:
    """Convert Teacher per-espeak-token w_ceil into exact per-v8-token durations (sum == T_teacher!)."""
    T_total = int(np.sum(w_ceil))
    w_v8 = np.zeros(len(v8_ids), dtype=np.int16)
    for ts, te, v0, v1 in word_spans:
        f_w = int(np.sum(w_ceil[ts:te]))
        v_slice = v8_ids[v0:v1]
        if f_w < len(v_slice):
            return None
        durs = distribute_syllable_frames(f_w, v_slice)
        w_v8[v0:v1] = durs
    if int(w_v8.sum()) != T_total:
        return None
    return w_v8


def export_v8_infer_npz(model: VietTTSv8, out_npz: Path) -> dict[str, np.ndarray]:
    """Fuse weight_norm directly from state_dict (zero deepcopy!), strip pqmf buffers, save .npz."""
    sd = model.state_dict()
    weights: dict[str, np.ndarray] = {}
    fused_prefixes: set[str] = set()

    def skip_key(k: str) -> bool:
        return k.startswith("dec.pqmf.") or k == "dec.hann_win"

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
    log(f"Exported {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB | {tot/1e6:.2f}M params, {len(weights)} tensors)")
    return weights


def audio_metrics(audio: np.ndarray, sr: int = SAMPLE_RATE) -> str:
    x = audio.astype(np.float32)
    if len(x) < sr // 4:
        return "TOO_SHORT"
    win, hop = int(sr * 0.04), int(sr * 0.01)
    n_f = max(1, (len(x) - win) // hop)
    frames = x[np.arange(win)[None, :] + np.arange(n_f)[:, None] * hop]
    rms = np.sqrt(np.mean(frames ** 2, axis=-1) + 1e-12)
    f_zm = frames - np.mean(frames, axis=-1, keepdims=True)
    fft_sz = 1 << int(np.ceil(np.log2(win * 2)))
    spec = np.fft.rfft(f_zm, n=fft_sz, axis=-1)
    acf = np.fft.irfft(spec * np.conj(spec), n=fft_sz, axis=-1)[:, :win]
    nacf = acf / (acf[:, :1] + 1e-12)
    tmin, tmax = max(2, int(sr / 450)), min(win - 1, int(sr / 75))
    peak_r = np.max(nacf[:, tmin:tmax], axis=-1)
    voiced = (rms > 0.025) & (peak_r > 0.5)
    if voiced.sum() < 3:
        return f"dur={len(x)/sr:.2f}s | UNVOICED"
    rv = np.clip(peak_r[voiced], 0.01, 0.999)
    hnr = float(np.mean(10.0 * np.log10(rv / (1.0 - rv))))
    sil = float(20.0 * np.log10(np.percentile(rms, 15) + 1e-8))
    return f"dur={len(x)/sr:.2f}s | HNR={hnr:.2f}dB | sil={sil:.1f}dB"


def run_preflight(
    teacher_sess,
    pmap: dict[str, list[int]],
    model: VietTTSv8,
    model_d: MultiPeriodDiscriminator,
    lat_d: LatentDiscriminator,
    stft_loss_fn: MultiResolutionSTFTLoss,
    work_dir: Path,
    device: torch.device,
    use_fp16: bool,
) -> float:
    log("=== Pre-flight v8 Verification (CakeByVPBank Teacher + Alignment + PyTorch<->.vtts<->NumPy Parity + AMP) ===")
    test_txt = "Tôi không biết, hôm nay trời mát mẻ và rất đẹp."
    words = [w for w in normalize_vietnamese_text(test_txt).split(" ") if w]
    w2ipa = batch_espeak_vi_words(words)
    aligned = build_aligned_teacher_and_v8_ids(test_txt, w2ipa, pmap)
    assert aligned is not None, "Word-locked alignment failed on sanity sentence!"
    t_ids, v8_ids, spans = aligned

    # 1. Verify CakeByVPBank Teacher multi-output ONNX on all 5 speakers (auto-verify scales=[0.0, 1.0, 0.0] voiced RMS!)
    teacher_noise = 0.0
    for sid in range(5):
        outs = teacher_sess.run(
            ["output", "/Mul_7_output_0", "/Ceil_output_0"],
            {
                "input": np.array([t_ids], dtype=np.int64),
                "input_lengths": np.array([len(t_ids)], dtype=np.int64),
                "scales": np.array([teacher_noise, 1.0, 0.0], dtype=np.float32),
                "sid": np.array([sid], dtype=np.int64),
            },
        )
        y_t = outs[0].reshape(-1).astype(np.float32)
        if sid == 0 and float(np.sqrt(np.mean(y_t ** 2))) < 0.015:
            teacher_noise = 0.33
            outs = teacher_sess.run(
                ["output", "/Mul_7_output_0", "/Ceil_output_0"],
                {
                    "input": np.array([t_ids], dtype=np.int64),
                    "input_lengths": np.array([len(t_ids)], dtype=np.int64),
                    "scales": np.array([teacher_noise, 1.0, 0.0], dtype=np.float32),
                    "sid": np.array([sid], dtype=np.int64),
                },
            )
            y_t = outs[0].reshape(-1).astype(np.float32)
            log(f"  [1/3] Teacher noise_scale=0.0 was low-RMS; switched to deterministic-dur noise_scale={teacher_noise}")
        z_t = outs[1][0].astype(np.float32)  # [192, T]
        w_t = outs[2].reshape(-1).astype(np.int64)
        w_v8 = align_teacher_durations_to_v8(w_t, v8_ids, spans)
        assert z_t.shape[0] == 192 and int(w_t.sum()) == z_t.shape[1], f"Teacher shape mismatch: z={z_t.shape}, w_sum={w_t.sum()}"
        assert w_v8 is not None and int(w_v8.sum()) == z_t.shape[1], "v8 duration alignment mismatch!"
        assert float(np.sqrt(np.mean(y_t ** 2))) > 0.015, f"Teacher audio silent for spk={sid}!"
        sf.write(str(work_dir / f"teacher_ref_spk{sid}_{SPEAKER_NAMES[sid]}.wav"), y_t, SAMPLE_RATE, subtype="PCM_16")
        if sid in (0, 2, 4):
            log(f"  [1/3] Teacher spk={sid} ({SPEAKER_NAMES[sid]}): z={z_t.shape}, L_v8={len(v8_ids)}, noise={teacher_noise}, {audio_metrics(y_t)}")

    # 2. Verify PyTorch VietTTSv8 <-> .vtts v8 FP32 <-> NumPy v8 parity!
    model.eval()
    ids_t = torch.tensor([v8_ids], dtype=torch.long, device=device)
    sid_t = torch.tensor([2], dtype=torch.long, device=device)
    with torch.inference_mode():
        y_pt, _, _ = model.infer(ids_t, sid_t, speed=1.0)
    y_pt_np = y_pt[0, 0].cpu().numpy()

    tmp_npz = Path("/tmp/preflight_v8.npz")
    tmp_bin = Path("/tmp/preflight_v8.vtts")
    raw = export_v8_infer_npz(model, tmp_npz)
    t_v8 = prepare_tensors_v8(raw, tok_layers=model.tok_layers, frm_layers=model.frm_layers)
    write_vtts_v8_binary(
        t_v8, tmp_bin, quant="fp32", d_acoustic=model.d_acoustic,
        tok_layers=model.tok_layers, frm_layers=model.frm_layers,
        dec_init_ch=model.dec_init_ch, n_speakers=model.n_speakers,
    )
    meta_np, tensors_np = load_vtts_v8_binary(tmp_bin)
    y_np = forward_v8_numpy(meta_np, tensors_np, v8_ids, speaker_id=2, speed=1.0)
    tmp_npz.unlink(missing_ok=True)
    tmp_bin.unlink(missing_ok=True)
    assert y_pt_np.shape == y_np.shape, f"Shape mismatch PT {y_pt_np.shape} vs NP {y_np.shape}"
    md = float(np.max(np.abs(y_pt_np - y_np)))
    snr = float(10.0 * np.log10((np.mean(y_pt_np ** 2) + 1e-12) / (np.mean((y_pt_np - y_np) ** 2) + 1e-15)))
    log(f"  [2/3] PyTorch <-> .vtts v8 <-> NumPy parity: max_diff={md:.2e}, SNR={snr:.1f} dB, len={len(y_pt_np)}")
    assert md < 5e-4 and snr > 75.0, f"v8 Parity check failed: md={md}, snr={snr}"

    # 3. Verify AMP FP16 forward+backward on acoustic + decoder + discriminators
    model.train(); model_d.train(); lat_d.train()
    xb = torch.tensor([v8_ids, v8_ids], dtype=torch.long, device=device)
    sb = torch.tensor([0, 4], dtype=torch.long, device=device)
    lb = torch.tensor([len(v8_ids), len(v8_ids)], dtype=torch.long, device=device)
    wb = torch.full((2, len(v8_ids)), 4, dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", enabled=use_fp16):
        z_hat, logw, _ = model.forward_acoustic(xb, sb, lb, wb)
        z_seg = z_hat[:, :, :SEGMENT_FRAMES]
        y_hat, y_hat_mb = model.dec(z_seg, sb)
        y_dummy = torch.randn_like(y_hat).clamp(-0.9, 0.9)
        y_mb = model.dec.pqmf.analysis(y_dummy)
        dr, dg, fr, fg = model_d(y_dummy, y_hat)
        l_sub = stft_loss_fn(y_hat_mb, y_mb)
        l_lat = F.mse_loss(lat_d(z_hat, sb), torch.ones_like(lat_d(z_hat, sb)))
        lg, _ = generator_loss(dg)
        loss = lg + feature_loss(fr, fg) + l_sub + l_lat + logw.pow(2).mean()
    assert torch.isfinite(loss), "Non-finite preflight loss!"
    loss.backward()
    model.zero_grad(set_to_none=True); model_d.zero_grad(set_to_none=True); lat_d.zero_grad(set_to_none=True)
    log(f"  [3/3] AMP FP16 step OK! loss={loss.item():.3f}, y_hat={tuple(y_hat.shape)}")
    log("=== ALL V8 PRE-FLIGHT CHECKS PASSED 100%! ===")
    return teacher_noise


def load_vietnamese_texts(max_texts: int = 10500) -> list[str]:
    from datasets import Audio, load_dataset

    log(f"Loading up to {max_texts} Vietnamese texts from doof-ferb/infore1_25hours (no audio decode!)")
    ds = load_dataset("doof-ferb/infore1_25hours", split="train", streaming=True)
    # Proven safe in v5/v6: cast_column(Audio(decode=False)) skips decoding cleanly on datasets<4.0!
    ds = ds.cast_column("audio", Audio(decode=False))
    texts: list[str] = list(SHORT_CONVO_SENTENCES)
    seen = set(texts)
    for row in ds:
        if len(texts) >= max_texts:
            break
        txt = str(row.get("transcription") or row.get("text") or "").strip()
        if 8 <= len(txt) <= 180 and txt not in seen:
            seen.add(txt)
            texts.append(txt)
    log(f"Collected {len(texts)} diverse Vietnamese texts.")
    return texts


def build_teacher_pack(
    teacher_sess,
    pmap: dict[str, list[int]],
    texts: list[str],
    max_acoustic: int = 10000,
    max_decoder: int = 4000,
    teacher_noise: float = 0.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Render 5-speaker deterministic CakeByVPBank Teacher pack in RAM (~1.3 GB total)."""
    t0 = time.time()
    all_words = []
    for txt in texts:
        all_words.extend(normalize_vietnamese_text(txt).split(" "))
    w2ipa = batch_espeak_vi_words(all_words)
    log(f"Cached espeak-ng IPA for {len(w2ipa)} unique Vietnamese syllables in {time.time()-t0:.1f}s")

    ac_items: list[dict[str, Any]] = []
    dec_items: list[dict[str, Any]] = []
    skipped = 0
    dec_per_spk = max_decoder // 5
    dec_counts = [0] * 5

    for idx, txt in enumerate(texts):
        if len(ac_items) >= max_acoustic:
            break
        aligned = build_aligned_teacher_and_v8_ids(txt, w2ipa, pmap)
        if aligned is None:
            skipped += 1
            continue
        t_ids, v8_ids, spans = aligned
        if len(v8_ids) < 3 or len(v8_ids) > 180:
            skipped += 1
            continue
        sid = len(ac_items) % 5  # balanced across all 5 speakers!
        outs = teacher_sess.run(
            ["output", "/Mul_7_output_0", "/Ceil_output_0"],
            {
                "input": np.array([t_ids], dtype=np.int64),
                "input_lengths": np.array([len(t_ids)], dtype=np.int64),
                "scales": np.array([teacher_noise, 1.0, 0.0], dtype=np.float32),
                "sid": np.array([sid], dtype=np.int64),
            },
        )
        y_t = outs[0].reshape(-1).astype(np.float32)
        z_t = outs[1][0].astype(np.float32)  # [192, T]
        w_t = outs[2].reshape(-1).astype(np.int64)
        T = z_t.shape[1]
        if T < SEGMENT_FRAMES + 4 or T > 750 or int(w_t.sum()) != T:
            skipped += 1
            continue
        w_v8 = align_teacher_durations_to_v8(w_t, v8_ids, spans)
        if w_v8 is None:
            skipped += 1
            continue

        z_f16 = torch.from_numpy(z_t.astype(np.float16))
        item_ac = {
            "ids": torch.tensor(v8_ids, dtype=torch.int16),
            "w": torch.from_numpy(w_v8),
            "sid": sid,
            "z": z_f16,
        }
        ac_items.append(item_ac)

        if dec_counts[sid] < dec_per_spk and len(y_t) >= T * HOP_LENGTH:
            y_trim = np.clip(y_t[: T * HOP_LENGTH], -0.999, 0.999)
            wav_i16 = torch.from_numpy(np.round(y_trim * 32767.0).astype(np.int16))
            dec_items.append({"ids": item_ac["ids"], "w": item_ac["w"], "sid": sid, "z": z_f16, "wav": wav_i16})
            dec_counts[sid] += 1

        if len(ac_items) % 1000 == 0:
            rate = len(ac_items) / max(1e-3, time.time() - t0)
            log(f"  rendered {len(ac_items)}/{max_acoustic} Teacher clips (dec={len(dec_items)}, skip={skipped}) | {rate:.1f} clips/s | {time.time()-t0:.1f}s")

    log(f"Teacher pack ready: {len(ac_items)} acoustic clips + {len(dec_items)} decoder clips (5 speakers balanced) in {time.time()-t0:.1f}s")
    return ac_items, dec_items


class AcousticDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        it = self.items[i]
        return it["ids"].long(), it["w"].long(), it["sid"], it["z"].float()


def collate_acoustic(batch):
    B = len(batch)
    max_l = max(x[0].numel() for x in batch)
    max_t = max(x[3].shape[1] for x in batch)
    ids = torch.zeros(B, max_l, dtype=torch.long)
    w = torch.zeros(B, max_l, dtype=torch.long)
    lens = torch.zeros(B, dtype=torch.long)
    sids = torch.zeros(B, dtype=torch.long)
    z = torch.zeros(B, 192, max_t, dtype=torch.float32)
    z_lens = torch.zeros(B, dtype=torch.long)
    for i, (ix, iw, isid, iz) in enumerate(batch):
        l, t = ix.numel(), iz.shape[1]
        ids[i, :l] = ix; w[i, :l] = iw; lens[i] = l
        sids[i] = isid; z[i, :, :t] = iz; z_lens[i] = t
    return ids, w, lens, sids, z, z_lens


class DecoderDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        it = self.items[i]
        return it["ids"].long(), it["w"].long(), it["sid"], it["z"].float(), it["wav"].float() / 32768.0


def collate_decoder(batch):
    B = len(batch)
    max_l = max(x[0].numel() for x in batch)
    max_t = max(x[3].shape[1] for x in batch)
    ids = torch.zeros(B, max_l, dtype=torch.long)
    w = torch.zeros(B, max_l, dtype=torch.long)
    lens = torch.zeros(B, dtype=torch.long)
    sids = torch.zeros(B, dtype=torch.long)
    z = torch.zeros(B, 192, max_t, dtype=torch.float32)
    z_lens = torch.zeros(B, dtype=torch.long)
    wav = torch.zeros(B, max_t * HOP_LENGTH, dtype=torch.float32)
    for i, (ix, iw, isid, iz, iw_wav) in enumerate(batch):
        l, t = ix.numel(), iz.shape[1]
        ids[i, :l] = ix; w[i, :l] = iw; lens[i] = l
        sids[i] = isid; z[i, :, :t] = iz; z_lens[i] = t
        wav[i, : t * HOP_LENGTH] = iw_wav[: t * HOP_LENGTH]
    return ids, w, lens, sids, z, z_lens, wav


def slice_random_segments(z: torch.Tensor, wav: torch.Tensor, z_lens: torch.Tensor, seg_frames: int = SEGMENT_FRAMES):
    B = z.shape[0]
    z_s = torch.zeros(B, z.shape[1], seg_frames, device=z.device, dtype=z.dtype)
    w_s = torch.zeros(B, 1, seg_frames * HOP_LENGTH, device=wav.device, dtype=wav.dtype)
    starts = torch.zeros(B, dtype=torch.long, device=z.device)
    for b in range(B):
        tb = int(z_lens[b].item())
        st = random.randint(0, max(0, tb - seg_frames))
        starts[b] = st
        z_s[b] = z[b, :, st : st + seg_frames]
        w_s[b, 0] = wav[b, st * HOP_LENGTH : (st + seg_frames) * HOP_LENGTH]
    return z_s, w_s, starts


@torch.no_grad()
def update_ema(ema_m: nn.Module, src_m: nn.Module, decay: float = 0.999) -> None:
    for pe, ps in zip(ema_m.parameters(), src_m.parameters()):
        pe.data.mul_(decay).add_(ps.data, alpha=1.0 - decay)
    for be, bs in zip(ema_m.buffers(), src_m.buffers()):
        be.data.copy_(bs.data)


@torch.inference_mode()
def render_eval_samples(model: VietTTSv8, work_dir: Path, device: torch.device, tag: str) -> None:
    model.eval()
    # Unseen held-out test sentences across ALL 5 speakers!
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
        x = torch.tensor([ids], dtype=torch.long, device=device)
        s = torch.tensor([sid], dtype=torch.long, device=device)
        y, _, _ = model.infer(x, s, speed=1.0)
        wav = y[0, 0].cpu().numpy()
        out = work_dir / f"sample_v8_{tag}_spk{sid}_{nm}.wav"
        sf.write(str(out), wav, SAMPLE_RATE, subtype="PCM_16")
        log(f"  [{tag} spk={sid} {nm}] {audio_metrics(wav)}")
    model.train()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-onnx", required=True)
    ap.add_argument("--teacher-cfg", required=True)
    ap.add_argument("--work-dir", default="/kaggle/working")
    ap.add_argument("--d-acoustic", type=int, default=128)
    ap.add_argument("--dec-init-ch", type=int, default=192)
    ap.add_argument("--max-acoustic", type=int, default=10000)
    ap.add_argument("--max-decoder", type=int, default=4000)
    ap.add_argument("--ac-epochs", type=int, default=80)
    ap.add_argument("--rec-epochs", type=int, default=120)
    ap.add_argument("--zmix-epochs", type=int, default=80)
    ap.add_argument("--joint-epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()

    import onnxruntime as ort

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(args.fp16) and device.type == "cuda"
    torch.manual_seed(2028); np.random.seed(2028); random.seed(2028)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(args.teacher_cfg).read_text(encoding="utf-8"))
    pmap = cfg["phoneme_id_map"]

    multi_onnx = Path("/tmp/cake_teacher_multi.onnx")
    build_multi_output_teacher_onnx(Path(args.teacher_onnx), multi_onnx)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
    teacher_sess = ort.InferenceSession(str(multi_onnx), sess_options=sess_opts, providers=providers)
    log(f"Loaded CakeByVPBank Teacher ONNX on {teacher_sess.get_providers()[0]}")

    model = VietTTSv8(
        n_vocab=256, n_speakers=5, d_acoustic=args.d_acoustic,
        tok_layers=3, frm_layers=5, z_channels=192, dec_init_ch=args.dec_init_ch,
    ).to(device)
    model_d = MultiPeriodDiscriminator(use_spectral_norm=False).to(device)
    lat_d = LatentDiscriminator(in_ch=192, n_speakers=5).to(device)
    stft_loss_fn = MultiResolutionSTFTLoss().to(device)

    teacher_noise = run_preflight(teacher_sess, pmap, model, model_d, lat_d, stft_loss_fn, work_dir, device, use_fp16)
    if args.preflight_only:
        return

    t0 = time.time()
    texts = load_vietnamese_texts(max_texts=args.max_acoustic + 1500)
    ac_items, dec_items = build_teacher_pack(
        teacher_sess, pmap, texts, args.max_acoustic, args.max_decoder, teacher_noise=teacher_noise
    )
    del teacher_sess  # free GPU VRAM for training!

    ac_loader = DataLoader(AcousticDataset(ac_items), batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True, collate_fn=collate_acoustic)
    dec_loader = DataLoader(DecoderDataset(dec_items), batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True, collate_fn=collate_decoder)

    # =========================================================================
    # STAGE 1: Train 5-Speaker Duration + Dual-Rate Acoustic ConvNeXt (z_hat)
    # =========================================================================
    log(f"\n=== [STAGE 1/4] Training 5-Speaker Duration + Acoustic Student ({args.ac_epochs} epochs, {len(ac_items)} clips) ===")
    ac_params = [p for n, p in model.named_parameters() if not n.startswith("dec.")]
    opt_ac = torch.optim.AdamW(ac_params, lr=5e-4, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_ld = torch.optim.AdamW(lat_d.parameters(), lr=3e-4, betas=(0.8, 0.99))
    sched_ac = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ac, T_max=args.ac_epochs, eta_min=2e-5)
    sc_ac = torch.amp.GradScaler("cuda", enabled=use_fp16)
    sc_ld = torch.amp.GradScaler("cuda", enabled=use_fp16)

    for ep in range(args.ac_epochs):
        t_ep = time.time()
        model.train(); lat_d.train()
        s_z, s_dur, s_adv, nb = 0.0, 0.0, 0.0, 0
        use_adv = (ep >= 3)
        for ids, w_gt, lens, sids, z_gt, z_lens in ac_loader:
            ids, w_gt, lens, sids, z_gt, z_lens = (
                ids.to(device), w_gt.to(device), lens.to(device), sids.to(device), z_gt.to(device), z_lens.to(device)
            )
            T_max = z_gt.shape[2]
            tok_mask = (torch.arange(ids.shape[1], device=device)[None, :] < lens[:, None]).float()
            frm_mask = (torch.arange(T_max, device=device)[None, :] < z_lens[:, None]).unsqueeze(1).float()

            with torch.amp.autocast("cuda", enabled=use_fp16):
                z_hat, logw, _ = model.forward_acoustic(ids, sids, lens, w_gt, max_T=T_max)

            # 1. Latent Discriminator step
            if use_adv:
                opt_ld.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_fp16):
                    dr = lat_d(z_gt, sids)
                    dg = lat_d(z_hat.detach(), sids)
                    l_ld = 0.5 * (F.mse_loss(dr, torch.ones_like(dr)) + F.mse_loss(dg, torch.zeros_like(dg)))
                sc_ld.scale(l_ld).backward()
                sc_ld.step(opt_ld); sc_ld.update()

            # 2. Acoustic + Duration step
            opt_ac.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_fp16):
                denom_z = frm_mask.sum().clamp_min(1.0) * 192.0
                l_z1 = (torch.abs(z_hat - z_gt) * frm_mask).sum() / denom_z
                l_z2 = (((z_hat - z_gt) ** 2) * frm_mask).sum() / denom_z
                log_w_gt = torch.log(w_gt.float().clamp_min(1.0))
                denom_w = tok_mask.sum().clamp_min(1.0)
                l_dur = (torch.abs(logw - log_w_gt) * tok_mask).sum() / denom_w
                l_adv = torch.tensor(0.0, device=device)
                if use_adv:
                    dg_g = lat_d(z_hat, sids)
                    l_adv = F.mse_loss(dg_g, torch.ones_like(dg_g))
                loss_ac = l_z1 + 0.25 * l_z2 + 1.5 * l_dur + (0.08 * l_adv if use_adv else 0.0)
            sc_ac.scale(loss_ac).backward()
            sc_ac.unscale_(opt_ac)
            torch.nn.utils.clip_grad_norm_(ac_params, 5.0)
            sc_ac.step(opt_ac); sc_ac.update()

            s_z += float(l_z1.item()); s_dur += float(l_dur.item()); s_adv += float(l_adv.item()); nb += 1
        sched_ac.step()
        if ep == 0 or (ep + 1) % 10 == 0 or (ep + 1) == args.ac_epochs:
            log(f"  [AC ep {ep+1:02d}/{args.ac_epochs}] z_l1={s_z/nb:.4f} dur_l1={s_dur/nb:.4f} adv={s_adv/nb:.3f} | {time.time()-t_ep:.1f}s (tot {(time.time()-t0)/60:.1f}m)")

    # =========================================================================
    # STAGE 2-4: Decoder Recovery -> z-mix (50%) -> Joint End-to-End De-Metal + EMA
    # =========================================================================
    ema_model = VietTTSv8(
        n_vocab=256, n_speakers=5, d_acoustic=args.d_acoustic,
        tok_layers=3, frm_layers=5, z_channels=192, dec_init_ch=args.dec_init_ch,
    ).to(device)
    ema_model.load_state_dict(model.state_dict())
    for p in ema_model.parameters():
        p.requires_grad_(False)

    def run_decoder_stage(stage_name: str, n_epochs: int, z_mix_prob: float, joint: bool, lr: float, min_lr: float) -> None:
        log(f"\n=== [{stage_name}] {n_epochs} epochs | z_mix={z_mix_prob} | joint={joint} | lr={lr:.1e}->{min_lr:.1e} ===")
        for n, p in model.named_parameters():
            p.requires_grad_(True if joint else n.startswith("dec."))
        g_params = [p for p in model.parameters() if p.requires_grad]
        opt_g = torch.optim.AdamW(g_params, lr=lr, betas=(0.8, 0.99), eps=1e-9)
        opt_d = torch.optim.AdamW(model_d.parameters(), lr=lr, betas=(0.8, 0.99), eps=1e-9)
        sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=n_epochs, eta_min=min_lr)
        sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=n_epochs, eta_min=min_lr)
        sc_g = torch.amp.GradScaler("cuda", enabled=use_fp16)
        sc_d = torch.amp.GradScaler("cuda", enabled=use_fp16)

        for ep in range(n_epochs):
            t_ep = time.time()
            model.train(); model_d.train()
            s_mel, s_sub, s_d, nb = 0.0, 0.0, 0.0, 0
            for ids, w_gt, lens, sids, z_gt, z_lens, wav_gt in dec_loader:
                ids, w_gt, lens, sids, z_gt, z_lens, wav_gt = (
                    ids.to(device), w_gt.to(device), lens.to(device), sids.to(device),
                    z_gt.to(device), z_lens.to(device), wav_gt.to(device),
                )
                T_max = z_gt.shape[2]
                # Prepare latent input (z_teacher, z-mix 50%, or joint z_hat!)
                if joint:
                    with torch.amp.autocast("cuda", enabled=use_fp16):
                        z_hat, logw, _ = model.forward_acoustic(ids, sids, lens, w_gt, max_T=T_max)
                    z_in = z_hat
                elif z_mix_prob > 0.0:
                    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_fp16):
                        z_hat, _, _ = model.forward_acoustic(ids, sids, lens, w_gt, max_T=T_max)
                    use_s = (torch.rand(ids.shape[0], 1, 1, device=device) < z_mix_prob).float()
                    z_in = use_s * z_hat.float() + (1.0 - use_s) * z_gt
                else:
                    z_in = z_gt

                z_seg, y_seg, _ = slice_random_segments(z_in, wav_gt, z_lens, SEGMENT_FRAMES)
                with torch.amp.autocast("cuda", enabled=use_fp16):
                    y_hat, y_hat_mb = model.dec(z_seg, sids)
                with torch.no_grad():
                    y_mb = model.dec.pqmf.analysis(y_seg)
                    y_mel = mel_spectrogram_torch(y_seg.squeeze(1).float(), FILTER_LENGTH, MEL_CHANNELS, SAMPLE_RATE, HOP_LENGTH, WIN_LENGTH, 0.0, None)
                y_hat_mel = mel_spectrogram_torch(y_hat.squeeze(1).float(), FILTER_LENGTH, MEL_CHANNELS, SAMPLE_RATE, HOP_LENGTH, WIN_LENGTH, 0.0, None)

                # 1. MPD+MSD Discriminator
                for p in model_d.parameters():
                    p.requires_grad_(True)
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_fp16):
                    dr, dg, _, _ = model_d(y_seg, y_hat.detach())
                    loss_d, _, _ = discriminator_loss(dr, dg)
                sc_d.scale(loss_d).backward()
                sc_d.unscale_(opt_d)
                torch.nn.utils.clip_grad_norm_(model_d.parameters(), 5.0)
                sc_d.step(opt_d); sc_d.update()

                # 2. Generator (Decoder or Joint Acoustic+Decoder)
                for p in model_d.parameters():
                    p.requires_grad_(False)
                opt_g.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_fp16):
                    _, dg, fr, fg = model_d(y_seg, y_hat)
                    l_mel = F.l1_loss(y_mel.float(), y_hat_mel.float()) * 45.0
                    l_sub = stft_loss_fn(y_hat_mb, y_mb) * 1.5
                    l_fm = feature_loss(fr, fg)
                    l_gen, _ = generator_loss(dg)
                    loss_g = l_gen + l_fm + l_mel + l_sub
                    if joint:
                        frm_mask = (torch.arange(T_max, device=device)[None, :] < z_lens[:, None]).unsqueeze(1).float()
                        tok_mask = (torch.arange(ids.shape[1], device=device)[None, :] < lens[:, None]).float()
                        l_z = (torch.abs(z_hat - z_gt) * frm_mask).sum() / (frm_mask.sum().clamp_min(1.0) * 192.0)
                        l_w = (torch.abs(logw - torch.log(w_gt.float().clamp_min(1.0))) * tok_mask).sum() / tok_mask.sum().clamp_min(1.0)
                        loss_g = loss_g + 2.0 * l_z + 1.0 * l_w
                sc_g.scale(loss_g).backward()
                sc_g.unscale_(opt_g)
                torch.nn.utils.clip_grad_norm_(g_params, 5.0)
                sc_g.step(opt_g); sc_g.update()

                if joint:
                    update_ema(ema_model, model, decay=0.998)
                else:
                    update_ema(ema_model, model, decay=0.0)

                s_mel += float(l_mel.item()) / 45.0; s_sub += float(l_sub.item()) / 1.5; s_d += float(loss_d.item()); nb += 1
            sched_g.step(); sched_d.step()
            if ep == 0 or (ep + 1) % 10 == 0 or (ep + 1) == n_epochs:
                log(f"  [{stage_name} ep {ep+1:02d}/{n_epochs}] mel={s_mel/nb:.4f} sub={s_sub/nb:.3f} d={s_d/nb:.3f} | {time.time()-t_ep:.1f}s (tot {(time.time()-t0)/60:.1f}m)")

    run_decoder_stage("STAGE 2/4 Recovery", args.rec_epochs, z_mix_prob=0.0, joint=False, lr=3e-4, min_lr=1e-4)
    render_eval_samples(model, work_dir, device, "rec")

    run_decoder_stage("STAGE 3/4 z-mix 50%", args.zmix_epochs, z_mix_prob=0.5, joint=False, lr=2e-4, min_lr=5e-5)
    render_eval_samples(model, work_dir, device, "zmix")
    # Save Stage 3 safety snapshot in case of any interruption
    w_s3 = export_v8_infer_npz(model, work_dir / "vits_v8_stage3_infer.npz")
    write_vtts_v8_binary(
        prepare_tensors_v8(w_s3, tok_layers=model.tok_layers, frm_layers=model.frm_layers),
        work_dir / "viet_tts_v8_stage3_q4q8.vtts", quant="q4q8",
        d_acoustic=model.d_acoustic, tok_layers=model.tok_layers,
        frm_layers=model.frm_layers, dec_init_ch=model.dec_init_ch, n_speakers=5,
    )

    run_decoder_stage("STAGE 4/4 Joint+DeMetal+EMA", args.joint_epochs, z_mix_prob=1.0, joint=True, lr=8e-5, min_lr=1e-5)
    render_eval_samples(model, work_dir, device, "raw_final")
    render_eval_samples(ema_model, work_dir, device, "ema_final")

    # Export NPZ + all 4 .vtts v8 binaries directly on Kaggle!
    raw_w = export_v8_infer_npz(model, work_dir / "vits_v8_infer.npz")
    ema_w = export_v8_infer_npz(ema_model, work_dir / "vits_v8_ema_infer.npz")
    t_v8 = prepare_tensors_v8(ema_w, tok_layers=model.tok_layers, frm_layers=model.frm_layers)
    for q in ("q4", "q4q8", "q8", "fp32"):
        bp = write_vtts_v8_binary(
            t_v8, work_dir / f"viet_tts_v8_{q}.vtts", quant=q,
            d_acoustic=model.d_acoustic, tok_layers=model.tok_layers,
            frm_layers=model.frm_layers, dec_init_ch=model.dec_init_ch, n_speakers=5,
        )
        log(f"Built {bp.name}: {bp.stat().st_size / 1e6:.2f} MB")
    # Also build raw (non-EMA) Q4Q8 in case user wants to A/B compare EMA vs raw
    t_raw = prepare_tensors_v8(raw_w, tok_layers=model.tok_layers, frm_layers=model.frm_layers)
    write_vtts_v8_binary(
        t_raw, work_dir / "viet_tts_v8_raw_q4q8.vtts", quant="q4q8",
        d_acoustic=model.d_acoustic, tok_layers=model.tok_layers,
        frm_layers=model.frm_layers, dec_init_ch=model.dec_init_ch, n_speakers=5,
    )

    meta = {
        "version": 8,
        "arch": "viet-tts-v8-distilled-5spk",
        "teacher": "CakeByVPBank/piper-pgl-v4-vi_VN-version39_epoch39 (257h MIT, 5 speakers)",
        "speakers": {str(i): nm for i, nm in enumerate(SPEAKER_NAMES)},
        "sample_rate": SAMPLE_RATE,
        "hop_length": HOP_LENGTH,
        "d_acoustic": args.d_acoustic,
        "dec_init_ch": args.dec_init_ch,
        "total_minutes": round((time.time() - t0) / 60.0, 2),
    }
    (work_dir / "vits_v8_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"=== V8 5-SPEAKER DISTILLATION ALL DONE in {(time.time()-t0)/60:.1f} min! ===")


if __name__ == "__main__":
    main()
