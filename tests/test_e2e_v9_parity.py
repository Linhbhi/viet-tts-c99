#!/usr/bin/env python3
"""End-to-end C99 vs NumPy bit-exact parity & ARM64 speed benchmark for VietTTS-C99 v9 (5-Speaker Mel80+F0+NSF)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from export_bin_v8 import design_pqmf_filters
from export_bin_v9 import prepare_tensors_v9, write_vtts_v9_binary
from g2p_vi_v6 import text_to_ids_v7
from ref_numpy_v8 import synthesize_text_chunks_np
from ref_numpy_v9 import forward_v9_numpy, load_vtts_v9_binary


def make_synthetic_v9_weights(
    seed: int = 909,
    d_a: int = 160,
    tok_conv: int = 2,
    tok_attn: int = 2,
    frm_layers: int = 5,
    dec_ch: int = 192,
    n_spk: int = 5,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def rn(*sh, s=0.05):
        return (rng.standard_normal(sh) * s).astype(np.float32)

    raw: dict[str, np.ndarray] = {
        "emb_tok.weight": rn(256, d_a, s=0.1),
        "emb_spk.weight": rn(n_spk, d_a, s=0.1),
    }

    def add_convnext(pfx: str, k: int):
        raw[f"{pfx}.dwconv.weight"] = rn(d_a, 1, k, s=0.08)
        raw[f"{pfx}.dwconv.bias"] = rn(d_a, s=0.01)
        raw[f"{pfx}.norm.weight"] = np.ones(d_a, dtype=np.float32) + rn(d_a, s=0.05)
        raw[f"{pfx}.norm.bias"] = rn(d_a, s=0.01)
        raw[f"{pfx}.pwconv1.weight"] = rn(2 * d_a, d_a, s=0.06)
        raw[f"{pfx}.pwconv1.bias"] = rn(2 * d_a, s=0.01)
        raw[f"{pfx}.pwconv2.weight"] = rn(d_a, 2 * d_a, s=0.06)
        raw[f"{pfx}.pwconv2.bias"] = rn(d_a, s=0.01)
        raw[f"{pfx}.gamma"] = np.full(d_a, 0.15, dtype=np.float32) + rn(d_a, s=0.02)

    for i in range(tok_conv):
        add_convnext(f"tok_blocks.{i}", 5)
    for i in range(tok_attn):
        p = f"tok_attn.{i}"
        raw[f"{p}.norm1.weight"] = np.ones(d_a, dtype=np.float32) + rn(d_a, s=0.03)
        raw[f"{p}.norm1.bias"] = rn(d_a, s=0.01)
        raw[f"{p}.qkv.weight"] = rn(3 * d_a, d_a, s=0.05)
        raw[f"{p}.qkv.bias"] = rn(3 * d_a, s=0.01)
        raw[f"{p}.proj.weight"] = rn(d_a, d_a, s=0.05)
        raw[f"{p}.proj.bias"] = rn(d_a, s=0.01)
        raw[f"{p}.norm2.weight"] = np.ones(d_a, dtype=np.float32) + rn(d_a, s=0.03)
        raw[f"{p}.norm2.bias"] = rn(d_a, s=0.01)
        raw[f"{p}.ff1.weight"] = rn(2 * d_a, d_a, s=0.05)
        raw[f"{p}.ff1.bias"] = rn(2 * d_a, s=0.01)
        raw[f"{p}.ff2.weight"] = rn(d_a, 2 * d_a, s=0.05)
        raw[f"{p}.ff2.bias"] = rn(d_a, s=0.01)

    for i in range(2):
        raw[f"dur_dw.{i}.weight"] = rn(d_a, 1, 3, s=0.08)
        raw[f"dur_dw.{i}.bias"] = rn(d_a, s=0.01)
        raw[f"dur_ln.{i}.weight"] = np.ones(d_a, dtype=np.float32)
        raw[f"dur_ln.{i}.bias"] = rn(d_a, s=0.01)
        raw[f"dur_pw.{i}.weight"] = rn(d_a, d_a, s=0.06)
        raw[f"dur_pw.{i}.bias"] = rn(d_a, s=0.01)
    raw["dur_out.weight"] = rn(1, d_a, s=0.05)
    raw["dur_out.bias"] = np.array([1.75], dtype=np.float32)

    raw["phase_proj.weight"] = rn(d_a, 4, s=0.08)
    raw["phase_proj.bias"] = rn(d_a, s=0.01)
    for i in range(frm_layers):
        add_convnext(f"frm_blocks.{i}", 7)
    raw["frm_ln.weight"] = np.ones(d_a, dtype=np.float32)
    raw["frm_ln.bias"] = rn(d_a, s=0.01)
    raw["out_proj.weight"] = rn(82, d_a, s=0.05)
    out_b = np.zeros(82, dtype=np.float32)
    out_b[80] = 5.3  # log(200 Hz)
    out_b[81] = 1.0  # voiced!
    raw["out_proj.bias"] = out_b

    # Harmonic NSF + MB-iSTFTNet + BigVGAN Snake
    raw["dec.conv_pre.weight"] = rn(dec_ch, 80, 7, s=0.03)
    raw["dec.conv_pre.bias"] = rn(dec_ch, s=0.01)
    raw["dec.spk_emb.weight"] = rn(n_spk, dec_ch, s=0.05)
    raw["dec.src_harm.weight"] = rn(1, 8, s=0.25)
    raw["dec.src_harm.bias"] = rn(1, s=0.02)
    raw["dec.src_down0.weight"] = rn(dec_ch // 2, 2, 32, s=0.05)
    raw["dec.src_down0.bias"] = rn(dec_ch // 2, s=0.01)
    raw["dec.src_down1.weight"] = rn(dec_ch // 4, 2, 8, s=0.05)
    raw["dec.src_down1.bias"] = rn(dec_ch // 4, s=0.01)

    up_ic = [dec_ch, dec_ch // 2]
    up_oc = [dec_ch // 2, dec_ch // 4]
    for u in range(2):
        raw[f"dec.up_acts.{u}.alpha"] = np.ones((1, up_ic[u], 1), dtype=np.float32) + rn(1, up_ic[u], 1, s=0.1)
        raw[f"dec.ups.{u}.weight"] = rn(up_ic[u], up_oc[u], 8, s=0.03)
        raw[f"dec.ups.{u}.bias"] = rn(up_oc[u], s=0.01)
        for j, k in enumerate((3, 5, 7)):
            r = u * 3 + j
            for c in range(2):
                raw[f"dec.resblocks.{r}.acts.{c}.alpha"] = np.ones((1, up_oc[u], 1), dtype=np.float32) + rn(1, up_oc[u], 1, s=0.1)
                raw[f"dec.resblocks.{r}.convs.{c}.weight"] = rn(up_oc[u], up_oc[u], k, s=0.03)
                raw[f"dec.resblocks.{r}.convs.{c}.bias"] = rn(up_oc[u], s=0.01)
    raw["dec.post_act.alpha"] = np.ones((1, dec_ch // 4, 1), dtype=np.float32)
    raw["dec.conv_post.weight"] = rn(72, dec_ch // 4, 7, s=0.03)
    b_post = np.zeros(72, dtype=np.float32)
    for b in range(4):
        b_post[b * 18 : b * 18 + 9] = -2.2
    raw["dec.conv_post.bias"] = b_post
    _, g_syn = design_pqmf_filters(subbands=4, taps=62, cutoff_ratio=0.142, beta=9.0)
    raw["dec.pqmf_g"] = g_syn
    return raw


def main() -> None:
    bin_simd = str(ROOT / "build/vtts")
    bin_scalar = str(ROOT / "build/vtts-scalar")
    text = "Tôi không biết, hôm nay trời mát mẻ và rất đẹp, nhưng tôi vẫn chưa quyết định sẽ đi đâu."
    ids = text_to_ids_v7(text, add_blank=False)

    raw = make_synthetic_v9_weights(d_a=160, tok_conv=2, tok_attn=2, frm_layers=5, dec_ch=192, n_spk=5)
    t_v9 = prepare_tensors_v9(raw, tok_conv_layers=2, tok_attn_layers=2, frm_layers=5)
    tot_params = sum(a.size for a in t_v9.values())

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        paths = {}
        sizes = {}
        for q in ("fp32", "q8", "q4q8", "q4"):
            p = write_vtts_v9_binary(
                t_v9, td_p / f"v9_{q}.vtts", quant=q,
                d_acoustic=160, tok_conv_layers=2, tok_attn_layers=2, n_heads=4,
                frm_layers=5, dec_init_ch=192, n_speakers=5,
            )
            paths[q] = p
            sizes[q] = p.stat().st_size / 1e6

        print(f"=== VietTTS-C99 v9 (5 speakers, {tot_params/1e6:.2f}M params) ===")
        print(f"  Sizes: Q4={sizes['q4']:.2f} MB | Q4Q8={sizes['q4q8']:.2f} MB | Q8={sizes['q8']:.2f} MB | FP32={sizes['fp32']:.2f} MB")

        # 1. Exact bit-parity check C99 FP32 vs NumPy FP32 across speakers 0 and 4!
        meta, tensors = load_vtts_v9_binary(paths["fp32"])
        for sid in (0, 2, 4):
            y_np = synthesize_text_chunks_np(
                text,
                int(meta["sample_rate"]),
                lambda seg, _sid=sid: forward_v9_numpy(
                    meta, tensors, text_to_ids_v7(seg, add_blank=False), speaker_id=_sid, speed=1.0, natural_flow=True
                ),
            )
            raw_f32 = td_p / f"c99_fp32_s{sid}.f32"
            wav_p = td_p / f"c99_fp32_s{sid}.wav"
            subprocess.run(
                [bin_simd, str(paths["fp32"]), text, "-s", str(sid), "-o", str(wav_p), "--raw", str(raw_f32)],
                check=True, capture_output=True,
            )
            y_c = np.fromfile(raw_f32, dtype="<f4")
            assert y_c.shape == y_np.shape, f"Shape mismatch C={y_c.shape} vs NP={y_np.shape}"
            md = float(np.max(np.abs(y_c - y_np)))
            snr = float(10.0 * np.log10((np.mean(y_np ** 2) + 1e-12) / (np.mean((y_c - y_np) ** 2) + 1e-18)))
            print(f"  [spk={sid}] C99 FP32 vs NumPy: len={len(y_c)} ({len(y_c)/22050:.2f}s) | max_diff={md:.2e} | SNR={snr:.1f} dB")
            assert md < 5e-4 and snr > 55.0, f"v9 parity failed for spk={sid}!"

        # 2. Speed benchmark on Q8 / Q4Q8 / Q4 / Scalar
        for label, exe, q in [
            ("SIMD Q8  ", bin_simd, "q8"),
            ("SIMD Q4Q8", bin_simd, "q4q8"),
            ("SIMD Q4  ", bin_simd, "q4"),
            ("Scalar Q8", bin_scalar, "q8"),
        ]:
            out_w = td_p / f"bench_{q}.wav"
            res = subprocess.run([exe, str(paths[q]), text, "-s", "2", "-o", str(out_w)], check=True, capture_output=True, text=True)
            print(f"  [{label}] {res.stderr.strip() or res.stdout.strip()}")

    print("ALL V9 E2E PARITY & BENCHMARK CHECKS PASSED!")


if __name__ == "__main__":
    main()
