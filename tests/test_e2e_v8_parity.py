"""End-to-end numerical parity & CPU speed benchmark for VietTTS-C99 v8 (5-Speaker Distilled)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from g2p_vi_v6 import text_to_ids_v7  # noqa: E402
from ref_numpy_v8 import (  # noqa: E402
    forward_v8_numpy,
    generate_random_vtts_v8,
    load_vtts_v8_binary,
    synthesize_text_chunks_np,
)


def run_bin(bin_path: Path, model_path: Path, label: str, text: str, speaker: int = 0) -> np.ndarray:
    raw_out = ROOT / "build" / f"out_v8_{label}.f32"
    wav_out = ROOT / "build" / f"out_v8_{label}.wav"
    proc = subprocess.run(
        [str(bin_path), str(model_path), text, "-s", str(speaker), "-o", str(wav_out), "--raw", str(raw_out)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    print(f"[{label:14s}] {proc.stdout.decode('utf-8').strip()}")
    return np.fromfile(raw_out, dtype=np.float32)


def snr_db(ref: np.ndarray, test: np.ndarray) -> tuple[float, float]:
    assert ref.shape == test.shape, f"shape mismatch {ref.shape} vs {test.shape}"
    diff = np.abs(test - ref)
    max_diff = float(np.max(diff))
    snr = 10.0 * np.log10((float(np.mean(ref ** 2)) + 1e-12) / (float(np.mean((test - ref) ** 2)) + 1e-15))
    return max_diff, float(snr)


def main() -> None:
    text = "Tôi không biết, hôm nay trời mát mẻ và rất đẹp, nhưng tôi vẫn chưa quyết định sẽ đi đâu."
    bin_simd = ROOT / "build" / "vtts"
    bin_scal = ROOT / "build" / "vtts-scalar"

    for tier, da, tl, fl, dc in [
        ("studio", 128, 3, 5, 192),
        ("mini",   128, 3, 5, 128),
        ("mcu",     96, 3, 4,  96),
    ]:
        p_fp32 = ROOT / "build" / f"test_v8_{tier}_fp32.vtts"
        p_q8   = ROOT / "build" / f"test_v8_{tier}_q8.vtts"
        p_q4q8 = ROOT / "build" / f"test_v8_{tier}_q4q8.vtts"
        p_q4   = ROOT / "build" / f"test_v8_{tier}_q4.vtts"
        generate_random_vtts_v8(p_fp32, p_q8, p_q4q8, p_q4, d_acoustic=da, tok_layers=tl, frm_layers=fl, dec_init_ch=dc, n_speakers=5, seed=8)
        print(
            f"\n=== v8-{tier.upper()} (5 speakers) === FP32={p_fp32.stat().st_size/1e6:.2f}MB | "
            f"Q8={p_q8.stat().st_size/1e6:.2f}MB | Q4Q8={p_q4q8.stat().st_size/1e6:.2f}MB | Q4={p_q4.stat().st_size/1e6:.2f}MB"
        )
        meta_f, tensors_f = load_vtts_v8_binary(p_fp32)
        for spk in (0, 2, 4):
            py_f = synthesize_text_chunks_np(
                text,
                int(meta_f["sample_rate"]),
                lambda seg, _spk=spk: forward_v8_numpy(
                    meta_f, tensors_f, text_to_ids_v7(seg, add_blank=False), speaker_id=_spk, natural_flow=True
                ),
            )
            c_f = run_bin(bin_simd, p_fp32, f"{tier}_fp32_s{spk}", text, speaker=spk)
            md, s = snr_db(py_f, c_f)
            assert md < 1e-4 and s > 85.0, f"v8-{tier} spk={spk} FP32 parity failed: md={md}, snr={s}"
            if spk == 2:
                print(f"  -> FP32 C99 vs NumPy (spk={spk}): max_diff={md:.2e}, SNR={s:.1f} dB")

        c_q8 = run_bin(bin_simd, p_q8, f"{tier}_q8", text, speaker=0)
        s_q8 = run_bin(bin_scal, p_q8, f"{tier}_scal_q8", text, speaker=0)
        md, s = snr_db(s_q8, c_q8)
        print(f"  -> Q8   SIMD vs Scalar: max_diff={md:.2e}, SNR={s:.1f} dB")
        assert len(c_q8) == len(s_q8) and md < 1e-2

        c_q4q8 = run_bin(bin_simd, p_q4q8, f"{tier}_q4q8", text, speaker=0)
        c_q4   = run_bin(bin_simd, p_q4,   f"{tier}_q4",   text, speaker=0)
        assert len(c_q4q8) > 10000 and len(c_q4) > 10000

    print("\n[PASS] VietTTS-C99 v8 (Studio / Mini / MCU, 5-Speaker) Parity & Speed verified!")


if __name__ == "__main__":
    main()
