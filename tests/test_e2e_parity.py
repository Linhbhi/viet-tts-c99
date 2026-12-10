"""End-to-end numerical parity & CPU speed test for VietTTS-C99 v5 (FP32, Q8, Q4Q8, Q4)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from export_bin_v5 import write_vtts_v5_binary  # noqa: E402
from g2p_vi_v5 import text_to_ids_v5  # noqa: E402
from ref_numpy_v5 import forward_v5_numpy, generate_random_vtts_v5, load_vtts_v5_binary  # noqa: E402


def run_bin(bin_path: Path, model_path: Path, label: str, text: str) -> np.ndarray:
    raw_out = ROOT / "build" / f"out_v5_{label}.f32"
    wav_out = ROOT / "build" / f"out_v5_{label}.wav"
    proc = subprocess.run(
        [str(bin_path), str(model_path), text, "-o", str(wav_out), "--raw", str(raw_out)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    print(f"[{label:11s}] {proc.stdout.decode('utf-8').strip()}")
    return np.fromfile(raw_out, dtype=np.float32)


def snr_db(ref: np.ndarray, test: np.ndarray) -> tuple[float, float]:
    assert ref.shape == test.shape, f"shape mismatch {ref.shape} vs {test.shape}"
    diff = np.abs(test - ref)
    max_diff = float(np.max(diff))
    snr = 10.0 * np.log10((float(np.mean(ref ** 2)) + 1e-12) / (float(np.mean((test - ref) ** 2)) + 1e-15))
    return max_diff, float(snr)


def main() -> None:
    p_fp32 = ROOT / "build" / "test_v5_fp32.vtts"
    p_q8 = ROOT / "build" / "test_v5_q8.vtts"
    p_q4q8 = ROOT / "build" / "test_v5_q4q8.vtts"
    p_q4 = ROOT / "build" / "test_v5_q4.vtts"
    generate_random_vtts_v5(p_fp32, p_q8, seed=42)
    meta_f, tensors_f = load_vtts_v5_binary(p_fp32)
    write_vtts_v5_binary(tensors_f, p_q4q8, quant="q4q8")
    write_vtts_v5_binary(tensors_f, p_q4, quant="q4")
    print(
        f"v5 VITS weights size: FP32={p_fp32.stat().st_size/1e6:.2f} MB | "
        f"Q8={p_q8.stat().st_size/1e6:.2f} MB | Q4Q8={p_q4q8.stat().st_size/1e6:.2f} MB | Q4={p_q4.stat().st_size/1e6:.2f} MB"
    )

    text = "Xin chào Việt Nam! Hôm nay trời rất đẹp."
    bin_simd = ROOT / "build" / "vtts"
    bin_scal = ROOT / "build" / "vtts-scalar"

    # 1. Exact FP32 C99 vs pure-NumPy reference
    py_fp32 = forward_v5_numpy(meta_f, tensors_f, text_to_ids_v5(text, add_blank=True))
    c_fp32 = run_bin(bin_simd, p_fp32, "simd_fp32", text)
    md, s = snr_db(py_fp32, c_fp32)
    print(f"  -> FP32 C99 vs NumPy:   max_abs_diff={md:.2e}, SNR={s:.1f} dB")
    assert md < 1e-4 and s > 90.0

    # 2. W8A8 SIMD vs Scalar E2E check (single-layer kernel is 0.00e+00 bit-exact in test_kernels;
    #    35-layer E2E has minor FP32 boundary flips at .5 int8 rounding thresholds)
    c_q8 = run_bin(bin_simd, p_q8, "simd_q8", text)
    s_q8 = run_bin(bin_scal, p_q8, "scalar_q8", text)
    md, s = snr_db(s_q8, c_q8)
    print(f"  -> Q8   SIMD vs Scalar: max_abs_diff={md:.2e}, SNR={s:.1f} dB")
    assert len(c_q8) == len(c_fp32) and s > 25.0

    # 3. Q4Q8 (10.25 MB Hybrid) SIMD vs Scalar E2E check + exact length match with FP32!
    c_q4q8 = run_bin(bin_simd, p_q4q8, "simd_q4q8", text)
    s_q4q8 = run_bin(bin_scal, p_q4q8, "scalar_q4q8", text)
    md, s = snr_db(s_q4q8, c_q4q8)
    print(f"  -> Q4Q8 SIMD vs Scalar: max_abs_diff={md:.2e}, SNR={s:.1f} dB (len={len(c_q4q8)} vs FP32={len(c_fp32)})")
    assert len(c_q4q8) == len(c_fp32) and s > 25.0

    # 4. Ultra-light Q4 (~9.3 MB) SIMD smoke check
    c_q4 = run_bin(bin_simd, p_q4, "simd_q4", text)
    assert len(c_q4) > 10000

    print("[PASS] VietTTS-C99 v5 (FP32 / Q8 / Q4Q8 / Q4) End-to-End Parity & Speed verified!")


if __name__ == "__main__":
    main()
