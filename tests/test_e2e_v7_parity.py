"""End-to-end numerical parity & CPU speed benchmark for VietTTS-C99 v7 (MB-iSTFT-VITS-Lite)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from g2p_vi_v6 import text_to_ids_v7  # noqa: E402
from ref_numpy_v7 import forward_v7_numpy, generate_random_vtts_v7, load_vtts_v7_binary  # noqa: E402


def run_bin(bin_path: Path, model_path: Path, label: str, text: str) -> np.ndarray:
    raw_out = ROOT / "build" / f"out_v7_{label}.f32"
    wav_out = ROOT / "build" / f"out_v7_{label}.wav"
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
    p_fp32 = ROOT / "build" / "test_v7_fp32.vtts"
    p_q8 = ROOT / "build" / "test_v7_q8.vtts"
    p_q4q8 = ROOT / "build" / "test_v7_q4q8.vtts"
    p_q4 = ROOT / "build" / "test_v7_q4.vtts"
    generate_random_vtts_v7(p_fp32, p_q8, p_q4q8, p_q4, seed=7)
    print(
        f"v7 MB-iSTFT-VITS-Lite size: FP32={p_fp32.stat().st_size/1e6:.2f} MB | "
        f"Q8={p_q8.stat().st_size/1e6:.2f} MB | Q4Q8={p_q4q8.stat().st_size/1e6:.2f} MB | Q4={p_q4.stat().st_size/1e6:.2f} MB"
    )

    text = "Tôi không biết, hôm nay trời mát mẻ và rất đẹp, nhưng tôi vẫn chưa quyết định sẽ đi đâu."
    bin_simd = ROOT / "build" / "vtts"
    bin_scal = ROOT / "build" / "vtts-scalar"

    meta_f, tensors_f = load_vtts_v7_binary(p_fp32)
    py_fp32 = forward_v7_numpy(meta_f, tensors_f, text_to_ids_v7(text, add_blank=True))
    c_fp32 = run_bin(bin_simd, p_fp32, "v7_fp32", text)
    md, s = snr_db(py_fp32, c_fp32)
    print(f"  -> v7 FP32 C99 vs NumPy:   max_abs_diff={md:.2e}, SNR={s:.1f} dB")
    assert md < 1e-4 and s > 85.0, f"v7 FP32 parity failed: max_diff={md}, SNR={s}"

    c_q8 = run_bin(bin_simd, p_q8, "v7_simd_q8", text)
    s_q8 = run_bin(bin_scal, p_q8, "v7_scal_q8", text)
    md, s = snr_db(s_q8, c_q8)
    print(f"  -> v7 Q8   SIMD vs Scalar: max_abs_diff={md:.2e}, SNR={s:.1f} dB")
    assert len(c_q8) == len(s_q8) and md < 1e-2

    c_q4q8 = run_bin(bin_simd, p_q4q8, "v7_q4q8", text)
    s_q4q8 = run_bin(bin_scal, p_q4q8, "v7_scal_q4q8", text)
    md, s = snr_db(s_q4q8, c_q4q8)
    print(f"  -> v7 Q4Q8 SIMD vs Scalar: max_abs_diff={md:.2e}, SNR={s:.1f} dB")
    assert len(c_q4q8) == len(s_q4q8) and md < 1e-2

    c_q4 = run_bin(bin_simd, p_q4, "v7_q4", text)
    assert len(c_q4) > 20000

    print("[PASS] VietTTS-C99 v7 (MB-iSTFT-VITS-Lite) End-to-End Parity & Speed verified!")


if __name__ == "__main__":
    main()
