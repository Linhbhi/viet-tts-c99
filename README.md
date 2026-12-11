**English** | [Tiếng Việt](README.vi.md)

# VietTTS-C99 (`v1.0.0`)

Offline 5-speaker Vietnamese Text-to-Speech engine written in pure **C99** with zero external runtime dependencies beyond `libc`, `libm`, and optional POSIX `pthreads`.

- **Stripped CLI binary:** `~131 KB` (ARM64 NEON)
- **Model size (5 speakers, 22,050 Hz):** `1.12 MB` (`Q4`) / `1.46 MB` (`Q4Q8`) / `1.71 MB` (`Q8`) / `5.80 MB` (`FP32`)
- **CPU speed (4 threads):** `~14.6x–17.9x realtime` (`RTF ~0.056–0.069`) with `viet_tts_v8_q8` (`~15.5x–15.8x` with `q4q8`) — measured on a budget **OPPO A15s** (8× ARM Cortex-A53 @ 2.3/1.8 GHz, ARMv8.0-A without `sdot`, `load` ~1–3 ms via `mmap`)
- **Targets:** Linux/macOS/Android (ARM64 NEON, x86-64 AVX2, portable scalar) and WebAssembly (`wasm32` SIMD128)
- **Built-in Vietnamese G2P:** UTF-8 NFC/NFD normalization, number/currency/percent expansion, and syllable decomposition in C99 (no `espeak-ng`)
- **Live Browser Demo (WebAssembly):** [https://linhbhi.github.io/viet-tts-c99/](https://linhbhi.github.io/viet-tts-c99/)

---

## Voice Demos

[![VietTTS-C99 Showcase Banner](demo/demo_preview.gif)](https://github.com/Linhbhi/viet-tts-c99/blob/main/demo/viet-tts-c99-banner.mp4)

> Watch showcase banner: [`demo/viet-tts-c99-banner.mp4`](https://github.com/Linhbhi/viet-tts-c99/blob/main/demo/viet-tts-c99-banner.mp4) · Full 5-speaker video: [`demo/viet-tts-c99-demo.mp4`](https://github.com/Linhbhi/viet-tts-c99/blob/main/demo/viet-tts-c99-demo.mp4) · Try interactively in browser: [Live WASM Demo](https://linhbhi.github.io/viet-tts-c99/)

All samples below were synthesized locally with `./build/vtts` using `viet_tts_v8_q8.vtts` (`1.71 MB`, 22,050 Hz mono 16-bit PCM WAV).

| ID | Speaker | Dialect / Voice | Sample Text | Audio |
|---:|---|---|---|---|
| `0` | Ngọc Lan | Northern Female | *"Tôi không biết, hôm nay trời mát mẻ và rất đẹp, nhưng tôi vẫn chưa quyết định sẽ đi đâu."* | [spk0_ngoc_lan.wav](demo/spk0_ngoc_lan.wav) |
| `1` | Minh Anh | Northern Female | *"Xin chào tất cả mọi người! Hôm nay chúng ta sẽ cùng nhau thử nghiệm giọng nói tiếng Việt."* | [spk1_minh_anh.wav](demo/spk1_minh_anh.wav) |
| `2` | Quang Huy | Northern Male | *"Trí tuệ nhân tạo chạy thuần bằng ngôn ngữ lập trình, không cần thư viện ngoài, nghe tự nhiên như người thật."* | [spk2_quang_huy.wav](demo/spk2_quang_huy.wav) |
| `3` | Thu Hà | Northern Female | *"Nguyễn Hoàng Quân quyết tâm giữ gìn sức khỏe và truyền cảm hứng cho mọi người."* | [spk3_thu_ha.wav](demo/spk3_thu_ha.wav) |
| `4` | Yến Nhi | Southern Female | *"Chào bạn, tôi là giọng miền Nam, hôm nay thời tiết thành phố rất đẹp và dễ chịu."* | [spk4_yen_nhi.wav](demo/spk4_yen_nhi.wav) |

---

## Pretrained Weights (`v1.0.0` Release)

Model weights are hosted on [GitHub Releases (`v1.0.0`)](https://github.com/Linhbhi/viet-tts-c99/releases/tag/v1.0.0) to keep the Git repository lightweight.

| File | Format | Size | Recommended Use | Download |
|---|---|---:|---|---|
| `viet_tts_v8_q8.vtts` | Per-channel INT8 | `1.71 MB` | Best quality/size tradeoff | [Release v1.0.0](https://github.com/Linhbhi/viet-tts-c99/releases/download/v1.0.0/viet_tts_v8_q8.vtts) |
| `viet_tts_v8_q4q8.vtts` | Hybrid INT4/INT8 | `1.46 MB` | Smaller footprint, fast CPU inference | [Release v1.0.0](https://github.com/Linhbhi/viet-tts-c99/releases/download/v1.0.0/viet_tts_v8_q4q8.vtts) |
| `viet_tts_v8_q4.vtts` | Group-32 INT4 | `1.12 MB` | Minimum download size (WASM / constrained storage) | [Release v1.0.0](https://github.com/Linhbhi/viet-tts-c99/releases/download/v1.0.0/viet_tts_v8_q4.vtts) |
| `viet_tts_v8_fp32.vtts` | FP32 | `5.80 MB` | Unquantized C99 reference | [Release v1.0.0](https://github.com/Linhbhi/viet-tts-c99/releases/download/v1.0.0/viet_tts_v8_fp32.vtts) |
| `vits_v8_ema_infer.npz` | NumPy NPZ (EMA) | `5.83 MB` | Python/NumPy inspection & re-export | [Release v1.0.0](https://github.com/Linhbhi/viet-tts-c99/releases/download/v1.0.0/vits_v8_ema_infer.npz) |

---

## Benchmark

All numbers below were measured directly on a low-end **OPPO A15s** smartphone (`linux` PRoot on Android):

- **Device:** OPPO A15s (budget device, 4 GB RAM / `3.7 GiB` usable)
- **CPU:** 8× ARM Cortex-A53 (`0xd03`, ARMv8.0-A: 4× up to `2.30 GHz` + 4× up to `1.80 GHz`)
- **SIMD Backend:** `arm64-neon-i8` (`asimd` only — **no** ARMv8.2 `asimddp` / `sdot` hardware instruction)
- **Test Prompt (`~4.2s` audio @ 22,050 Hz):** `"Xin chào, tôi là hệ thống tổng hợp tiếng nói tiếng Việt chạy hoàn toàn trên CPU bằng ngôn ngữ C."`

| Model File | Format | Size | 1 Thread (`VTTS_THREADS=1`) | 4 Threads (Default) | 4-Thread RTF | 4-Thread Speed |
|---|---|---:|---:|---:|---:|---:|
| `viet_tts_v8_q8.vtts` | Per-channel INT8 | `1.71 MB` | `456–500 ms` (`8.4x–9.2x`) | `236–289 ms` | `0.056–0.069` | **`14.6x–17.9x realtime`** |
| `viet_tts_v8_q4q8.vtts` | Hybrid INT4/INT8 | `1.46 MB` | `535–576 ms` (`7.3x–7.8x`) | `266–272 ms` | `0.063–0.065` | **`15.5x–15.8x realtime`** |
| `viet_tts_v8_q4.vtts` | Group-32 INT4 | `1.12 MB` | `580–626 ms` (`6.7x–7.2x`) | `307–346 ms` | `0.074–0.083` | `12.0x–13.6x realtime` |
| `viet_tts_v8_fp32.vtts` | FP32 | `5.80 MB` | `837 ms` (`5.0x`) | `318 ms` | `0.076` | `13.2x realtime` |

Model `mmap` load latency is ~`1.0–3.5 ms` (`Q8`/`Q4Q8`). Speed varies slightly across runs due to mobile SoC thermal scaling and big/LITTLE core scheduling.

---

## Quick Start

### 1. Build

```bash
make          # portable build (arm64-neon-i8 on ARM64, portable-scalar on x86-64) + pthreads
make native   # native SIMD build (-march=native: enables x86_64-avx2-i8 / arm64-neon-sdot)
make scalar   # portable scalar reference build/vtts-scalar
make wasm     # build build/vtts.js + build/vtts.wasm (requires Emscripten emcc)
```

> **Platform notes:** On Windows, build via **WSL2** or **MSYS2 MinGW64** (MSVC is not supported directly due to POSIX `pthreads` and `clock_gettime`). On macOS Apple Silicon, if `make native` rejects `-march=native` on older Apple Clang, use `make`.

### 2. Synthesize Speech (CLI)

Download a `.vtts` file from [Releases](https://github.com/Linhbhi/viet-tts-c99/releases/tag/v1.0.0), then run:

```bash
./build/vtts viet_tts_v8_q8.vtts "Xin chào Việt Nam! Hôm nay trời mát mẻ và rất đẹp." -s 0 -o out.wav
```

CLI options:

- `-s`, `--speaker <0..4>` — select speaker ID (`0`=Ngọc Lan, `1`=Minh Anh, `2`=Quang Huy, `3`=Thu Hà, `4`=Yến Nhi)
- `-o <path>` — output 16-bit mono WAV path (default: `out.wav`, `-` to skip writing WAV)
- `--speed <float>` — speaking speed multiplier (default: `1.0`)
- `--space-scale <float>` — punctuation pause multiplier (default: `1.0`)
- `--raw-timing` — disable phrase-flow duration rounding
- `--hpf <hz>` — optional Butterworth 2nd-order high-pass filter cutoff in Hz (default: `0`, disabled)
- `--raw <path>` — dump raw `float32` PCM samples

### 3. Run Verification Tests

```bash
make test
```

Runs 4 verification stages: G2P parity (36 Vietnamese test cases across Python and C99), UBSan SIMD/scalar/loader-fuzz/WAV/fade kernel tests, and end-to-end numerical parity + speed benchmarks (`v8` release and `v9`).

---

## Embedding via C API

Public header: [`csrc/vtts.h`](csrc/vtts.h)

```c
#include "vtts.h"
#include <stdlib.h>

int main(void) {
    VttsModel *m = vtts_load_file("viet_tts_v8_q8.vtts");
    if (!m) return 1;

    vtts_set_speaker(m, 0);

    float *pcm = NULL;
    int n_samples = 0;
    if (vtts_synthesize_text(m, "Xin chào các bạn!", 1.0f, &pcm, &n_samples) == 0) {
        VttsInfo info = vtts_get_info(m);
        vtts_write_wav("out.wav", pcm, n_samples, (int)info.sample_rate);
        free(pcm);
    }

    vtts_free(m);
    return 0;
}
```

For WebAssembly or embedded buffers, use `vtts_load_buffer(data, size)` and see [`wasm/vtts_wasm.c`](wasm/vtts_wasm.c) / [`wasm/index.html`](wasm/index.html).

---

## Architecture

1. **Frontend ([`csrc/g2p_vi.c`](csrc/g2p_vi.c)):** Pure C99 UTF-8 NFC/NFD Vietnamese text normalizer (integers up to 12 digits, decimals, `%`, `đ`) and phonemic syllable parser (`Onset + Medial + Nucleus + Coda + Tone`) with fused rounded nuclei (`oa, oă, oe, uâ, uê, uy, uyê, uơ`).
2. **Acoustic & Duration Backbone ([`python/model_v8.py`](python/model_v8.py)):** Token-context ConvNeXt (`3` blocks, `k=5`, `D=128`) → depthwise-separable duration head → length regulator with 4-channel intra-phoneme phase → frame-rate ConvNeXt (`5` blocks, `k=7`, `D=128`) → `192`-ch latent `z_hat` (`~1.45M` total parameters, no flow or transformer self-attention at inference).
3. **Vocoder & PQMF Synthesis:** Speaker-conditioned MB-iSTFTNet with BigVGAN `Snake1d` activations, 2 upsampling stages (`[4, 4]`), 4-band iSTFT (`n_fft=16`, `hop=4`), and a 62-tap Kaiser PQMF synthesis filterbank producing `22,050 Hz` audio.
4. **C99 Runtime ([`csrc/ops.c`](csrc/ops.c), [`csrc/vtts.c`](csrc/vtts.c), [`csrc/istft.c`](csrc/istft.c)):** Memory-mapped `.vtts` loader (`64`-byte aligned tensors), 4-band direct `n_fft=16` iSTFT + 62-tap polyphase PQMF synthesis (plus Radix-2 iSTFT in `istft.c`), persistent spin-wait POSIX pthread pool, and 5 compile-time backends selected via preprocessor macros (`arm64-neon-sdot`, `arm64-neon-i8`, `x86_64-avx2-i8`, `wasm-simd128-i8`, `portable-scalar` — use `make native` on x86-64 to enable AVX2).

---

## Repository Layout

```text
viet-tts-c99/
├── csrc/         # Pure C99 inference engine, G2P, SIMD kernels, iSTFT, CLI
├── wasm/         # WebAssembly bindings and browser offline demo
├── python/       # PyTorch model, distillation training, NumPy reference, .vtts exporter
├── piper_vits/   # Upstream VITS/Piper PyTorch training modules (MIT)
├── tests/        # G2P parity, UBSan kernel/fuzz tests, E2E numerical parity suite
├── demo/         # 5-speaker C99 Q8 sample WAV outputs
├── docs/         # Architecture & distillation notes
├── scripts/      # Colab environment helper script
├── Makefile
└── LICENSE
```

---

## License & Credits

- **License:** Released under the [MIT License](LICENSE).
- **Teacher Model:** Distilled from [`CakeByVPBank/piper-pgl-v4-vi_VN-version39_epoch39`](https://huggingface.co/CakeByVPBank/piper-pgl-v4-vi_VN-version39_epoch39) (257-hour 5-speaker Vietnamese Piper VITS checkpoint, **MIT License**).
- **Training Text Prompts:** [`doof-ferb/infore1_25hours`](https://huggingface.co/datasets/doof-ferb/infore1_25hours) (**CC-BY-4.0**).
- **Upstream Training Modules:** [`piper_vits/`](piper_vits) adapts VITS/Piper PyTorch training utilities from [`rhasspy/piper`](https://github.com/rhasspy/piper) and [`jaywalnut310/vits`](https://github.com/jaywalnut310/vits) (**MIT License**).
- **Research References:**
  - *sanoTTS* (arXiv:2608.21378) — distillation pipeline and edge quantization methodology (independent clean-room implementation).
  - *MB-iSTFT-VITS* (Kawamura et al., ICASSP 2023) — multiband iSTFT + PQMF vocoder design.
  - *BigVGAN* (Lee et al., ICLR 2023) — periodic Snake activations.
  - *Vocos* (Siuzdak, ICLR 2024) — ConvNeXt + iSTFT synthesis paradigm.
  - *VITS2* (Kong et al., Interspeech 2023) — duration and acoustic modeling refinements.
