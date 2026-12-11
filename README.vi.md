[English](README.md) | **Tiếng Việt**

# VietTTS-C99 (`v1.0.0`)

Engine tổng hợp giọng nói tiếng Việt (TTS) 5 giọng đọc chạy hoàn toàn offline, viết bằng **C99 thuần** và không phụ thuộc thư viện ngoài nào ngoài `libc`, `libm` (tùy chọn thêm POSIX `pthreads`).

- **Kích thước binary CLI (đã strip):** `~131 KB` (ARM64 NEON)
- **Kích thước model (5 giọng đọc, 22,050 Hz):** `1.12 MB` (`Q4`) / `1.46 MB` (`Q4Q8`) / `1.71 MB` (`Q8`) / `5.80 MB` (`FP32`)
- **Tốc độ CPU (4 luồng):** `~14.6x–17.9x realtime` (`RTF ~0.056–0.069`) với `viet_tts_v8_q8` (`~15.5x–15.8x` với `q4q8`) — đo trực tiếp trên máy phổ thông **OPPO A15s** (8× ARM Cortex-A53 @ 2.3/1.8 GHz, ARMv8.0-A không có `sdot`, nạp `mmap` ~1–3 ms)
- **Nền tảng hỗ trợ:** Linux/macOS/Android (ARM64 NEON, x86-64 AVX2, scalar chuẩn) và WebAssembly (`wasm32` SIMD128)
- **Tích hợp sẵn G2P tiếng Việt:** Chuẩn hóa UTF-8 NFC/NFD, đọc số/tiền tệ/phần trăm và tách âm tiết trực tiếp bằng C99 (không cần `espeak-ng`)
- **Demo trực tiếp trên trình duyệt (WebAssembly):** [https://linhbhi.github.io/viet-tts-c99/](https://linhbhi.github.io/viet-tts-c99/)

---

## Nghe thử giọng mẫu (Demo)

[![VietTTS-C99 Showcase Banner](demo/demo_preview.gif)](https://github.com/Linhbhi/viet-tts-c99/blob/main/demo/viet-tts-c99-banner.mp4)

> Xem video showcase banner: [`demo/viet-tts-c99-banner.mp4`](https://github.com/Linhbhi/viet-tts-c99/blob/main/demo/viet-tts-c99-banner.mp4) · Video demo đủ 5 giọng đọc: [`demo/viet-tts-c99-demo.mp4`](https://github.com/Linhbhi/viet-tts-c99/blob/main/demo/viet-tts-c99-demo.mp4) · Thử trực tiếp trên trình duyệt: [Live WASM Demo](https://linhbhi.github.io/viet-tts-c99/)

Tất cả các file mẫu dưới đây được tổng hợp trực tiếp bằng `./build/vtts` với model `viet_tts_v8_q8.vtts` (`1.71 MB`, WAV PCM 16-bit mono 22,050 Hz).

| ID | Người đọc | Vùng miền / Giọng | Câu mẫu | Audio |
|---:|---|---|---|---|
| `0` | Ngọc Lan | Nữ miền Bắc | *"Tôi không biết, hôm nay trời mát mẻ và rất đẹp, nhưng tôi vẫn chưa quyết định sẽ đi đâu."* | [spk0_ngoc_lan.wav](demo/spk0_ngoc_lan.wav) |
| `1` | Minh Anh | Nữ miền Bắc | *"Xin chào tất cả mọi người! Hôm nay chúng ta sẽ cùng nhau thử nghiệm giọng nói tiếng Việt."* | [spk1_minh_anh.wav](demo/spk1_minh_anh.wav) |
| `2` | Quang Huy | Nam miền Bắc | *"Trí tuệ nhân tạo chạy thuần bằng ngôn ngữ lập trình, không cần thư viện ngoài, nghe tự nhiên như người thật."* | [spk2_quang_huy.wav](demo/spk2_quang_huy.wav) |
| `3` | Thu Hà | Nữ miền Bắc | *"Nguyễn Hoàng Quân quyết tâm giữ gìn sức khỏe và truyền cảm hứng cho mọi người."* | [spk3_thu_ha.wav](demo/spk3_thu_ha.wav) |
| `4` | Yến Nhi | Nữ miền Nam | *"Chào bạn, tôi là giọng miền Nam, hôm nay thời tiết thành phố rất đẹp và dễ chịu."* | [spk4_yen_nhi.wav](demo/spk4_yen_nhi.wav) |

---

## Tải trọng số Model (Release `v1.0.0`)

Các file trọng số được tách sang mục [GitHub Releases (`v1.0.0`)](https://github.com/Linhbhi/viet-tts-c99/releases/tag/v1.0.0) để giữ repo Git gọn nhẹ.

| File | Định dạng | Dung lượng | Khuyến nghị sử dụng | Link tải |
|---|---|---:|---|---|
| `viet_tts_v8_q8.vtts` | Per-channel INT8 | `1.71 MB` | Cân bằng tốt nhất giữa chất lượng và dung lượng | [Release v1.0.0](https://github.com/Linhbhi/viet-tts-c99/releases/download/v1.0.0/viet_tts_v8_q8.vtts) |
| `viet_tts_v8_q4q8.vtts` | Lai INT4/INT8 | `1.46 MB` | Nhẹ hơn, chạy nhanh trên CPU | [Release v1.0.0](https://github.com/Linhbhi/viet-tts-c99/releases/download/v1.0.0/viet_tts_v8_q4q8.vtts) |
| `viet_tts_v8_q4.vtts` | Group-32 INT4 | `1.12 MB` | Dung lượng tối thiểu (WASM / thiết bị ít bộ nhớ) | [Release v1.0.0](https://github.com/Linhbhi/viet-tts-c99/releases/download/v1.0.0/viet_tts_v8_q4.vtts) |
| `viet_tts_v8_fp32.vtts` | FP32 | `5.80 MB` | Bản gốc chưa lượng tử hóa để đối chiếu | [Release v1.0.0](https://github.com/Linhbhi/viet-tts-c99/releases/download/v1.0.0/viet_tts_v8_fp32.vtts) |
| `vits_v8_ema_infer.npz` | NumPy NPZ (EMA) | `5.83 MB` | Kiểm tra hoặc export lại bằng Python/NumPy | [Release v1.0.0](https://github.com/Linhbhi/viet-tts-c99/releases/download/v1.0.0/vits_v8_ema_infer.npz) |

---

## Benchmark thực tế

Toàn bộ số liệu bên dưới được đo trực tiếp trên **máy phổ thông OPPO A15s** (môi trường Linux PRoot trên Android):

- **Thiết bị:** OPPO A15s (4 GB RAM / `3.7 GiB` khả dụng)
- **CPU:** 8× ARM Cortex-A53 (`0xd03`, ARMv8.0-A: 4 nhân tối đa `2.30 GHz` + 4 nhân tối đa `1.80 GHz`)
- **Backend SIMD:** `arm64-neon-i8` (`asimd` thường — **không có** tập lệnh phần cứng `asimddp` / `sdot`)
- **Câu test (`~4.2s` audio @ 22,050 Hz):** `"Xin chào, tôi là hệ thống tổng hợp tiếng nói tiếng Việt chạy hoàn toàn trên CPU bằng ngôn ngữ C."`

| File model | Định dạng | Dung lượng | 1 Luồng (`VTTS_THREADS=1`) | 4 Luồng (Mặc định) | RTF (4 luồng) | Tốc độ (4 luồng) |
|---|---|---:|---:|---:|---:|---:|
| `viet_tts_v8_q8.vtts` | Per-channel INT8 | `1.71 MB` | `456–500 ms` (`8.4x–9.2x`) | `236–289 ms` | `0.056–0.069` | **`14.6x–17.9x realtime`** |
| `viet_tts_v8_q4q8.vtts` | Lai INT4/INT8 | `1.46 MB` | `535–576 ms` (`7.3x–7.8x`) | `266–272 ms` | `0.063–0.065` | **`15.5x–15.8x realtime`** |
| `viet_tts_v8_q4.vtts` | Group-32 INT4 | `1.12 MB` | `580–626 ms` (`6.7x–7.2x`) | `307–346 ms` | `0.074–0.083` | `12.0x–13.6x realtime` |
| `viet_tts_v8_fp32.vtts` | FP32 | `5.80 MB` | `837 ms` (`5.0x`) | `318 ms` | `0.076` | `13.2x realtime` |

Thời gian nạp file qua `mmap` mất ~`1.0–3.5 ms` (`Q8`/`Q4Q8`). Tốc độ giữa các lần chạy dao động nhẹ do xung nhịp big/LITTLE và nhiệt độ SoC điện thoại.

---

## Bắt đầu nhanh

### 1. Biên dịch

```bash
make          # bản portable (arm64-neon-i8 trên ARM64, portable-scalar trên x86-64) + pthreads
make native   # bản SIMD cho CPU hiện tại (-march=native: bật x86_64-avx2-i8 / arm64-neon-sdot)
make scalar   # tạo bản scalar tham chiếu build/vtts-scalar
make wasm     # tạo build/vtts.js + build/vtts.wasm (cần Emscripten emcc)
```

> **Lưu ý nền tảng:** Trên Windows, hãy biên dịch qua **WSL2** hoặc **MSYS2 MinGW64** (không hỗ trợ MSVC trực tiếp do dùng `pthreads` và `clock_gettime`). Trên macOS Apple Silicon, nếu `make native` báo không hỗ trợ `-march=native` ở bản Apple Clang cũ, hãy dùng `make`.

### 2. Tổng hợp giọng nói (CLI)

Tải file `.vtts` từ mục [Releases](https://github.com/Linhbhi/viet-tts-c99/releases/tag/v1.0.0), sau đó chạy:

```bash
./build/vtts viet_tts_v8_q8.vtts "Xin chào Việt Nam! Hôm nay trời mát mẻ và rất đẹp." -s 0 -o out.wav
```

Các tham số CLI:

- `-s`, `--speaker <0..4>` — chọn giọng đọc (`0`=Ngọc Lan, `1`=Minh Anh, `2`=Quang Huy, `3`=Thu Hà, `4`=Yến Nhi)
- `-o <path>` — đường dẫn file WAV 16-bit mono đầu ra (mặc định: `out.wav`, truyền `-` để bỏ qua ghi file)
- `--speed <float>` — hệ số tốc độ đọc (mặc định: `1.0`)
- `--space-scale <float>` — hệ số nhân khoảng nghỉ dấu câu (mặc định: `1.0`)
- `--raw-timing` — tắt làm tròn duration theo nhịp câu
- `--hpf <hz>` — bộ lọc thông cao Butterworth bậc 2 theo Hz (mặc định: `0`, tắt)
- `--raw <path>` — xuất thêm file PCM `float32` thô

### 3. Chạy bộ kiểm thử đối chiếu

```bash
make test
```

Chạy 4 bước kiểm thử: đối chiếu G2P (36 câu tiếng Việt giữa Python và C99), kiểm tra kernel SIMD/scalar/fuzz loader/WAV/fade với UBSan, và đối chiếu sai số + tốc độ end-to-end (`v8` release và `v9`).

---

## Nhúng qua C API

Header công khai: [`csrc/vtts.h`](csrc/vtts.h)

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

Với WebAssembly hoặc dữ liệu nằm sẵn trong RAM, dùng `vtts_load_buffer(data, size)` — xem mẫu tại [`wasm/vtts_wasm.c`](wasm/vtts_wasm.c) và [`wasm/index.html`](wasm/index.html).

---

## Kiến trúc hệ thống

1. **Xử lý văn bản đầu vào ([`csrc/g2p_vi.c`](csrc/g2p_vi.c)):** Chuẩn hóa UTF-8 NFC/NFD hoàn toàn bằng C99 (đọc số nguyên tới 12 chữ số, số thập phân, `%`, `đ`) và tách âm tiết (`Âm đầu + Âm đệm + Âm chính + Âm cuối + Thanh điệu`), gộp sẵn các vần tròn môi (`oa, oă, oe, uâ, uê, uy, uyê, uơ`).
2. **Mạng Acoustic & Duration ([`python/model_v8.py`](python/model_v8.py)):** Token-context ConvNeXt (`3` block, `k=5`, `D=128`) → dự đoán duration (DW-Sep Conv1D) → bộ điều chỉnh độ dài kèm pha vị trí nội âm vị 4 kênh → Frame-rate ConvNeXt (`5` block, `k=7`, `D=128`) → latent `z_hat` `192` kênh (tổng `~1.45M` tham số, không dùng Flow hay Transformer self-attention khi suy luận).
3. **Vocoder & PQMF:** MB-iSTFTNet điều kiện hóa theo 5 giọng đọc dùng hàm kích hoạt BigVGAN `Snake1d`, 2 tầng upsample (`[4, 4]`), iSTFT 4 băng tần (`n_fft=16`, `hop=4`) và bộ lọc tổng hợp Kaiser PQMF 62-tap xuất âm thanh `22,050 Hz`.
4. **C99 Runtime ([`csrc/ops.c`](csrc/ops.c), [`csrc/vtts.c`](csrc/vtts.c), [`csrc/istft.c`](csrc/istft.c)):** Nạp file `.vtts` qua `mmap` (căn lề `64` byte), iSTFT 4 băng tần (`n_fft=16`) + bộ lọc tổng hợp polyphase PQMF 62-tap (kèm Radix-2 iSTFT trong `istft.c`), thread pool POSIX pthread lai spin-wait, và 5 backend chọn lúc biên dịch (`arm64-neon-sdot`, `arm64-neon-i8`, `x86_64-avx2-i8`, `wasm-simd128-i8`, `portable-scalar` — dùng `make native` trên x86-64 để bật AVX2).

---

## Cấu trúc thư mục

```text
viet-tts-c99/
├── csrc/         # Engine suy luận C99 thuần, G2P, SIMD kernels, iSTFT, CLI
├── wasm/         # Mã nguồn WebAssembly và trang demo offline trên trình duyệt
├── python/       # Mô hình PyTorch, script train chưng cất, bản tham chiếu NumPy, bộ export .vtts
├── piper_vits/   # Các module huấn luyện VITS/Piper (MIT)
├── tests/        # Test đối chiếu G2P, UBSan kernel/fuzz và E2E Python vs C99
├── demo/         # 5 file WAV mẫu cho 5 giọng đọc tạo từ bản C99 Q8
├── docs/         # Tài liệu kiến trúc và quy trình chưng cất
├── scripts/      # Script hỗ trợ thiết lập môi trường Colab
├── Makefile
└── LICENSE
```

---

## Giấy phép & Ghi nhận nguồn (Credits)

- **Giấy phép dự án:** Phát hành theo giấy phép [MIT License](LICENSE).
- **Mô hình Teacher:** Chưng cất từ [`CakeByVPBank/piper-pgl-v4-vi_VN-version39_epoch39`](https://huggingface.co/CakeByVPBank/piper-pgl-v4-vi_VN-version39_epoch39) (checkpoint Piper VITS tiếng Việt 257 giờ, 5 giọng đọc, **MIT License**).
- **Ngữ liệu văn bản huấn luyện:** [`doof-ferb/infore1_25hours`](https://huggingface.co/datasets/doof-ferb/infore1_25hours) (**CC-BY-4.0**).
- **Mã nguồn huấn luyện tham chiếu:** Thư mục [`piper_vits/`](piper_vits) kế thừa một số module PyTorch từ [`rhasspy/piper`](https://github.com/rhasspy/piper) và [`jaywalnut310/vits`](https://github.com/jaywalnut310/vits) (**MIT License**).
- **Tham khảo nghiên cứu:**
  - *sanoTTS* (arXiv:2608.21378) — phương pháp chưng cất và lượng tử hóa cho thiết bị biên (triển khai độc lập từ đầu, không sử dụng mã nguồn GPL).
  - *MB-iSTFT-VITS* (Kawamura et al., ICASSP 2023) — thiết kế vocoder multiband iSTFT + PQMF.
  - *BigVGAN* (Lee et al., ICLR 2023) — hàm kích hoạt tuần hoàn Snake.
  - *Vocos* (Siuzdak, ICLR 2024) — kiến trúc ConvNeXt + iSTFT.
  - *VITS2* (Kong et al., Interspeech 2023) — cải tiến mô hình hóa âm học và trường độ.
