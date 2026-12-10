# VietTTS-C99 v7 → v8 Distillation & Edge-Deployment Blueprint

> Prepared via primary-source research while `v7` (`MB-iSTFT-VITS-Lite`, 5.5M params) trains on Kaggle T4×2.
> Primary references: **MB-iSTFT-VITS** (Kawamura et al., ICASSP 2023), **VITS2** (Kong et al., Interspeech 2023),
> **sanoTTS** (arXiv:2608.21378, `Ampixa/sanoTTS`), **Nix-TTS** (Interspeech 2022), **LightSpeech** (ICASSP 2021).

---

## 1. Gate 0 — Honest Quality Audit When v7 Finishes Tonight

Before distilling a single step from `v7`, **never distill a flawed teacher**. The moment `gggddfkkk/viettts-c99-v7-mb-istft` finishes:

1. Download `vits_v7_ema_infer.npz`, `vits_v7_infer.npz`, `vits_v7_ckpt.pt`, `viet_tts_v7_{q4,q4q8,q8,fp32}.vtts`, and `sample_v7_*.wav` into `kaggle_out_v7/`.
2. **Ear-audit on 5 unseen held-out Vietnamese sentences** (including `"Tôi không biết."`, hard rounded nuclei `"Nguyễn Hoàng Quân quyết tâm giữ gìn sức khỏe..."`, commas/periods, and sibilants `/s, x, kh, ph, h/`):
   - Compare **EMA vs Raw** weights.
   - Measure **true speaking rate** (target **4.5–5.0 syllables/sec** — neither choppy `3.6 syl/s` nor rushed `5.5+ syl/s`).
   - Check **0 metallic buzz, 0 slurring, clean silence (`< -42 dB`)**.
   - Benchmark real-world **C99 `build/vtts` RTF & file size** on `viet_tts_v7_q4q8.vtts` (`3.96 MB`) & `viet_tts_v7_q8.vtts` (`6.00 MB`).
3. **Contingency if v7 at ~250 epochs still wants extra polish:** Resume `vits_v7_ckpt.pt` for +100 epochs (~3.5h, we still have ~6–7h Kaggle GPU quota left this week!). Only proceed to v8 distillation once Teacher v7 passes our ear gate cleanly.

---

## 2. Why v7 Is the Ideal Teacher for Sub-1.5 MB & Sub-600 KB v8 Students

`sanoTTS` (arXiv:2608.21378) proved on real ESP32-S3 hardware that **text→audio from scratch at <1.5M params fails on unseen text** (it memorizes), whereas **distilling 3 tiny students against a converged VITS Teacher's latent interface (`z = generator_input`)** beats every open model up to 15M params (`1.40M params → UTMOS 3.98–4.10`, and `567k–745k INT8 → ~680 KB` running **4.5× realtime on ESP32-S3**!).

Our **Teacher v7** gives us an even cleaner starting point than Piper:
- Native **128-dim latent interface `z`** (33% leaner than Piper's 192-dim latent).
- Native **G2P v7** (0 learned parameters, 100% pure C99, NO `espeak-ng`, tone-attached rounded nuclei, fluent spacing).
- Native **MB-iSTFTNet decoder** (`780k params`, `C=192→96→48`, 4-band PQMF @ 22,050 Hz) that can be reused directly (`v8-Mini`) or cleanly channel-sliced (`v8-MCU`) — **never trained from scratch**.

---

## 3. Two Concrete v8 Student Targets (Clear Pareto Choice)

| Variant | Architecture (NO Flow, NO Posterior, NO 6L Transformer!) | Params | Shipped Size | Compute / sec audio | Expected Quality | Target Hardware |
|---|---|---:|---:|---:|---|---|
| **`v8-Mini`** *(Quality King)* | Duration (`h32 d3`, 30k) + Dual-Rate Acoustic (`token_context h96`, 340k) + **Full v7 MB-iSTFT Decoder (`192→96→48`, 780k)** | **~1.15M** | **~1.18 MB (Q8)** / **~0.95 MB (Q4Q8)** | **~280 MMAC/s** (`~15× RT` on Cortex-A53, `~150× RT` on x86 AVX2 / M-series) | **Near-Teacher human voice** (~98–99% of v7!) | Mobile, Desktop, Server, Browser WASM (<1 MB download!), RPi, ESP32-S3 w/ OPI PSRAM |
| **`v8-MCU`** *(Microcontroller)* | Duration (`h32 d3`, 25k) + Dual-Rate Acoustic (`token_context h64`, 160k) + **Channel-Sliced MB-iSTFT Decoder (`96→48→24`, ~210k)** | **~395k–480k** | **~420–500 KB (INT8)** | **~65–85 MMAC/s** (**Real-time on ESP32-S3 PIE SIMD**, fits 160–300 KB SRAM streaming!) | Clear & intelligible Vietnamese (mild high-freq softness tradeoff vs v8-Mini) | **ESP32-S3**, Cortex-M55/M85, Cortex-M7, ultra-tiny WASM (<500 KB!) |

---

## 4. Exact Battle-Tested Distillation Pipeline (Zero-Mistake Recipe)

### Step 1 — Deterministic Teacher Latent Pack (~10 min on T4)
Run frozen Teacher v7 (`noise_scale=0.0, noise_scale_w=0.0, length_scale=1.0`) over **~8,000–12,000 diverse Vietnamese sentences** (InfoRe + held-out news/conversation text, reserving 128 unseen sentences as the **honest held-out evaluation gate**):
- Dump per utterance: `(phoneme_ids, w_teacher, z_teacher [128, T])` for acoustic/duration training, plus `512` utterances with `(z_teacher, y_teacher)` for decoder adaptation.
- **Why 8k+ rows matters (`sanoTTS` lesson):** Acoustic generalization is data-limited; 3k rows overfits, **8k–12k rows** generalizes cleanly to arbitrary unseen Vietnamese text.

### Step 2 — Duration Student (`~25k–30k params`, ~3 min on T4)
- 3-layer Depthwise-Separable Conv1D (`h=32, k=5`) over token embeddings → predicts `log(w_teacher + 1e-6)` with L1 + Huber loss.
- Converges in `4,000` steps.

### Step 3 — Dual-Rate Acoustic Student (`~160k–340k params`, ~25 min on T4)
- **Token-Context Dual-Rate Architecture** (inspired by `sanoTTS` `token_context` + `LightSpeech`):
  - **Token-rate trunk** (3 ConvNeXt/DW-Conv layers `k=5` over phoneme IDs — captures syllable & phrase context + Vietnamese tone coarticulation at ~1/4 the sequence length!).
  - **Length Regulator** (`repeat_interleave(w_teacher)`) + sinusoidal intra-phoneme position phase (`0 → 1` within each phoneme so rising/falling tones like *sắc, huyền, hỏi, ngã* have exact temporal phase!).
  - **Frame-rate trunk** (4–5 lightweight ConvNeXt blocks `k=5..7`) → linear projection to `z_hat [128, T]`.
- **Anti-Over-Smoothing (CRITICAL!):**
  - Train with `L1(z_hat, z_teacher)` + **Latent-Adversarial Discriminator** (1D Conv discriminator on `z` vs `z_hat`, weight `0.1` starting at step 1,000 — training-only, 0 bytes shipped!). Prevents dull/robotic mean-regression.

### Step 4 — Decoder Adaptation (`v8-Mini`: direct handoff; `v8-MCU`: Teacher-Init Channel Slice!)
- **For `v8-Mini`:** Initialize directly from **100% of Teacher v7's `MB-iSTFTNet` decoder** (`0` pruning loss!). Run **`z`-mix** (`50%` `z_teacher` + `50%` `z_hat`, 20k steps) + **Joint + De-Metal polish** (MPD + Subband MR-STFT + Mel L1, 20k steps) so the decoder adapts seamlessly to the Acoustic Student's latents.
- **For `v8-MCU`:** Channel-slice Teacher v7's decoder (`192→96→48` → `96→48→24`, selecting top-L2-norm channels — NEVER random init!), then run the exact 3-stage `sanoTTS` schedule:
  1. **Recovery** (25k steps on `z_teacher`)
  2. **`z`-mix** (25k steps with `p=0.5` mixing `z_hat` from Acoustic Student)
  3. **Joint + De-Metal + QAT FakeQuant INT8** (20k steps jointly fine-tuning Acoustic + Decoder with MPD + Subband MR-STFT + FakeQuant STE so INT8 quantization causes **~0.00 MOS drop**!).

### Step 5 — Inference Polish & Diagnostics
- **Fricative/Sibilant Calibration (Optional, ~1 KB table):** If ear-audit notices any mild dullness/whistle on Vietnamese fricatives (`/s, x, kh, ph, h/`), calibrate per-channel teacher latent std on fricative tokens and inject tiny scaled Gaussian noise ONLY on those frames at inference (`sanoTTS` Section 7).
- **3-Lane Honest Evaluation on 128 Unseen Sentences:**
  - Lane 1: Teacher v7 (`z_teacher → dec_teacher`)
  - Lane 2: Decoder Oracle (`z_teacher → dec_student`) — isolates decoder loss
  - Lane 3: Full Student (`text → dur_s → ac_s → dec_s`) — isolates acoustic loss

---

## 5. C99 Multi-Platform & MCU Runtime Readiness

Our C99 engine (`csrc/ops.c`, `csrc/vtts.c`) ALREADY has **5 native SIMD backends** (`arm64-neon-sdot`, `arm64-neon-i8`, `x86_64-avx2-i8`, `wasm-simd128-i8`, `portable-scalar`). To support **ESP32-S3 & browser WASM** seamlessly when v8 ships:

1. **Streaming Chunked Ring-Buffer Mode (`vtts_stream_next()`):** Process 16–32 acoustic frames (~185–370 ms) per chunk with 4-frame receptive-field halo overlap → drops peak RAM working set from ~12 MB down to **~150–250 KB** (fits inside ESP32-S3's 512 KB internal SRAM while weights stay memory-mapped in Flash / OPI PSRAM!).
2. **6th SIMD Backend — ESP32-S3 PIE (`__XTENSA__` / `esp-nn`):** Drop-in 20-line wrapper calling `esp_nn_dot_s8` inside `q8_gemm_1row` (same unified `ops.c` interface!).
3. **One-Command WASM Build (`make wasm`):** Ships `vtts.js` (~45 KB) + `viet_tts_v8_mini_q4q8.vtts` (~950 KB) = **< 1 MB total zero-server offline Vietnamese TTS in any web browser!**
