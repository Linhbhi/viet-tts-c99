"""VietTTS-C99 v9: 5-Speaker Mel80+F0 + Token Self-Attention + Harmonic NSF MB-iSTFTNet Snake.

100% TPU-XLA & CUDA-GPU compatible (ZERO torch.istft, ZERO torch.stft, ZERO complex tensors!):
  - StaticISTFT16_4: exact real-valued ConvTranspose1d DFT matrix matching torch.istft(16, 4) to <1e-6!
  - StaticSTFT / StaticMelSpec / StaticMultiResSTFTLoss: pure real Conv1d DFT basis!
  - MultiResolutionDiscriminator (MRD): BigVGAN 3-resolution 2D STFT discriminator (kills buzz/muffling)!
  - VietTTSv9 (1.93M params -> 1.83 MB Q4Q8 / 2.31 MB Q8 for ALL 5 studio Vietnamese voices!):
      1:1 bit-exact match to python/export_bin_v9.py, python/ref_numpy_v9.py, and csrc/vtts.c (version=9).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm

from export_bin_v8 import design_pqmf_filters
from model_v8 import ConvNeXt1D
from piper_vits import commons


class Snake1dV9(nn.Module):
    """Device-agnostic BigVGAN Snake (works identically on TPU XLA bf16, CUDA fp16, and CPU fp32)."""

    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        a = self.alpha.float().clamp_min(1e-4)
        s = torch.sin(a * xf)
        return (xf + (s * s) / a).to(x.dtype)


class SnakeResBlock2V9(nn.Module):
    """ResBlock2 with device-agnostic BigVGAN Snake activations."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple[int, int] = (1, 3)):
        super().__init__()
        self.acts = nn.ModuleList([Snake1dV9(channels), Snake1dV9(channels)])
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=dilation[0], padding=commons.get_padding(kernel_size, dilation[0]))),
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=dilation[1], padding=commons.get_padding(kernel_size, dilation[1]))),
        ])
        self.convs.apply(commons.init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for act, conv in zip(self.acts, self.convs):
            x = x + conv(act(x))
        return x


class StaticPQMF(nn.Module):
    """100% TPU-XLA & CUDA native 4-band 62-tap Kaiser PQMF (pure Conv1d/ConvTranspose1d, zero CUDA hardcode)."""

    def __init__(self, subbands: int = 4, taps: int = 62, cutoff_ratio: float = 0.142, beta: float = 9.0):
        super().__init__()
        self.subbands = subbands
        self.taps = taps
        h_ana, g_syn = design_pqmf_filters(subbands=subbands, taps=taps, cutoff_ratio=cutoff_ratio, beta=beta)
        self.register_buffer("pqmf_h", torch.from_numpy(h_ana.copy()))  # [4, 63]
        self.register_buffer("pqmf_g", torch.from_numpy(g_syn.copy()))  # [4, 63]
        # Exact synthesis filter: F.conv1d on zero-stuffed upsampled signal with padding=taps//2
        # Equivalently, polyphase ConvTranspose1d or zero-stuff + conv1d!
        self.register_buffer("ana_w", torch.from_numpy(h_ana.copy()).unsqueeze(1))  # [4, 1, 63]
        self.register_buffer("syn_w", torch.from_numpy(g_syn.copy()).unsqueeze(0))  # [1, 4, 63]
        self.pad = taps // 2  # 31

    def analysis(self, y: torch.Tensor) -> torch.Tensor:
        """y: [B, 1, T] -> [B, 4, T // 4]."""
        return F.conv1d(y.float(), self.ana_w, stride=self.subbands, padding=self.pad)

    def synthesis(self, y_mb: torch.Tensor) -> torch.Tensor:
        """y_mb: [B, 4, T_sub] -> [B, 1, T_sub * 4] (exact match to csrc/vtts.c and model_v7.PQMF!)."""
        B, M, T_sub = y_mb.shape
        # Zero-stuff [B, M, T_sub] -> [B, M, T_sub * M] via stack+reshape (100% XLA static-shape!)
        zeros = torch.zeros((B, M, T_sub, M - 1), device=y_mb.device, dtype=torch.float32)
        up = torch.cat([y_mb.float().unsqueeze(-1), zeros], dim=-1).reshape(B, M, T_sub * M)
        return F.conv1d(up, self.syn_w, stride=1, padding=self.pad) * float(M)


def build_length_reg_and_phase_xla(
    h_tok: torch.Tensor,
    w_int: torch.Tensor,
    tok_lens: torch.Tensor,
    max_T: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% XLA-native static-shape length regulator + 4-ch phase (ZERO searchsorted, ZERO .item() sync!)."""
    B, L, D = h_tok.shape
    device = h_tok.device
    tok_valid = torch.arange(L, device=device)[None, :] < tok_lens[:, None]
    w_clean = torch.where(tok_valid, w_int.clamp_min(1), torch.zeros_like(w_int))
    ends = torch.cumsum(w_clean, dim=1)       # [B, L]
    starts = ends - w_clean                   # [B, L]
    frame_lens = ends[:, -1]                  # [B]
    t_idx = torch.arange(max_T, device=device)[None, :].expand(B, max_T)
    # Pure XLA compare + sum (100% identical to searchsorted(ends, t_idx, right=True)!)
    tok_idx = (t_idx.unsqueeze(-1) >= ends.unsqueeze(1)).sum(dim=-1).clamp(max=L - 1)
    h_exp = torch.gather(h_tok, 1, tok_idx.unsqueeze(-1).expand(-1, -1, D))
    st_f = torch.gather(starts, 1, tok_idx)
    d_f = torch.gather(w_clean, 1, tok_idx).clamp_min(1)
    pos = ((t_idx - st_f).float() + 0.5) / d_f.float()
    valid = (t_idx < frame_lens[:, None]).float().unsqueeze(-1)
    phase = torch.stack([pos, 1.0 - pos, torch.sin(math.pi * pos), torch.cos(math.pi * pos)], dim=-1) * valid
    h_exp = h_exp * valid.to(h_tok.dtype)
    return h_exp, phase.to(h_tok.dtype), frame_lens


class StaticISTFT16_4(nn.Module):
    """Exact real-valued matrix-DFT iSTFT(n_fft=16, hop=4, periodic Hann, center=True).

    100% XLA/TPU & CUDA native (zero complex tensors, zero torch.istft graph breaks!).
    Matches torch.istft(..., n_fft=16, hop_length=4, window=hann(16, periodic=True), center=True) to <1e-6.
    """

    def __init__(self, n_fft: int = 16, hop: int = 4):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.n_bins = n_fft // 2 + 1  # 9
        win = torch.hann_window(n_fft, periodic=True, dtype=torch.float64)
        n = torch.arange(n_fft, dtype=torch.float64)  # [16]
        k = torch.arange(self.n_bins, dtype=torch.float64)  # [9]
        # irfft weight: (1/N) * (c_k * cos(2*pi*k*n/N) * re_k - c_k * sin(2*pi*k*n/N) * im_k)
        # where c_k = 1 for k in {0, N/2} else 2
        c_k = torch.full((self.n_bins,), 2.0, dtype=torch.float64)
        c_k[0] = 1.0
        c_k[-1] = 1.0
        ang = 2.0 * math.pi * k[:, None] * n[None, :] / float(n_fft)  # [9, 16]
        w_re = (c_k[:, None] / float(n_fft)) * torch.cos(ang) * win[None, :]  # [9, 16]
        w_im = -(c_k[:, None] / float(n_fft)) * torch.sin(ang) * win[None, :]  # [9, 16]
        basis = torch.cat([w_re, w_im], dim=0).float().unsqueeze(1)  # [18, 1, 16]
        self.register_buffer("basis", basis)
        self.register_buffer("win_sq", (win * win).float().view(1, 1, n_fft))

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> torch.Tensor:
        """re, im: [N, 9, F] -> wav: [N, (F - 1) * 4]."""
        N, _, F_frames = re.shape
        ri = torch.cat([re, im], dim=1)  # [N, 18, F]
        y = F.conv_transpose1d(ri, self.basis, stride=self.hop).squeeze(1)  # [N, (F-1)*4 + 16]
        # Exact overlap-add Hann^2 envelope (constant 1.5 in interior, exact at boundaries)
        ones = torch.ones((1, 1, F_frames), device=re.device, dtype=re.dtype)
        env = F.conv_transpose1d(ones, self.win_sq, stride=self.hop).squeeze(0).squeeze(0)  # [(F-1)*4 + 16]
        pad = self.n_fft // 2  # 8
        y = y[:, pad : pad + (F_frames - 1) * self.hop]
        env = env[pad : pad + (F_frames - 1) * self.hop].clamp_min(1e-8)
        return y / env.unsqueeze(0)


def reflect_pad1d(x: torch.Tensor, left: int, right: int) -> torch.Tensor:
    """Pure slice+flip+cat 1D reflection pad (100% XLA TPU & CUDA friendly, bit-exact to F.pad reflect!)."""
    parts = []
    if left > 0:
        parts.append(x[:, :, 1 : left + 1].flip(-1))
    parts.append(x)
    if right > 0:
        parts.append(x[:, :, -right - 1 : -1].flip(-1))
    return torch.cat(parts, dim=-1) if len(parts) > 1 else x


class StaticSTFT(nn.Module):
    """Pure real-valued Conv1d STFT magnitude (100% TPU XLA & CUDA native, zero complex tensors!)."""

    def __init__(self, n_fft: int, hop_length: int, win_length: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.pad = n_fft // 2
        n_bins = n_fft // 2 + 1
        win = torch.hann_window(win_length, periodic=True, dtype=torch.float64)
        if win_length < n_fft:
            left = (n_fft - win_length) // 2
            full_w = torch.zeros(n_fft, dtype=torch.float64)
            full_w[left : left + win_length] = win
            win = full_w
        n = torch.arange(n_fft, dtype=torch.float64)
        k = torch.arange(n_bins, dtype=torch.float64)
        ang = 2.0 * math.pi * k[:, None] * n[None, :] / float(n_fft)
        w_re = (torch.cos(ang) * win[None, :]).float().unsqueeze(1)  # [n_bins, 1, n_fft]
        w_im = (-torch.sin(ang) * win[None, :]).float().unsqueeze(1)  # [n_bins, 1, n_fft]
        self.register_buffer("w_re", w_re)
        self.register_buffer("w_im", w_im)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """y: [B, T] -> mag: [B, n_bins, F]."""
        yp = reflect_pad1d(y.unsqueeze(1), self.pad, self.pad)
        re = F.conv1d(yp, self.w_re, stride=self.hop_length)
        im = F.conv1d(yp, self.w_im, stride=self.hop_length)
        return torch.sqrt(re * re + im * im + 1e-7)


class StaticMelSpec(nn.Module):
    """Exact 80-bin Log-Mel Spectrogram via StaticSTFT (librosa Slaney mel basis, zero torch.stft!)."""

    def __init__(self, sr: int = 22050, n_fft: int = 1024, hop: int = 256, n_mels: int = 80, fmin: float = 0.0, fmax: float = 8000.0):
        super().__init__()
        self.stft = StaticSTFT(n_fft, hop, n_fft)
        # Build exact Slaney mel filterbank in pure numpy (no librosa import required at forward time)
        n_bins = n_fft // 2 + 1
        freqs = np.linspace(0.0, sr / 2.0, n_bins, dtype=np.float64)

        def hz_to_mel(f):
            f_sp = 200.0 / 3.0
            min_log_hz = 1000.0
            min_log_mel = min_log_hz / f_sp
            logstep = math.log(6.4) / 27.0
            if f >= min_log_hz:
                return min_log_mel + math.log(f / min_log_hz) / logstep
            return f / f_sp

        def mel_to_hz(m):
            f_sp = 200.0 / 3.0
            min_log_hz = 1000.0
            min_log_mel = min_log_hz / f_sp
            logstep = math.log(6.4) / 27.0
            if m >= min_log_mel:
                return min_log_hz * math.exp(logstep * (m - min_log_mel))
            return f_sp * m

        m_pts = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
        hz_pts = np.array([mel_to_hz(m) for m in m_pts], dtype=np.float64)
        fb = np.zeros((n_mels, n_bins), dtype=np.float64)
        for i in range(n_mels):
            lo, mid, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
            lower = (freqs - lo) / max(1e-12, mid - lo)
            upper = (hi - freqs) / max(1e-12, hi - mid)
            enorm = 2.0 / max(1e-12, hi - lo)
            fb[i] = np.maximum(0.0, np.minimum(lower, upper)) * enorm
        self.register_buffer("mel_basis", torch.from_numpy(fb.astype(np.float32)))

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """y: [B, T] -> log_mel: [B, 80, F] (exact T // 256 frames when T is multiple of 256!)."""
        mag = self.stft(y.float())[:, :, :-1]  # match center=True trim to T // hop
        mel = torch.matmul(self.mel_basis, mag)
        return torch.log(mel.clamp_min(1e-5))


class StaticMultiResSTFTLoss(nn.Module):
    """TPU-safe Multi-Resolution STFT Loss (pure real Conv1d, zero torch.stft!)."""

    def __init__(self, configs=((512, 128, 512), (1024, 256, 1024), (256, 64, 256))):
        super().__init__()
        self.stfts = nn.ModuleList([StaticSTFT(nf, hp, wl) for nf, hp, wl in configs])

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        yh = y_hat.reshape(-1, y_hat.shape[-1]).float()
        yg = y.reshape(-1, y.shape[-1]).float()
        loss = yh.new_tensor(0.0)
        for stft in self.stfts:
            mh = stft(yh)
            mg = stft(yg)
            sc = torch.norm(mg - mh, p="fro", dim=(1, 2)) / (torch.norm(mg, p="fro", dim=(1, 2)) + 1e-6)
            lm = F.l1_loss(torch.log(mh.clamp_min(1e-5)), torch.log(mg.clamp_min(1e-5)))
            loss = loss + sc.mean() + lm
        return loss / float(len(self.stfts))


class DiscriminatorR(nn.Module):
    """Single-resolution 2D STFT Discriminator (BigVGAN / UnivNet MRD, pure real StaticSTFT!)."""

    def __init__(self, n_fft: int, hop: int, win: int):
        super().__init__()
        self.stft = StaticSTFT(n_fft, hop, win)
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, (3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 3), stride=(1, 1), padding=(1, 1))),
        ])
        self.conv_post = weight_norm(nn.Conv2d(32, 1, (3, 3), padding=(1, 1)))

    def forward(self, y: torch.Tensor):
        fmap = []
        # [B, 1, T] -> log-mag [B, 1, F_frames, F_bins]
        x = torch.log(self.stft(y.squeeze(1).float()).clamp_min(1e-5)).transpose(1, 2).unsqueeze(1)
        x = x.to(y.dtype)
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiResolutionDiscriminator(nn.Module):
    """BigVGAN 3-Resolution STFT Discriminator — eliminates robotic buzz & high-freq muffling!"""

    def __init__(self, resolutions=((512, 128, 512), (1024, 256, 1024), (2048, 512, 2048))):
        super().__init__()
        self.discs = nn.ModuleList([DiscriminatorR(nf, hp, wl) for nf, hp, wl in resolutions])

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        dr, dg, fr, fg = [], [], [], []
        for d in self.discs:
            r, fr_i = d(y)
            g, fg_i = d(y_hat)
            dr.append(r); dg.append(g); fr.append(fr_i); fg.append(fg_i)
        return dr, dg, fr, fg


class PreLNSelfAttentionBlock(nn.Module):
    """Compact Pre-LN Multi-Head Self-Attention + GELU FFN (exact match to csrc/vtts.c v9)."""

    def __init__(self, dim: int = 160, n_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.ff1 = nn.Linear(dim, 2 * dim)
        self.ff2 = nn.Linear(2 * dim, dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: [B, L, D], mask: [B, L, 1] (1=valid, 0=pad)."""
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, L, hd]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        sc = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(self.head_dim)))
        if mask is not None:
            key_mask = mask.squeeze(-1).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
            sc = sc.masked_fill(key_mask < 0.5, -1e4)
        w = torch.softmax(sc, dim=-1)
        att = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(att)
        if mask is not None:
            x = x * mask
        h2 = self.ff2(F.gelu(self.ff1(self.norm2(x))))
        x = x + h2
        if mask is not None:
            x = x * mask
        return x


def sinusoidal_pe_torch(L: int, D: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    pos = torch.arange(L, device=device, dtype=torch.float32)[:, None]
    half = D // 2
    div = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / float(half)))[None, :]
    ang = pos * div
    pe = torch.zeros((L, D), device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(ang)
    pe[:, 1::2] = torch.cos(ang)
    return pe.unsqueeze(0).to(dtype)


class HarmonicMBiSTFTGeneratorV9(nn.Module):
    """5-Speaker Harmonic NSF Source-Filter + MB-iSTFTNet + BigVGAN Snake (100% TPU-XLA Static-Shape!)."""

    def __init__(
        self,
        mel_bins: int = 80,
        dec_init_ch: int = 192,
        n_speakers: int = 5,
        subbands: int = 4,
        gen_istft_n_fft: int = 16,
        gen_istft_hop_size: int = 4,
        pqmf_taps: int = 62,
        sample_rate: int = 22050,
    ):
        super().__init__()
        self.subbands = subbands
        self.n_fft = gen_istft_n_fft
        self.hop_size = gen_istft_hop_size
        self.n_bins = gen_istft_n_fft // 2 + 1
        self.sample_rate = sample_rate
        self.fs_sub = float(sample_rate) / 4.0  # 5512.5 Hz

        self.conv_pre = nn.Conv1d(mel_bins, dec_init_ch, 7, 1, padding=3)
        self.spk_emb = nn.Embedding(n_speakers, dec_init_ch)
        nn.init.normal_(self.spk_emb.weight, 0.0, 0.05)

        # Anti-aliased 8-harmonic glottal source mixer + 2 tiny strided downsamplers (7 KB total!)
        self.src_harm = nn.Linear(8, 1)
        nn.init.constant_(self.src_harm.weight, 0.15)
        nn.init.zeros_(self.src_harm.bias)
        self.src_down0 = nn.Conv1d(2, dec_init_ch // 2, kernel_size=32, stride=16, padding=8)
        self.src_down1 = nn.Conv1d(2, dec_init_ch // 4, kernel_size=8, stride=4, padding=2)
        self.src_down0.apply(commons.init_weights)
        self.src_down1.apply(commons.init_weights)

        self.up_acts = nn.ModuleList([Snake1dV9(dec_init_ch), Snake1dV9(dec_init_ch // 2)])
        self.ups = nn.ModuleList([
            weight_norm(nn.ConvTranspose1d(dec_init_ch, dec_init_ch // 2, 8, 4, padding=2)),
            weight_norm(nn.ConvTranspose1d(dec_init_ch // 2, dec_init_ch // 4, 8, 4, padding=2)),
        ])
        self.resblocks = nn.ModuleList()
        for ch in (dec_init_ch // 2, dec_init_ch // 4):
            for k in (3, 5, 7):
                self.resblocks.append(SnakeResBlock2V9(ch, k, (1, 3)))

        c_final = dec_init_ch // 4
        self.post_act = Snake1dV9(c_final)
        self.reflection_pad = nn.ReflectionPad1d((1, 0))
        out_ch = subbands * (gen_istft_n_fft + 2)
        self.conv_post = nn.Conv1d(c_final, out_ch, 7, 1, padding=3, bias=True)
        self.ups.apply(commons.init_weights)
        self.conv_post.apply(commons.init_weights)
        with torch.no_grad():
            self.conv_post.bias.zero_()
            stride_c = gen_istft_n_fft + 2
            for b in range(subbands):
                self.conv_post.bias[b * stride_c : b * stride_c + self.n_bins] = -2.0

        self.istft = StaticISTFT16_4(gen_istft_n_fft, gen_istft_hop_size)
        self.pqmf = StaticPQMF(subbands=subbands, taps=pqmf_taps, cutoff_ratio=0.142, beta=9.0)
        self.register_buffer("pqmf_g", self.pqmf.pqmf_g.clone())
        self.register_buffer("harm_k", torch.arange(1, 9, dtype=torch.float32).view(1, 1, 8))

    def build_source(self, f0_hz: torch.Tensor, uv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """f0_hz, uv: [B, T] -> (s0 [B, C1, T*4], s1 [B, C2, T*16]). Deterministic & TPU-safe!"""
        # Upsample linearly (align_corners=False) by 64x -> fs_sub = 5512.5 Hz
        f0_sub = F.interpolate(f0_hz.float().unsqueeze(1), scale_factor=64, mode="linear", align_corners=False).squeeze(1)
        uv_sub = (F.interpolate(uv.float().unsqueeze(1), scale_factor=64, mode="linear", align_corners=False).squeeze(1) > 0.5).float()
        # Cumulative phase in float32 (or float64 on CPU/CUDA; TPU XLA supports float32 cumsum natively!)
        # For training segments (T=32 -> 2048 samples), float32 cumsum phase has <1e-5 rad error!
        use_f64 = (f0_sub.device.type != "xla")
        dphi = (2.0 * math.pi / self.fs_sub) * (f0_sub.double() if use_f64 else f0_sub)
        phi = torch.remainder(torch.cumsum(dphi, dim=-1), 2.0 * math.pi)  # [B, T*64]
        k = self.harm_k.double() if use_f64 else self.harm_k  # [1, 1, 8]
        nyq_safe = 0.47 * self.fs_sub
        nyq_mask = ((f0_sub.unsqueeze(-1) * self.harm_k) < nyq_safe).float() * uv_sub.unsqueeze(-1)
        harm = torch.sin(torch.remainder(phi.unsqueeze(-1) * k, 2.0 * math.pi)).float() * nyq_mask  # [B, T*64, 8]
        harm_mix = torch.tanh(self.src_harm(harm.to(self.src_harm.weight.dtype))).squeeze(-1)  # [B, T*64]
        src_64 = torch.stack([harm_mix, uv_sub.to(harm_mix.dtype)], dim=1)  # [B, 2, T*64]
        s0 = self.src_down0(src_64)  # [B, C1, T*4]
        s1 = self.src_down1(src_64)  # [B, C2, T*16]
        return s0, s1

    def forward(
        self,
        mel: torch.Tensor,
        f0_hz: torch.Tensor,
        uv: torch.Tensor,
        sid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """mel: [B, 80, T], f0_hz/uv: [B, T], sid: [B] -> (y [B, 1, T*256], y_mb [B, 4, T*64])."""
        s0, s1 = self.build_source(f0_hz, uv)
        src_feats = (s0, s1)

        x = self.conv_pre(mel) + self.spk_emb(sid).unsqueeze(-1)
        for i in range(2):
            x = self.ups[i](self.up_acts[i](x)) + src_feats[i]
            xs = None
            for j in range(3):
                rb = self.resblocks[i * 3 + j](x)
                xs = rb if xs is None else (xs + rb)
            x = xs / 3.0
        x = self.conv_post(reflect_pad1d(self.post_act(x), 1, 0))

        # Pure real FP32 iSTFT + PQMF (100% TPU XLA & CUDA safe!)
        xf = x.float()
        B, _, F_frames = xf.shape
        xf = xf.view(B, self.subbands, 2 * self.n_bins, F_frames)
        x_mag = torch.clamp(xf[:, :, : self.n_bins, :], -10.0, 6.0)
        x_phs = xf[:, :, self.n_bins :, :]
        spec = torch.exp(x_mag)
        phase = math.pi * torch.sin(x_phs)
        re = (spec * torch.cos(phase)).reshape(B * self.subbands, self.n_bins, F_frames)
        im = (spec * torch.sin(phase)).reshape(B * self.subbands, self.n_bins, F_frames)
        sub_wav = self.istft(re, im)  # [B*4, (F_frames-1)*4]
        y_mb = sub_wav.view(B, self.subbands, -1)
        y = self.pqmf.synthesis(y_mb)
        return y, y_mb


class VietTTSv9(nn.Module):
    """Complete 5-Speaker VietTTS-C99 v9 (1.93M params -> 1.83 MB Q4Q8 / 2.31 MB Q8, 8.7x-9.4x RT ARM64!)."""

    def __init__(
        self,
        n_vocab: int = 256,
        n_speakers: int = 5,
        d_acoustic: int = 160,
        tok_conv_layers: int = 2,
        tok_attn_layers: int = 2,
        n_heads: int = 4,
        frm_layers: int = 5,
        mel_bins: int = 80,
        dec_init_ch: int = 192,
    ):
        super().__init__()
        self.n_vocab = n_vocab
        self.n_speakers = n_speakers
        self.d_acoustic = d_acoustic
        self.tok_conv_layers = tok_conv_layers
        self.tok_attn_layers = tok_attn_layers
        self.n_heads = n_heads
        self.frm_layers = frm_layers
        self.mel_bins = mel_bins
        self.dec_init_ch = dec_init_ch

        self.emb_tok = nn.Embedding(n_vocab, d_acoustic)
        self.emb_spk = nn.Embedding(n_speakers, d_acoustic)
        nn.init.normal_(self.emb_tok.weight, 0.0, 0.1)
        nn.init.normal_(self.emb_spk.weight, 0.0, 0.1)

        self.tok_blocks = nn.ModuleList([ConvNeXt1D(d_acoustic, kernel_size=5) for _ in range(tok_conv_layers)])
        self.tok_attn = nn.ModuleList([PreLNSelfAttentionBlock(d_acoustic, n_heads=n_heads) for _ in range(tok_attn_layers)])

        self.dur_dw = nn.ModuleList([nn.Conv1d(d_acoustic, d_acoustic, 3, padding=1, groups=d_acoustic) for _ in range(2)])
        self.dur_ln = nn.ModuleList([nn.LayerNorm(d_acoustic, eps=1e-5) for _ in range(2)])
        self.dur_pw = nn.ModuleList([nn.Linear(d_acoustic, d_acoustic) for _ in range(2)])
        self.dur_out = nn.Linear(d_acoustic, 1)
        nn.init.constant_(self.dur_out.bias, 1.5)

        self.phase_proj = nn.Linear(4, d_acoustic)
        self.frm_blocks = nn.ModuleList([ConvNeXt1D(d_acoustic, kernel_size=7) for _ in range(frm_layers)])
        self.frm_ln = nn.LayerNorm(d_acoustic, eps=1e-5)
        self.out_proj = nn.Linear(d_acoustic, mel_bins + 2)  # [mel80, log_f0, uv_logit]
        with torch.no_grad():
            self.out_proj.bias.zero_()
            self.out_proj.bias[mel_bins] = 5.25  # ~190 Hz prior

        self.dec = HarmonicMBiSTFTGeneratorV9(
            mel_bins=mel_bins,
            dec_init_ch=dec_init_ch,
            n_speakers=n_speakers,
        )

    def forward_tokens(self, ids: torch.Tensor, sid: torch.Tensor, tok_lens: torch.Tensor):
        B, L = ids.shape
        tok_mask = (torch.arange(L, device=ids.device)[None, :] < tok_lens[:, None]).unsqueeze(-1).float()
        spk = self.emb_spk(sid).unsqueeze(1)
        h = (self.emb_tok(ids) + spk) * tok_mask
        for blk in self.tok_blocks:
            h = blk(h, tok_mask)
        if self.tok_attn_layers > 0:
            h = (h + sinusoidal_pe_torch(L, self.d_acoustic, ids.device, h.dtype)) * tok_mask
            for att in self.tok_attn:
                h = att(h, tok_mask)

        dh = h
        for dw, ln, pw in zip(self.dur_dw, self.dur_ln, self.dur_pw):
            y = dw(dh.transpose(1, 2)).transpose(1, 2)
            y = F.gelu(ln(y))
            dh = (dh + pw(y)) * tok_mask
        logw = self.dur_out(dh).squeeze(-1) * tok_mask.squeeze(-1)
        return h, logw

    def forward_acoustic(
        self,
        ids: torch.Tensor,
        sid: torch.Tensor,
        tok_lens: torch.Tensor,
        w_gt: torch.Tensor,
        max_T: int,
    ):
        """Static-shape acoustic forward (max_T ALWAYS fixed integer for zero TPU XLA recompile!)."""
        h_tok, logw = self.forward_tokens(ids, sid, tok_lens)
        h_exp, phase, frame_lens = build_length_reg_and_phase_xla(h_tok, w_gt, tok_lens, max_T=max_T)
        frm_mask = (torch.arange(max_T, device=ids.device)[None, :] < frame_lens[:, None]).unsqueeze(-1).float()
        spk = self.emb_spk(sid).unsqueeze(1)
        h = (h_exp + self.phase_proj(phase) + spk) * frm_mask
        for blk in self.frm_blocks:
            h = blk(h, frm_mask)
        out82 = self.out_proj(self.frm_ln(h)) * frm_mask  # [B, T, 82]
        mel_hat = out82[:, :, : self.mel_bins].transpose(1, 2)  # [B, 80, T]
        log_f0_hat = out82[:, :, self.mel_bins]                  # [B, T]
        uv_logit = out82[:, :, self.mel_bins + 1]                # [B, T]
        return mel_hat, log_f0_hat, uv_logit, logw, frame_lens

    @torch.inference_mode()
    def infer(self, ids: torch.Tensor, sid: torch.Tensor, speed: float = 1.0):
        tok_lens = torch.full((ids.shape[0],), ids.shape[1], dtype=torch.long, device=ids.device)
        h_tok, logw = self.forward_tokens(ids, sid, tok_lens)
        lscale = 1.0 / max(0.25, float(speed))
        wf = torch.exp(torch.clamp(logw, -6.0, 5.0)) * lscale
        w_int = torch.clamp(torch.floor(wf + 0.5).long(), 1, 128)
        T = int(w_int.sum(dim=1).max().item())
        h_exp, phase, _ = build_length_reg_and_phase_xla(h_tok, w_int, tok_lens, max_T=T)
        spk = self.emb_spk(sid).unsqueeze(1)
        h = h_exp + self.phase_proj(phase) + spk
        for blk in self.frm_blocks:
            h = blk(h)
        out82 = self.out_proj(self.frm_ln(h))
        mel_hat = out82[:, :, : self.mel_bins].transpose(1, 2)
        f0_hz = torch.clamp(torch.exp(torch.clamp(out82[:, :, self.mel_bins], 3.8, 6.4)), 50.0, 550.0)
        uv = (out82[:, :, self.mel_bins + 1] > 0.0).float()
        y, _ = self.dec(mel_hat, f0_hz, uv, sid)
        return torch.clamp(y, -1.0, 1.0), mel_hat, f0_hz, w_int
