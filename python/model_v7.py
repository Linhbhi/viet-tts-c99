"""VietTTS-C99 v7: MB-iSTFT-VITS-Lite (ICASSP 2023 Kawamura et al. + VITS2 Noisy-MAS).

Exact PyTorch model matching csrc/vtts.c (version=7) and python/export_bin_v7.py 1:1:
  - TextEncoder:   6 layers, D=128, F=384, 2 heads, rel-pos window=4, FFN k=3
  - SDP:           D=128, 3 DDSConv + 3 ConvFlow + Affine
  - Flow:          4 coupling layers x 3 WaveNet layers, D=128, k=5
  - PosteriorEnc:  16 WaveNet layers, D=128 (training-only, stripped at export)
  - MB-iSTFTNet:   C_init=192, ups=[4,4] (uk=[8,8]), 6 ResBlock2 (k=[3,5,7], dil=[1,3]),
                   ReflectionPad1d((1,0)) + conv_post(48->72, k=7),
                   4-band iSTFT(n_fft=16, hop=4) + 62-tap Kaiser PQMF (22,050 Hz)
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import remove_weight_norm, weight_norm

from export_bin_v7 import design_pqmf_filters
from piper_vits import commons, modules, monotonic_align
from piper_vits.models import (
    PosteriorEncoder,
    ResidualCouplingBlock,
    StochasticDurationPredictor,
    TextEncoder,
)


class PQMF(nn.Module):
    """Fixed analytical 62-tap Kaiser-windowed 4-band PQMF (verified 59.85 dB PR SNR)."""

    def __init__(self, subbands: int = 4, taps: int = 62, cutoff_ratio: float = 0.142, beta: float = 9.0):
        super().__init__()
        self.subbands = subbands
        self.taps = taps
        h_ana, g_syn = design_pqmf_filters(subbands=subbands, taps=taps, cutoff_ratio=cutoff_ratio, beta=beta)
        # h_ana, g_syn: [K, M+1]
        self.register_buffer("analysis_filter", torch.from_numpy(h_ana).unsqueeze(1))   # [K, 1, M+1]
        self.register_buffer("synthesis_filter", torch.from_numpy(g_syn).unsqueeze(0))  # [1, K, M+1]
        self.register_buffer("pqmf_g", torch.from_numpy(g_syn))                         # [K, M+1] for export
        self.pad_fn = nn.ConstantPad1d(taps // 2, 0.0)

    def analysis(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 1, T] -> [B, K, T // K] (exact FP32)."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.conv1d(self.pad_fn(x.float()), self.analysis_filter, stride=self.subbands)

    def synthesis(self, x: torch.Tensor) -> torch.Tensor:
        """[B, K, T_sub] -> [B, 1, T_sub * K] (exact FP32 matching csrc/vtts.c)."""
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            B, K, T_sub = xf.shape
            up = torch.zeros(B, K, T_sub * K, device=xf.device, dtype=torch.float32)
            up[:, :, 0::K] = xf * float(K)
            return F.conv1d(self.pad_fn(up), self.synthesis_filter)


class MultibandISTFTGenerator(nn.Module):
    """MB-iSTFTNet generator (ICASSP 2023): 2 upsample stages [4,4] + 4-band iSTFT(16,4) + PQMF."""

    def __init__(
        self,
        initial_channel: int = 128,
        upsample_initial_channel: int = 192,
        upsample_rates: tuple[int, ...] = (4, 4),
        upsample_kernel_sizes: tuple[int, ...] = (8, 8),
        resblock_kernel_sizes: tuple[int, ...] = (3, 5, 7),
        resblock_dilation_sizes: tuple[tuple[int, ...], ...] = ((1, 3), (1, 3), (1, 3)),
        subbands: int = 4,
        gen_istft_n_fft: int = 16,
        gen_istft_hop_size: int = 4,
        pqmf_taps: int = 62,
    ):
        super().__init__()
        self.LRELU_SLOPE = 0.1
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.subbands = subbands
        self.n_fft = gen_istft_n_fft
        self.hop_size = gen_istft_hop_size
        self.n_bins = gen_istft_n_fft // 2 + 1

        self.conv_pre = nn.Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        upsample_initial_channel // (2 ** i),
                        upsample_initial_channel // (2 ** (i + 1)),
                        k,
                        u,
                        padding=(k - u) // 2,
                    )
                )
            )

        self.resblocks = nn.ModuleList()
        ch = upsample_initial_channel
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(modules.ResBlock2(ch, k, d))

        self.reflection_pad = nn.ReflectionPad1d((1, 0))
        out_ch = subbands * (gen_istft_n_fft + 2)  # 4 * 18 = 72
        self.conv_post = nn.Conv1d(ch, out_ch, 7, 1, padding=3, bias=True)
        self.ups.apply(commons.init_weights)
        self.conv_post.apply(commons.init_weights)
        # Mild negative bias on log-magnitude channels prevents huge initial exp() spikes
        with torch.no_grad():
            self.conv_post.bias.zero_()
            stride_c = gen_istft_n_fft + 2
            for b in range(subbands):
                self.conv_post.bias[b * stride_c : b * stride_c + self.n_bins] = -2.0

        self.register_buffer("hann_win", torch.hann_window(gen_istft_n_fft, periodic=True))
        self.pqmf = PQMF(subbands=subbands, taps=pqmf_taps, cutoff_ratio=0.142, beta=9.0)
        self.register_buffer("pqmf_g", self.pqmf.pqmf_g.clone())

    def forward(self, x: torch.Tensor, g: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        del g
        x = self.conv_pre(x)
        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, self.LRELU_SLOPE)
            x = up(x)
            xs = None
            for j in range(self.num_kernels):
                rb = self.resblocks[i * self.num_kernels + j](x)
                xs = rb if xs is None else (xs + rb)
            x = xs / float(self.num_kernels)

        x = F.leaky_relu(x)  # slope=0.01 (matches Piper/HiFi-GAN & csrc/vtts.c)
        x = self.reflection_pad(x)
        x = self.conv_post(x)  # [B, 72, T16 + 1]

        # Strictly FP32 for exp / sin / iSTFT / PQMF (zero FP16 NaN risk on T4!)
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            B, _, F_frames = xf.shape
            # [B, subbands, 2 * n_bins, F_frames]
            xf = xf.view(B, self.subbands, 2 * self.n_bins, F_frames)
            x_mag = torch.clamp(xf[:, :, : self.n_bins, :], -10.0, 6.0)
            x_phs = xf[:, :, self.n_bins :, :]
            spec = torch.exp(x_mag)
            phase = math.pi * torch.sin(x_phs)
            re = spec * torch.cos(phase)
            im = spec * torch.sin(phase)
            stft_c = torch.complex(re, im).reshape(B * self.subbands, self.n_bins, F_frames)
            sub_wav = torch.istft(
                stft_c,
                n_fft=self.n_fft,
                hop_length=self.hop_size,
                win_length=self.n_fft,
                window=self.hann_win,
                center=True,
                normalized=False,
                return_complex=False,
            )  # [B * subbands, 4 * T16]
            y_mb = sub_wav.view(B, self.subbands, -1)
            y = self.pqmf.synthesis(y_mb)  # [B, 1, 16 * T16]
            return y, y_mb

    def remove_weight_norm(self) -> None:
        for l in self.ups:
            remove_weight_norm(l)
        for l in self.resblocks:
            l.remove_weight_norm()


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution STFT loss on PQMF subbands (Kawamura et al., ICASSP 2023)."""

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (384, 683, 171),
        hop_sizes: tuple[int, ...] = (30, 60, 10),
        win_lengths: tuple[int, ...] = (150, 300, 60),
    ):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        for i, wl in enumerate(win_lengths):
            self.register_buffer(f"win_{i}", torch.hann_window(wl))

    def _stft_mag(self, x: torch.Tensor, n_fft: int, hop: int, wl: int, win: torch.Tensor) -> torch.Tensor:
        x_stft = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=wl, window=win, return_complex=True)
        return torch.sqrt(torch.clamp(x_stft.real ** 2 + x_stft.imag ** 2, min=1e-7))

    def forward(self, y_mb_hat: torch.Tensor, y_mb: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            yh = y_mb_hat.float().reshape(-1, y_mb_hat.shape[-1])
            yt = y_mb.float().reshape(-1, y_mb.shape[-1])
            sc_loss = 0.0
            mag_loss = 0.0
            for i, (fs, hs, wl) in enumerate(zip(self.fft_sizes, self.hop_sizes, self.win_lengths)):
                win = getattr(self, f"win_{i}")
                mh = self._stft_mag(yh, fs, hs, wl, win)
                mt = self._stft_mag(yt, fs, hs, wl, win)
                sc = torch.norm(mt - mh, p="fro", dim=(-2, -1)) / (torch.norm(mt, p="fro", dim=(-2, -1)) + 1e-7)
                sc_loss = sc_loss + sc.mean()
                mag_loss = mag_loss + F.l1_loss(torch.log(mh), torch.log(mt))
            return (sc_loss + mag_loss) / float(len(self.fft_sizes))


class SynthesizerTrnV7(nn.Module):
    """VietTTS-C99 v7 End-to-End MB-iSTFT-VITS-Lite (~5.50M infer params)."""

    def __init__(
        self,
        n_vocab: int = 256,
        spec_channels: int = 513,
        segment_size: int = 32,
        inter_channels: int = 128,
        hidden_channels: int = 128,
        filter_channels: int = 384,
        n_heads: int = 2,
        n_layers: int = 6,
        kernel_size: int = 3,
        p_dropout: float = 0.1,
    ):
        super().__init__()
        self.n_vocab = n_vocab
        self.spec_channels = spec_channels
        self.segment_size = segment_size
        self.inter_channels = inter_channels
        self.hidden_channels = hidden_channels
        self.filter_channels = filter_channels

        self.enc_p = TextEncoder(
            n_vocab,
            inter_channels,
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers,
            kernel_size,
            p_dropout,
        )
        self.dec = MultibandISTFTGenerator(
            initial_channel=inter_channels,
            upsample_initial_channel=192,
            upsample_rates=(4, 4),
            upsample_kernel_sizes=(8, 8),
            resblock_kernel_sizes=(3, 5, 7),
            resblock_dilation_sizes=((1, 3), (1, 3), (1, 3)),
            subbands=4,
            gen_istft_n_fft=16,
            gen_istft_hop_size=4,
            pqmf_taps=62,
        )
        self.enc_q = PosteriorEncoder(
            spec_channels,
            inter_channels,
            hidden_channels,
            5,
            1,
            16,
            gin_channels=0,
        )
        self.flow = ResidualCouplingBlock(
            inter_channels,
            hidden_channels,
            5,
            1,
            3,  # 3 WaveNet layers per coupling (4 couplings)
            n_flows=4,
            gin_channels=0,
        )
        self.dp = StochasticDurationPredictor(
            hidden_channels,
            hidden_channels,  # 128!
            3,
            0.5,
            4,
            gin_channels=0,
        )

    def forward(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor,
        y: torch.Tensor,
        y_lengths: torch.Tensor,
        mas_noise_scale: float = 0.0,
    ):
        x, m_p, logs_p, x_mask = self.enc_p(x, x_lengths)
        z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=None)
        z_p = self.flow(z, y_mask, g=None)

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            logs_p_f = logs_p.float()
            m_p_f = m_p.float()
            z_p_f = z_p.float()
            s_p_sq_r = torch.exp(-2.0 * logs_p_f)
            neg_cent1 = torch.sum(-0.5 * math.log(2.0 * math.pi) - logs_p_f, [1], keepdim=True)
            neg_cent2 = torch.matmul(-0.5 * (z_p_f ** 2).transpose(1, 2), s_p_sq_r)
            neg_cent3 = torch.matmul(z_p_f.transpose(1, 2), (m_p_f * s_p_sq_r))
            neg_cent4 = torch.sum(-0.5 * (m_p_f ** 2) * s_p_sq_r, [1], keepdim=True)
            neg_cent = neg_cent1 + neg_cent2 + neg_cent3 + neg_cent4

            # VITS2 Noisy-MAS exploration during early epochs
            if mas_noise_scale > 0.0:
                eps_mas = torch.randn_like(neg_cent) * float(mas_noise_scale)
                neg_cent = neg_cent + eps_mas * torch.std(neg_cent, dim=(1, 2), keepdim=True).clamp_min(1e-4)

            attn_mask = torch.unsqueeze(x_mask.float(), 2) * torch.unsqueeze(y_mask.float(), -1)
            attn = monotonic_align.maximum_path(neg_cent, attn_mask.squeeze(1)).unsqueeze(1).detach().to(m_p.dtype)

        w = attn.sum(2)
        l_length = self.dp(x, x_mask, w, g=None) / torch.sum(x_mask)

        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)

        z_slice, ids_slice = commons.rand_slice_segments(z, y_lengths, self.segment_size)
        o, o_mb = self.dec(z_slice, g=None)
        return o, o_mb, l_length, attn, ids_slice, x_mask, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q)

    @torch.inference_mode()
    def infer(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor,
        noise_scale: float = 0.45,
        length_scale: float = 1.0,
        noise_scale_w: float = 0.25,
        max_len: Optional[int] = None,
    ):
        x_enc, m_p, logs_p, x_mask = self.enc_p(x, x_lengths)
        logw = self.dp(x_enc, x_mask, g=None, reverse=True, noise_scale=noise_scale_w)
        w = torch.exp(torch.clamp(logw, -10.0, 6.0)) * x_mask * length_scale
        # Exact unbiased rounding matching csrc/vtts.c (no ceil inflation!)
        w_int = torch.floor(w + 0.5)
        non_blank = (x != 0).unsqueeze(1).to(w_int.dtype) * x_mask
        w_int = torch.where((non_blank > 0.5) & (w_int < 1.0), torch.ones_like(w_int), w_int)
        w_int = torch.clamp(w_int, 0.0, 128.0)

        y_lengths = torch.clamp_min(torch.sum(w_int, [1, 2]), 1).long()
        y_mask = torch.unsqueeze(commons.sequence_mask(y_lengths, y_lengths.max()), 1).type_as(x_mask)
        attn_mask = torch.unsqueeze(x_mask, 2) * torch.unsqueeze(y_mask, -1)
        attn = commons.generate_path(w_int, attn_mask)

        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)

        z_p = m_p + torch.randn_like(m_p) * torch.exp(torch.clamp(logs_p, -10.0, 6.0)) * noise_scale
        z = self.flow(z_p, y_mask, g=None, reverse=True)
        o, o_mb = self.dec((z * y_mask)[:, :, :max_len], g=None)
        return torch.clamp(o, -1.0, 1.0), o_mb, attn, y_mask
