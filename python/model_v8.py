"""VietTTS-C99 v8: 5-Speaker Distilled Dual-Rate ConvNeXt + MB-iSTFTNet BigVGAN-Snake.

Exact PyTorch model matching python/export_bin_v8.py and csrc/vtts.c (version=8) 1:1:
  - NO Flow, NO PosteriorEncoder, NO 6-layer Self-Attention Transformer!
  - Multi-speaker (5 studio Vietnamese voices from 257h CakeByVPBank MIT Teacher):
      0=Ngoc Lan (North F), 1=Minh Anh (North F), 2=Quang Huy (North M),
      3=Thu Ha (North F),   4=Yen Nhi (South F)
  - Supports v8-Studio (D_a=128, C_dec=192 -> 1.46 MB Q4Q8), v8-Mini (1.04 MB), v8-MCU (0.65 MB).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import remove_weight_norm, weight_norm

from export_bin_v8 import design_pqmf_filters
from piper_vits import commons


class PQMF(nn.Module):
    """Fixed analytical 62-tap Kaiser-windowed 4-band PQMF (verified 59.85 dB PR SNR)."""

    def __init__(self, subbands: int = 4, taps: int = 62, cutoff_ratio: float = 0.142, beta: float = 9.0):
        super().__init__()
        self.subbands = subbands
        self.taps = taps
        h_ana, g_syn = design_pqmf_filters(subbands=subbands, taps=taps, cutoff_ratio=cutoff_ratio, beta=beta)
        self.register_buffer("analysis_filter", torch.from_numpy(h_ana).unsqueeze(1))
        self.register_buffer("synthesis_filter", torch.from_numpy(g_syn).unsqueeze(0))
        self.register_buffer("pqmf_g", torch.from_numpy(g_syn))
        self.pad_fn = nn.ConstantPad1d(taps // 2, 0.0)

    def analysis(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            return F.conv1d(self.pad_fn(x.float()), self.analysis_filter, stride=self.subbands)

    def synthesis(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            B, K, T_sub = xf.shape
            up = torch.zeros(B, K, T_sub * K, device=xf.device, dtype=torch.float32)
            up[:, :, 0::K] = xf * float(K)
            return F.conv1d(self.pad_fn(up), self.synthesis_filter)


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


class Snake1d(nn.Module):
    """BigVGAN Snake activation: x + (1 / alpha) * sin^2(alpha * x), exact match to csrc/vtts.c."""

    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            a = self.alpha.float().clamp_min(1e-4)
            s = torch.sin(a * xf)
            return (xf + (s * s) / a).to(x.dtype)


class ConvNeXt1D(nn.Module):
    """Lightweight 1D ConvNeXt block with LayerScale (dwconv -> LN -> PW1 -> GELU -> PW2 -> gamma)."""

    def __init__(self, dim: int, kernel_size: int = 5):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.pwconv1 = nn.Linear(dim, dim * 2)
        self.pwconv2 = nn.Linear(dim * 2, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: [B, T, D], optional mask: [B, T, 1]."""
        res = x
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        h = F.gelu(self.pwconv1(h))
        h = self.pwconv2(h)
        out = res + h * self.gamma
        if mask is not None:
            out = out * mask
        return out


class SnakeResBlock2(nn.Module):
    """ResBlock2 with BigVGAN Snake activations (k in {3,5,7}, dilations=(1,3))."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple[int, int] = (1, 3)):
        super().__init__()
        self.acts = nn.ModuleList([Snake1d(channels), Snake1d(channels)])
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=dilation[0], padding=commons.get_padding(kernel_size, dilation[0]))),
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=dilation[1], padding=commons.get_padding(kernel_size, dilation[1]))),
        ])
        self.convs.apply(commons.init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for act, conv in zip(self.acts, self.convs):
            xt = conv(act(x))
            x = x + xt
        return x

    def remove_weight_norm(self) -> None:
        for c in self.convs:
            remove_weight_norm(c)


class MultibandISTFTGeneratorV8(nn.Module):
    """5-Speaker MB-iSTFTNet + BigVGAN Snake Generator (ups=[4,4], 4-band iSTFT(16,4) + 62-tap PQMF)."""

    def __init__(
        self,
        z_channels: int = 192,
        dec_init_ch: int = 192,
        n_speakers: int = 5,
        subbands: int = 4,
        gen_istft_n_fft: int = 16,
        gen_istft_hop_size: int = 4,
        pqmf_taps: int = 62,
    ):
        super().__init__()
        self.subbands = subbands
        self.n_fft = gen_istft_n_fft
        self.hop_size = gen_istft_hop_size
        self.n_bins = gen_istft_n_fft // 2 + 1
        self.num_kernels = 3

        self.conv_pre = nn.Conv1d(z_channels, dec_init_ch, 7, 1, padding=3)
        self.spk_emb = nn.Embedding(n_speakers, dec_init_ch)
        nn.init.normal_(self.spk_emb.weight, 0.0, 0.05)

        self.up_acts = nn.ModuleList([Snake1d(dec_init_ch), Snake1d(dec_init_ch // 2)])
        self.ups = nn.ModuleList([
            weight_norm(nn.ConvTranspose1d(dec_init_ch, dec_init_ch // 2, 8, 4, padding=2)),
            weight_norm(nn.ConvTranspose1d(dec_init_ch // 2, dec_init_ch // 4, 8, 4, padding=2)),
        ])
        self.resblocks = nn.ModuleList()
        for ch in (dec_init_ch // 2, dec_init_ch // 4):
            for k in (3, 5, 7):
                self.resblocks.append(SnakeResBlock2(ch, k, (1, 3)))

        c_final = dec_init_ch // 4
        self.post_act = Snake1d(c_final)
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

        self.register_buffer("hann_win", torch.hann_window(gen_istft_n_fft, periodic=True))
        self.pqmf = PQMF(subbands=subbands, taps=pqmf_taps, cutoff_ratio=0.142, beta=9.0)
        self.register_buffer("pqmf_g", self.pqmf.pqmf_g.clone())

    def forward(self, z: torch.Tensor, sid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """z: [B, 192, T], sid: [B] -> (y [B, 1, T*256], y_mb [B, 4, T*64])."""
        x = self.conv_pre(z) + self.spk_emb(sid).unsqueeze(-1)
        for i in range(2):
            x = self.ups[i](self.up_acts[i](x))
            xs = None
            for j in range(3):
                rb = self.resblocks[i * 3 + j](x)
                xs = rb if xs is None else (xs + rb)
            x = xs / 3.0
        x = self.conv_post(self.reflection_pad(self.post_act(x)))

        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            B, _, F_frames = xf.shape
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
            )
            y_mb = sub_wav.view(B, self.subbands, -1)
            y = self.pqmf.synthesis(y_mb)
            return y, y_mb


def build_length_reg_and_phase(
    h_tok: torch.Tensor,
    w_int: torch.Tensor,
    tok_lens: torch.Tensor,
    max_T: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU-native length regulator + 4-ch intra-phoneme phase (zero Python token loop!)."""
    B, L, D = h_tok.shape
    device = h_tok.device
    tok_valid = torch.arange(L, device=device)[None, :] < tok_lens[:, None]
    w_clean = torch.where(tok_valid, w_int.clamp_min(1), torch.zeros_like(w_int))
    ends = torch.cumsum(w_clean, dim=1)          # [B, L]
    starts = ends - w_clean                      # [B, L]
    frame_lens = ends[:, -1]                     # [B]
    T_max = int(frame_lens.max().item()) if max_T is None else max_T
    t_idx = torch.arange(T_max, device=device)[None, :].expand(B, T_max)
    tok_idx = torch.searchsorted(ends.contiguous(), t_idx.contiguous(), right=True).clamp(max=L - 1)
    h_exp = torch.gather(h_tok, 1, tok_idx.unsqueeze(-1).expand(-1, -1, D))
    st_f = torch.gather(starts, 1, tok_idx)
    d_f = torch.gather(w_clean, 1, tok_idx).clamp_min(1)
    pos = ((t_idx - st_f).float() + 0.5) / d_f.float()
    valid = (t_idx < frame_lens[:, None]).float().unsqueeze(-1)
    phase = torch.stack([pos, 1.0 - pos, torch.sin(math.pi * pos), torch.cos(math.pi * pos)], dim=-1) * valid
    h_exp = h_exp * valid.to(h_tok.dtype)
    return h_exp, phase.to(h_tok.dtype), frame_lens


class VietTTSv8(nn.Module):
    """Complete 5-Speaker Distilled VietTTS-C99 v8 Student (~1.45M Studio / ~1.06M Mini / ~0.61M MCU)."""

    def __init__(
        self,
        n_vocab: int = 256,
        n_speakers: int = 5,
        d_acoustic: int = 128,
        tok_layers: int = 3,
        frm_layers: int = 5,
        z_channels: int = 192,
        dec_init_ch: int = 192,
    ):
        super().__init__()
        self.n_vocab = n_vocab
        self.n_speakers = n_speakers
        self.d_acoustic = d_acoustic
        self.tok_layers = tok_layers
        self.frm_layers = frm_layers
        self.z_channels = z_channels
        self.dec_init_ch = dec_init_ch

        self.emb_tok = nn.Embedding(n_vocab, d_acoustic)
        self.emb_spk = nn.Embedding(n_speakers, d_acoustic)
        nn.init.normal_(self.emb_tok.weight, 0.0, 0.1)
        nn.init.normal_(self.emb_spk.weight, 0.0, 0.1)

        self.tok_blocks = nn.ModuleList([ConvNeXt1D(d_acoustic, kernel_size=5) for _ in range(tok_layers)])
        self.dur_dw = nn.ModuleList([nn.Conv1d(d_acoustic, d_acoustic, 3, padding=1, groups=d_acoustic) for _ in range(2)])
        self.dur_ln = nn.ModuleList([nn.LayerNorm(d_acoustic, eps=1e-5) for _ in range(2)])
        self.dur_pw = nn.ModuleList([nn.Linear(d_acoustic, d_acoustic) for _ in range(2)])
        self.dur_out = nn.Linear(d_acoustic, 1)
        nn.init.constant_(self.dur_out.bias, 1.5)

        self.phase_proj = nn.Linear(4, d_acoustic)
        self.frm_blocks = nn.ModuleList([ConvNeXt1D(d_acoustic, kernel_size=7) for _ in range(frm_layers)])
        self.frm_ln = nn.LayerNorm(d_acoustic, eps=1e-5)
        self.z_proj = nn.Linear(d_acoustic, z_channels)

        self.dec = MultibandISTFTGeneratorV8(
            z_channels=z_channels,
            dec_init_ch=dec_init_ch,
            n_speakers=n_speakers,
        )

    def forward_tokens(self, ids: torch.Tensor, sid: torch.Tensor, tok_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L = ids.shape
        tok_mask = (torch.arange(L, device=ids.device)[None, :] < tok_lens[:, None]).unsqueeze(-1).float()
        spk = self.emb_spk(sid).unsqueeze(1)  # [B, 1, D]
        h = (self.emb_tok(ids) + spk) * tok_mask
        for blk in self.tok_blocks:
            h = blk(h, tok_mask)

        dh = h
        for dw, ln, pw in zip(self.dur_dw, self.dur_ln, self.dur_pw):
            y = dw(dh.transpose(1, 2)).transpose(1, 2)
            y = F.gelu(ln(y))
            dh = (dh + pw(y)) * tok_mask
        logw = self.dur_out(dh).squeeze(-1) * tok_mask.squeeze(-1)  # [B, L]
        return h, logw

    def forward_acoustic(
        self,
        ids: torch.Tensor,
        sid: torch.Tensor,
        tok_lens: torch.Tensor,
        w_gt: torch.Tensor,
        max_T: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_tok, logw = self.forward_tokens(ids, sid, tok_lens)
        h_exp, phase, frame_lens = build_length_reg_and_phase(h_tok, w_gt, tok_lens, max_T=max_T)
        T = h_exp.shape[1]
        frm_mask = (torch.arange(T, device=ids.device)[None, :] < frame_lens[:, None]).unsqueeze(-1).float()
        spk = self.emb_spk(sid).unsqueeze(1)
        h = (h_exp + self.phase_proj(phase) + spk) * frm_mask
        for blk in self.frm_blocks:
            h = blk(h, frm_mask)
        h = self.frm_ln(h)
        z_hat = self.z_proj(h).transpose(1, 2) * frm_mask.transpose(1, 2)  # [B, 192, T]
        return z_hat, logw, frame_lens

    @torch.inference_mode()
    def infer(
        self,
        ids: torch.Tensor,
        sid: torch.Tensor,
        speed: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tok_lens = torch.full((ids.shape[0],), ids.shape[1], dtype=torch.long, device=ids.device)
        h_tok, logw = self.forward_tokens(ids, sid, tok_lens)
        lscale = 1.0 / max(0.25, float(speed))
        wf = torch.exp(torch.clamp(logw, -6.0, 5.0)) * lscale
        w_int = torch.clamp(torch.floor(wf + 0.5).long(), 1, 128)
        h_exp, phase, _ = build_length_reg_and_phase(h_tok, w_int, tok_lens)
        spk = self.emb_spk(sid).unsqueeze(1)
        h = h_exp + self.phase_proj(phase) + spk
        for blk in self.frm_blocks:
            h = blk(h)
        z_hat = self.z_proj(self.frm_ln(h)).transpose(1, 2)
        y, _ = self.dec(z_hat, sid)
        return torch.clamp(y, -1.0, 1.0), z_hat, w_int


class LatentDiscriminator(nn.Module):
    """Training-only 1D discriminator on 192-dim VITS latents (prevents L1 over-smoothing, 0 bytes shipped)."""

    def __init__(self, in_ch: int = 192, n_speakers: int = 5):
        super().__init__()
        self.spk_emb = nn.Embedding(n_speakers, 64)
        self.net = nn.Sequential(
            weight_norm(nn.Conv1d(in_ch + 64, 192, 5, stride=1, padding=2)),
            nn.LeakyReLU(0.2, inplace=True),
            weight_norm(nn.Conv1d(192, 256, 5, stride=2, padding=2)),
            nn.LeakyReLU(0.2, inplace=True),
            weight_norm(nn.Conv1d(256, 256, 5, stride=2, padding=2)),
            nn.LeakyReLU(0.2, inplace=True),
            weight_norm(nn.Conv1d(256, 128, 3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            weight_norm(nn.Conv1d(128, 1, 3, stride=1, padding=1)),
        )

    def forward(self, z: torch.Tensor, sid: torch.Tensor) -> torch.Tensor:
        g = self.spk_emb(sid).unsqueeze(-1).expand(-1, -1, z.shape[2])
        return self.net(torch.cat([z, g], dim=1))
