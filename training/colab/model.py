#!/usr/bin/env python3
"""~10M-parameter Multimodal Audio + Lyric + Playlist Music Recommendation Model."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3), keepdim=True)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class ResSEBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: tuple[int, int] = (1, 1)) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)

        if stride != (1, 1) or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = F.gelu(out + self.shortcut(x))
        return out


class AttentiveStatsPooling(nn.Module):
    """Attentive mean + std pooling over sequence dimension (B, L, D) -> (B, 2*D)."""

    def __init__(self, dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute statistics in float32 for numerical stability under autocast
        xf = x.float()
        w = F.softmax(self.attn(xf), dim=1)  # (B, L, 1)
        mean = (xf * w).sum(dim=1)  # (B, D)
        var = ((xf - mean.unsqueeze(1)).pow(2) * w).sum(dim=1).clamp_min(1e-6)
        std = torch.sqrt(var)
        return torch.cat([mean, std], dim=-1).to(x.dtype)


class SpecAugment(nn.Module):
    """Lightweight GPU-friendly SpecAugment + random time shift."""

    def __init__(self, freq_masks: int = 2, freq_width: int = 8, time_masks: int = 2, time_width: int = 40) -> None:
        super().__init__()
        self.freq_masks = freq_masks
        self.freq_width = freq_width
        self.time_masks = time_masks
        self.time_width = time_width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        # x: (B, 1, F, T)
        b, _, n_f, n_t = x.shape
        out = x.clone()

        # Batch-level random circular shift in time (±30 frames)
        shift = int(torch.randint(-30, 31, (1,), device=x.device).item())
        if shift != 0:
            out = torch.roll(out, shifts=shift, dims=-1)

        # Frequency masks
        for _ in range(self.freq_masks):
            w = torch.randint(0, self.freq_width + 1, (b,), device=x.device)
            f0 = torch.randint(0, max(1, n_f - self.freq_width), (b,), device=x.device)
            f_idx = torch.arange(n_f, device=x.device)[None, None, :, None]
            mask = (f_idx >= f0[:, None, None, None]) & (f_idx < (f0 + w)[:, None, None, None])
            out = out.masked_fill(mask, 0.0)

        # Time masks
        for _ in range(self.time_masks):
            w = torch.randint(0, self.time_width + 1, (b,), device=x.device)
            t0 = torch.randint(0, max(1, n_t - self.time_width), (b,), device=x.device)
            t_idx = torch.arange(n_t, device=x.device)[None, None, None, :]
            mask = (t_idx >= t0[:, None, None, None]) & (t_idx < (t0 + w)[:, None, None, None])
            out = out.masked_fill(mask, 0.0)

        return out


class MelBackbone(nn.Module):
    def __init__(self, mel_mean: float = -35.0, mel_std: float = 16.0, out_dim: int = 512) -> None:
        super().__init__()
        self.register_buffer("mel_mean", torch.tensor(float(mel_mean)))
        self.register_buffer("mel_std", torch.tensor(max(1e-3, float(mel_std))))
        self.spec_aug = SpecAugment()

        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            ResSEBlock2D(64, 128, stride=(2, 2)),
            ResSEBlock2D(128, 128, stride=(1, 1)),
        )
        self.stage2 = nn.Sequential(
            ResSEBlock2D(128, 192, stride=(2, 2)),
            ResSEBlock2D(192, 192, stride=(1, 1)),
        )
        self.stage3 = nn.Sequential(
            ResSEBlock2D(192, 256, stride=(2, 2)),
            ResSEBlock2D(256, 256, stride=(1, 1)),
        )
        self.stage4 = nn.Sequential(
            ResSEBlock2D(256, 320, stride=(2, 2)),
            ResSEBlock2D(320, 320, stride=(1, 1)),
        )
        self.pool = AttentiveStatsPooling(320, hidden=128)
        self.proj = nn.Sequential(
            nn.Linear(640, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: (B, 64, 469)
        x = (mel.float() - self.mel_mean) / self.mel_std
        x = x.unsqueeze(1)  # (B, 1, 64, 469)
        x = self.spec_aug(x)
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)  # (B, 320, 2, 15)
        x = x.mean(dim=2).transpose(1, 2)  # (B, 15, 320)
        pooled = self.pool(x)  # (B, 640)
        return self.proj(pooled)


class VGGishTemporalBranch(nn.Module):
    def __init__(self, in_dim: int = 128, seq_len: int = 31, d_model: int = 256, out_dim: int = 256) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=512,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.pool = AttentiveStatsPooling(d_model, hidden=128)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, vgg: torch.Tensor) -> torch.Tensor:
        # vgg: (B, 31, 128) scaled in [0, 255]
        x = self.in_proj(vgg.float() / 255.0) + self.pos_emb[:, : vgg.shape[1], :]
        x = self.encoder(x)
        pooled = self.pool(x)
        return self.out_proj(pooled)


class MusicAudioRecNet(nn.Module):
    def __init__(
        self,
        mel_mean: float = -35.0,
        mel_std: float = 16.0,
        emb_dim: int = 256,
        text_dim: int = 512,
        num_tags: int = 74,
        vgg_dropout: float = 0.15,
        text_dropout: float = 0.50,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.vgg_dropout = vgg_dropout
        self.text_dropout = text_dropout

        self.mel_backbone = MelBackbone(mel_mean=mel_mean, mel_std=mel_std, out_dim=512)
        self.vgg_branch = VGGishTemporalBranch(in_dim=128, seq_len=31, d_model=256, out_dim=256)

        self.audio_proj = nn.Sequential(
            nn.Linear(512 + 256, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, emb_dim),
        )

        self.text_fc = nn.Sequential(
            nn.Linear(text_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(384, emb_dim),
        )
        self.text_skip = nn.Linear(text_dim, emb_dim)

        self.fusion_gate = nn.Sequential(
            nn.Linear(emb_dim * 2 + 1, emb_dim),
            nn.Sigmoid(),
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(emb_dim * 2, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, emb_dim),
        )

        self.tag_head_audio = nn.Linear(emb_dim, num_tags)
        self.tag_head_fused = nn.Linear(emb_dim, num_tags)

        # Learnable temperature logit scale initialized around 14.0 (ln(14) ~= 2.64)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def encode_audio(
        self,
        mel: torch.Tensor,
        vggish: torch.Tensor | None = None,
        has_vggish: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mel_feat = self.mel_backbone(mel)
        if vggish is not None:
            vgg_feat = self.vgg_branch(vggish)
            if has_vggish is not None:
                vgg_feat = vgg_feat * has_vggish.float().unsqueeze(-1)
            if self.training and self.vgg_dropout > 0.0:
                keep = (torch.rand(mel.shape[0], 1, device=mel.device) >= self.vgg_dropout).float()
                vgg_feat = vgg_feat * keep
        else:
            vgg_feat = torch.zeros(mel.shape[0], 256, device=mel.device, dtype=mel_feat.dtype)

        z_audio = self.audio_proj(torch.cat([mel_feat, vgg_feat], dim=-1))
        return F.normalize(z_audio.float(), p=2, dim=-1)

    def encode_text(self, text_emb: torch.Tensor) -> torch.Tensor:
        x = text_emb.float()
        z = self.text_fc(x) + self.text_skip(x)
        return F.normalize(z, p=2, dim=-1)

    def fuse_modalities(
        self,
        z_audio: torch.Tensor,
        z_text: torch.Tensor,
        has_text: torch.Tensor,
    ) -> torch.Tensor:
        active = has_text.float().unsqueeze(-1)
        if self.training and self.text_dropout > 0.0:
            keep = (torch.rand(z_audio.shape[0], 1, device=z_audio.device) >= self.text_dropout).float()
            active = active * keep

        z_text_masked = z_text * active
        gate_in = torch.cat([z_audio, z_text_masked, active], dim=-1)
        gate = self.fusion_gate(gate_in) * active
        delta = self.fusion_mlp(torch.cat([z_audio, z_text_masked], dim=-1))
        z_fused = z_audio + gate * delta
        return F.normalize(z_fused.float(), p=2, dim=-1)

    def forward(
        self,
        mel: torch.Tensor,
        vggish: torch.Tensor | None,
        has_vggish: torch.Tensor | None,
        text_emb: torch.Tensor,
        has_lyric: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        z_audio = self.encode_audio(mel, vggish, has_vggish)
        z_text = self.encode_text(text_emb)
        z_fused = self.fuse_modalities(z_audio, z_text, has_lyric)
        return {
            "z_audio": z_audio,
            "z_text": z_text,
            "z_fused": z_fused,
            "tag_logits_audio": self.tag_head_audio(z_audio),
            "tag_logits_fused": self.tag_head_fused(z_fused),
            "logit_scale": self.logit_scale.exp().clamp(min=5.0, max=35.0),
        }

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = MusicAudioRecNet()
    n_params = m.parameter_count()
    print(f"Trainable parameters: {n_params:,}")
    assert 6_000_000 <= n_params <= 16_000_000, f"Unexpected param count: {n_params}"
    b = 4
    mel = torch.randn(b, 64, 469)
    vgg = torch.randint(0, 255, (b, 31, 128), dtype=torch.uint8).float()
    has_vgg = torch.tensor([True, True, False, True])
    txt = F.normalize(torch.randn(b, 512), dim=-1)
    has_txt = torch.tensor([True, False, True, False])
    out = m(mel, vgg, has_vgg, txt, has_txt)
    for k, v in out.items():
        print(f"  {k}: {tuple(v.shape) if v.ndim > 0 else float(v.item())}")
