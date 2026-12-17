#!/usr/bin/env python3
"""~30M Unified Multimodal + Content-Aligned Music Recommendation Model (v2)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import AttentiveStatsPooling, ResSEBlock2D, SpecAugment


class MelBackboneV2(nn.Module):
    """~21M 2D ResNet-SE backbone over (64, 469) log-mel spectrograms."""

    def __init__(self, mel_mean: float = -35.0, mel_std: float = 16.0, out_dim: int = 512) -> None:
        super().__init__()
        self.register_buffer("mel_mean", torch.tensor(float(mel_mean)))
        self.register_buffer("mel_std", torch.tensor(max(1e-3, float(mel_std))))
        self.spec_aug = SpecAugment(freq_masks=2, freq_width=8, time_masks=2, time_width=45)

        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            ResSEBlock2D(64, 128, stride=(2, 2)),
            ResSEBlock2D(128, 128, stride=(1, 1)),
            ResSEBlock2D(128, 128, stride=(1, 1)),
        )
        self.stage2 = nn.Sequential(
            ResSEBlock2D(128, 256, stride=(2, 2)),
            ResSEBlock2D(256, 256, stride=(1, 1)),
            ResSEBlock2D(256, 256, stride=(1, 1)),
        )
        self.stage3 = nn.Sequential(
            ResSEBlock2D(256, 384, stride=(2, 2)),
            ResSEBlock2D(384, 384, stride=(1, 1)),
            ResSEBlock2D(384, 384, stride=(1, 1)),
        )
        self.stage4 = nn.Sequential(
            ResSEBlock2D(384, 512, stride=(2, 2)),
            ResSEBlock2D(512, 512, stride=(1, 1)),
        )
        self.pool = AttentiveStatsPooling(512, hidden=192)
        self.proj = nn.Sequential(
            nn.Linear(1024, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = mel.float()
        if self.training:
            # Random per-track loudness/gain jitter (±3 dB)
            gain = (torch.rand(x.shape[0], 1, 1, device=x.device) - 0.5) * 6.0
            x = x + gain
        x = (x - self.mel_mean) / self.mel_std
        x = x.unsqueeze(1)  # (B, 1, 64, 469)
        x = self.spec_aug(x)
        if x.is_cuda:
            x = x.to(memory_format=torch.channels_last)
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)  # (B, 512, 2, 15)
        x = x.mean(dim=2).transpose(1, 2)  # (B, 15, 512)
        pooled = self.pool(x)  # (B, 1024)
        return self.proj(pooled)


class VGGishTemporalBranchV2(nn.Module):
    """~3.4M 3-layer Transformer over 31s VGGish frame sequences."""

    def __init__(self, in_dim: int = 128, seq_len: int = 31, d_model: int = 320, out_dim: int = 256) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=8,
            dim_feedforward=1024,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.pool = AttentiveStatsPooling(d_model, hidden=128)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, vgg: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(vgg.float() / 255.0) + self.pos_emb[:, : vgg.shape[1], :]
        x = self.encoder(x)
        return self.out_proj(self.pool(x))


class ContentEncoderV2(nn.Module):
    """Encodes BGE lyric+prompt + Spotify 22D metadata + artist embedding -> unit 256D vector."""

    def __init__(
        self,
        num_artists: int,
        text_dim: int = 512,
        meta_dim: int = 22,
        emb_dim: int = 256,
        artist_dropout: float = 0.40,
        acoustic_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.artist_dropout = artist_dropout
        self.acoustic_dropout = acoustic_dropout

        self.artist_emb = nn.Embedding(max(2, num_artists), 128, padding_idx=0)
        self.meta_proj = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        in_dim = text_dim + 64 + 128  # 704
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, emb_dim),
        )
        self.text_skip = nn.Linear(text_dim, emb_dim)

    def forward(
        self,
        text_emb: torch.Tensor,
        meta_feat: torch.Tensor,
        artist_id: torch.Tensor,
    ) -> torch.Tensor:
        txt = text_emb.float()
        mf = meta_feat.float()
        aid = artist_id.long()

        if self.training:
            if self.artist_dropout > 0.0:
                keep_a = torch.rand(aid.shape[0], device=aid.device) >= self.artist_dropout
                aid = torch.where(keep_a, aid, torch.zeros_like(aid))
            if self.acoustic_dropout > 0.0:
                # Zero cols 0..12 (Spotify 12D features + has_spotify flag) randomly so model generalizes without acoustics
                drop_m = (torch.rand(mf.shape[0], 1, device=mf.device) < self.acoustic_dropout)
                mask = torch.ones_like(mf)
                mask[:, :13] = (~drop_m).float()
                mf = mf * mask

        art_h = self.artist_emb(aid)
        meta_h = self.meta_proj(mf)
        h = torch.cat([txt, meta_h, art_h], dim=-1)
        z = self.fc(h) + self.text_skip(txt)
        return F.normalize(z, p=2, dim=-1)


class MusicUnifiedRecNetV2(nn.Module):
    """Unified audio + content recommendation model mapping all songs into a shared 256D hypersphere."""

    def __init__(
        self,
        num_artists: int,
        mel_mean: float = -35.0,
        mel_std: float = 16.0,
        emb_dim: int = 256,
        text_dim: int = 512,
        meta_dim: int = 22,
        num_tags: int = 86,
        vgg_dropout: float = 0.15,
        drop_content_p: float = 0.30,
        drop_audio_p: float = 0.25,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.num_tags = num_tags
        self.vgg_dropout = vgg_dropout
        self.drop_content_p = drop_content_p
        self.drop_audio_p = drop_audio_p

        self.mel_backbone = MelBackboneV2(mel_mean=mel_mean, mel_std=mel_std, out_dim=512)
        self.vgg_branch = VGGishTemporalBranchV2(in_dim=128, seq_len=31, d_model=320, out_dim=256)
        self.audio_proj = nn.Sequential(
            nn.Linear(512 + 256, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, emb_dim),
        )

        self.content_encoder = ContentEncoderV2(
            num_artists=num_artists,
            text_dim=text_dim,
            meta_dim=meta_dim,
            emb_dim=emb_dim,
        )

        self.fusion_gate = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.Sigmoid(),
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(emb_dim * 2, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, emb_dim),
        )

        self.tag_head_audio = nn.Linear(emb_dim, num_tags)
        self.tag_head_content = nn.Linear(emb_dim, num_tags)
        self.tag_head_fused = nn.Linear(emb_dim, num_tags)

        self.logit_scale = nn.Parameter(torch.tensor(math.log(15.0)))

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

    def encode_content(
        self,
        text_emb: torch.Tensor,
        meta_feat: torch.Tensor,
        artist_id: torch.Tensor,
    ) -> torch.Tensor:
        return self.content_encoder(text_emb, meta_feat, artist_id)

    def fuse_modalities(
        self,
        z_audio: torch.Tensor,
        z_content: torch.Tensor,
        has_audio: torch.Tensor,
        has_content: torch.Tensor | None = None,
    ) -> torch.Tensor:
        au_active = has_audio.bool()
        co_active = has_content.bool() if has_content is not None else torch.ones_like(au_active)

        if self.training:
            # For audio-backed songs, apply mutually exclusive modality dropout (never drop both!)
            u = torch.rand(au_active.shape[0], device=au_active.device)
            drop_co = au_active & co_active & (u < self.drop_content_p)
            drop_au = au_active & co_active & (u >= self.drop_content_p) & (u < self.drop_content_p + self.drop_audio_p)
            co_active = co_active & (~drop_co)
            au_active = au_active & (~drop_au)

        # Compute full gated blend
        cat = torch.cat([z_audio, z_content], dim=-1)
        gate = self.fusion_gate(cat)
        blend = F.normalize(z_audio + gate * self.fusion_mlp(cat), p=2, dim=-1)

        both = au_active & co_active
        only_au = au_active & (~co_active)
        z_fused = torch.where(both.unsqueeze(-1), blend, torch.where(only_au.unsqueeze(-1), z_audio, z_content))
        return F.normalize(z_fused.float(), p=2, dim=-1)

    def forward_batch(
        self,
        text_emb: torch.Tensor,
        meta_feat: torch.Tensor,
        artist_id: torch.Tensor,
        has_text: torch.Tensor | None = None,
        au_sub_idx: torch.Tensor | None = None,
        mel_sub: torch.Tensor | None = None,
        vgg_sub: torch.Tensor | None = None,
        hv_sub: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Memory-efficient forward pass encoding audio only for audio-backed songs in batch."""
        b = text_emb.shape[0]
        device = text_emb.device
        z_content = self.encode_content(text_emb, meta_feat, artist_id)

        z_audio = torch.zeros((b, self.emb_dim), dtype=torch.float32, device=device)
        has_audio = torch.zeros(b, dtype=torch.bool, device=device)
        if au_sub_idx is not None and len(au_sub_idx) > 0 and mel_sub is not None:
            z_au_sub = self.encode_audio(mel_sub, vgg_sub, hv_sub)
            z_audio[au_sub_idx] = z_au_sub.float()
            has_audio[au_sub_idx] = True

        # Cold-start songs without lyrics/text have has_text=False -> fallback to pure audio
        co_flag = has_text.bool() if has_text is not None else torch.ones(b, dtype=torch.bool, device=device)
        z_fused = self.fuse_modalities(z_audio, z_content, has_audio, co_flag)
        return {
            "z_audio": z_audio,
            "z_content": z_content,
            "z_fused": z_fused,
            "has_audio": has_audio,
            "tag_logits_audio": self.tag_head_audio(z_audio),
            "tag_logits_content": self.tag_head_content(z_content),
            "tag_logits_fused": self.tag_head_fused(z_fused),
            "logit_scale": self.logit_scale.exp().clamp(min=5.0, max=40.0),
        }

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = MusicUnifiedRecNetV2(num_artists=25000)
    np_cnt = m.parameter_count()
    print(f"Trainable parameters: {np_cnt:,}")
    assert 20_000_000 <= np_cnt <= 42_000_000, f"Unexpected param count: {np_cnt}"
    b = 6
    txt = F.normalize(torch.randn(b, 512), dim=-1)
    mf = torch.randn(b, 22)
    aid = torch.tensor([0, 1, 2, 10, 50, 0])
    ht = torch.tensor([True, True, False, True, True, True])
    au_idx = torch.tensor([0, 1, 2], dtype=torch.long)
    mel_s = torch.randn(3, 64, 469)
    vgg_s = torch.randint(0, 255, (3, 31, 128), dtype=torch.uint8).float()
    hv_s = torch.tensor([True, False, True])
    out = m.forward_batch(txt, mf, aid, ht, au_idx, mel_s, vgg_s, hv_s)
    for k, v in out.items():
        if v.ndim > 0 and v.dtype.is_floating_point:
            assert torch.isfinite(v).all(), f"Non-finite in {k}"
        print(f"  {k}: {tuple(v.shape) if v.ndim > 0 else float(v.item())}")
    # Check non-audio row uses z_content identically in eval mode
    m.eval()
    with torch.inference_mode():
        out_eval = m.forward_batch(txt, mf, aid, ht, au_idx, mel_s, vgg_s, hv_s)
        diff = (out_eval["z_fused"][3:] - out_eval["z_content"][3:]).abs().max().item()
        print(f"  Non-audio z_fused vs z_content max diff in eval: {diff:.2e}")
        assert diff < 1e-6
