"""DG-CMFNet: Dual-granularity cross-modal fusion network for brain tumor segmentation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from framework.contracts.types import Batch, ModelOutput

# ---------------------------------------------------------------------------
# Utility blocks
# ---------------------------------------------------------------------------

class DoubleConv3d(nn.Module):
    """(Conv3d -> BN -> ReLU) x2"""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Down3d(nn.Module):
    """DoubleConv3d followed by max-pool."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = DoubleConv3d(in_ch, out_ch)
        self.pool = nn.MaxPool3d(2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.conv(x)
        return x, self.pool(x)


class Up3d(nn.Module):
    """Upsample -> concat skip -> DoubleConv3d."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv3d(in_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Handle spatial size mismatch
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(
                x, size=skip.shape[2:], mode="trilinear", align_corners=False
            )
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


def _low_pass3d(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Local average filter that preserves spatial size."""
    if kernel_size == 1:
        return x

    pad = kernel_size // 2
    x = F.pad(x, (pad, pad, pad, pad, pad, pad), mode="replicate")
    return F.avg_pool3d(x, kernel_size=kernel_size, stride=1)


class FrequencyGuidedUp3d(nn.Module):
    """Upsample with low-frequency semantic guidance for high-frequency skip detail."""

    def __init__(self, in_ch: int, out_ch: int, frequency_kernel_size: int = 3) -> None:
        super().__init__()
        if frequency_kernel_size < 1 or frequency_kernel_size % 2 == 0:
            raise ValueError("frequency_kernel_size must be a positive odd integer")

        skip_ch = in_ch // 2
        self.frequency_kernel_size = frequency_kernel_size
        self.up = nn.ConvTranspose3d(in_ch, skip_ch, kernel_size=2, stride=2)
        self.semantic_gate = nn.Conv3d(skip_ch, skip_ch, kernel_size=3, padding=1)
        self.conv = DoubleConv3d(in_ch, out_ch)

        # sigmoid(0) = 0.5, so skip_low + skip_high * (2 * gate) starts as the original skip.
        nn.init.zeros_(self.semantic_gate.weight)
        nn.init.zeros_(self.semantic_gate.bias)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(
                x, size=skip.shape[2:], mode="trilinear", align_corners=False
            )
        if x.shape[1] != skip.shape[1]:
            raise ValueError(
                "FrequencyGuidedUp3d expects matching decoder/skip channels, "
                f"got {x.shape[1]} and {skip.shape[1]}"
            )

        semantic_low = _low_pass3d(x, self.frequency_kernel_size)
        skip_low = _low_pass3d(skip, self.frequency_kernel_size)
        skip_high = skip - skip_low
        guide = torch.sigmoid(self.semantic_gate(semantic_low))
        skip = skip_low + skip_high * (2.0 * guide)

        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


# ---------------------------------------------------------------------------
# FG-GIM: Fine-grained Graph Interaction Module
# ---------------------------------------------------------------------------


class FineGrainedGraphInteractionModule(nn.Module):
    """Voxel-level cross-modal graph attention (GAT-style) with sparse spatial
    neighbourhoods, as described in DG-CMFNet Section 3.2 (Eqs 1–8).

    Key properties mandated by the paper:
    - Additive (concat) attention with LeakyReLU  (Eq 4), NOT scaled dot-product.
    - Sparse spatial neighbourhood  N(i)  to reduce computation and preserve
      anatomically meaningful interactions.
    - Multi-head: each head has its own attention vector  a_h ∈ R^{2d}.
    - Residual reconstruction via  1×1×1 conv after upsampling (Eq 8).
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int = 64,
        num_heads: int = 4,
        pool_size: tuple[int, int, int] = (4, 4, 4),
        window_size: tuple[int, int, int] | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.pool_size = tuple(pool_size)
        self.num_nodes = math.prod(self.pool_size)

        # Default window: if not given, use pool_size (i.e. dense spatial graph).
        # The paper calls for a *sparse* neighbourhood, so providing a value
        # smaller than pool_size is the intended usage.
        self.window_size = tuple(window_size) if window_size is not None else self.pool_size

        # ---- Shared projection  W : C → E  (Eq 3) ----
        self.W = nn.Linear(in_channels, embed_dim, bias=False)

        head_dim = embed_dim // num_heads

        # ---- Per-head additive attention vectors  a_h = [a_h_left ∥ a_h_right] ----
        # Decomposition:  a^⊤ [h_i ∥ h_j]  =  a_left^⊤ h_i  +  a_right^⊤ h_j
        self.a_left = nn.Parameter(torch.empty(num_heads, head_dim))
        self.a_right = nn.Parameter(torch.empty(num_heads, head_dim))
        self._reset_attention_parameters()

        self.leaky_relu = nn.LeakyReLU(0.2)

        # ---- Output  C' → C  (part of ψ in Eq 7–8) ----
        self.out_proj = nn.Linear(embed_dim, in_channels)

        # ---- Reconstruction:  1×1×1 conv after upsampling (Eq 8) ----
        self.reconstruct = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(in_channels),
        )

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Lazy cache for the [M·N, M·N] boolean adjacency mask.
        self._graph_mask: torch.Tensor | None = None
        self._graph_mask_shape: tuple[int, int] | None = None

    # ------------------------------------------------------------------
    # Helper: sparse spatial mask
    # ------------------------------------------------------------------

    def _build_graph_mask(
        self,
        M: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Return a [M·N, M·N] bool mask where entry (s, t) is True iff
        the spatial positions of the two nodes fall within `window_size`.

        The mask is independent of the modality index — every cross-modal
        pair shares the same spatial adjacency pattern.
        """
        pd, ph, pw = self.pool_size
        N = self.num_nodes
        wd, wh, ww = self.window_size
        rd, rh, rw = wd // 2, wh // 2, ww // 2

        # Spatial positions on the pooled grid
        pos = torch.stack(
            torch.meshgrid(
                torch.arange(pd, device=device),
                torch.arange(ph, device=device),
                torch.arange(pw, device=device),
                indexing="ij",
            ),
            dim=-1,
        ).float()  # [pd, ph, pw, 3]
        pos_flat = pos.view(N, 3)  # [N, 3]

        # Chebyshev (L∞) distance within radius → sparse neighbourhood
        dist = (pos_flat.unsqueeze(0) - pos_flat.unsqueeze(1)).abs()  # [N, N, 3]
        spatial_mask = (
            (dist[..., 0] <= rd) & (dist[..., 1] <= rh) & (dist[..., 2] <= rw)
        )  # [N, N]

        # Expand to the full graph (cross-modal): repeat M times along both axes
        return spatial_mask.repeat(M, M)  # [M·N, M·N]

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Args:
            features: list of M tensors, each  [B, C, D, H, W]

        Returns:
            list of M refined tensors, each  [B, C, D, H, W]
        """
        M = len(features)
        B, C, D, H, W = features[0].shape
        device = features[0].device
        pd, ph, pw = self.pool_size
        N = self.num_nodes
        total = M * N
        n_heads = self.num_heads
        head_dim = self.embed_dim // n_heads

        # ----------------------------------------------------------------
        # 1. Adaptive pool → compact node representations (Eq 1)
        # ----------------------------------------------------------------
        z_parts: list[torch.Tensor] = []
        for feat in features:
            p = F.adaptive_avg_pool3d(feat, self.pool_size)       # [B, C, pd, ph, pw]
            p = p.view(B, C, -1).permute(0, 2, 1).contiguous()    # [B, N, C]
            z_parts.append(p)

        # Concatenate all modality nodes → graph node set  V (Eq 2)
        z = torch.cat(z_parts, dim=1)  # [B, M·N, C]

        # ----------------------------------------------------------------
        # 2. Build / cache sparse spatial adjacency mask
        # ----------------------------------------------------------------
        mask_key = (total, total)
        if self._graph_mask is None or self._graph_mask_shape != mask_key:
            self._graph_mask = self._build_graph_mask(M, device)
            self._graph_mask_shape = mask_key

        graph_mask = self._graph_mask.to(device=device)  # [total, total]

        # ----------------------------------------------------------------
        # 3. Project to shared embedding (Eq 3):  h = W z
        # ----------------------------------------------------------------
        h = self.W(z)  # [B, total, E]
        h = h.view(B, total, n_heads, head_dim)  # [B, total, H, d]

        # ----------------------------------------------------------------
        # 4. GAT additive attention (Eq 4)
        #    e_{ij}^h = LeakyReLU( a_h^⊤ [h_i^h ∥ h_j^h] )
        #             = LeakyReLU( a_left_h^⊤ h_i^h  +  a_right_h^⊤ h_j^h )
        # ----------------------------------------------------------------
        score_src = (h * self.a_left.view(1, 1, n_heads, head_dim)).sum(dim=-1)   # [B, total, H]
        score_dst = (h * self.a_right.view(1, 1, n_heads, head_dim)).sum(dim=-1)  # [B, total, H]

        # Pairwise scores (dense, decomposed):  [B, total, total, H]
        e = score_src.unsqueeze(2) + score_dst.unsqueeze(1)
        e = self.leaky_relu(e)

        # ----------------------------------------------------------------
        # 5. Softmax normalisation over neighbourhood (Eq 5)
        # ----------------------------------------------------------------
        e = e.masked_fill(~graph_mask.unsqueeze(0).unsqueeze(-1), float("-inf"))
        alpha = F.softmax(e, dim=2)  # [B, total, total, H] — dim 2 = dst
        alpha = torch.nan_to_num(alpha, nan=0.0)  # safeguard isolated nodes
        alpha = self.dropout(alpha)

        # ----------------------------------------------------------------
        # 6. Weighted aggregation (Eq 6):  ẑ_i = Σ_j α_{ij} h_j
        # ----------------------------------------------------------------
        out = torch.einsum("bijh,bjhd->bihd", alpha, h)  # [B, total, H, d]
        out = out.reshape(B, total, self.embed_dim)      # [B, total, E]

        # ----------------------------------------------------------------
        # 7. Project  C' → C  (part of ψ in Eqs 7–8)
        # ----------------------------------------------------------------
        out = self.out_proj(out)  # [B, total, C]

        # ----------------------------------------------------------------
        # 8. Reconstruction (Eq 8):  X̃ = X + ψ(Ẑ)
        #    ψ:  reshape → upsample → 1×1×1 conv
        # ----------------------------------------------------------------
        refined: list[torch.Tensor] = []
        for m in range(M):
            m_start = m * N
            m_end = (m + 1) * N
            node_feat = out[:, m_start:m_end, :]  # [B, N, C]

            # Reshape to spatial volume
            node_feat = node_feat.permute(0, 2, 1).contiguous().view(B, C, pd, ph, pw)

            # Upsample to original resolution
            node_feat = F.interpolate(
                node_feat, size=(D, H, W), mode="trilinear", align_corners=False
            )

            # 1×1×1 conv refinement + residual
            node_feat = self.reconstruct(node_feat)
            refined.append(features[m] + node_feat)

        return refined

    def _reset_attention_parameters(self) -> None:
        nn.init.xavier_uniform_(self.a_left)
        nn.init.xavier_uniform_(self.a_right)


# ---------------------------------------------------------------------------
# CG-GFM: Coarse-grained Global Fusion Module
# ---------------------------------------------------------------------------

class PatchEmbed3d(nn.Module):
    """3D patch embedding."""

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        patch_size: tuple[int, int, int] = (4, 4, 4),
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, D, H, W]
        x = self.proj(x)  # [B, E, D//p, H//p, W//p]
        B, E, Dp, Hp, Wp = x.shape
        x = x.flatten(2).transpose(1, 2).contiguous()  # [B, N, E]
        return x


class TransformerEncoderBlock(nn.Module):
    """Standard Transformer encoder block with pre-norm."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm MHSA
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        # Pre-norm MLP
        x = x + self.mlp(self.norm2(x))
        return x


class CoarseGrainedGlobalFusionModule(nn.Module):
    """Patch-level Transformer-based global fusion at bottleneck."""

    def __init__(
        self,
        in_channels: int,
        embed_dim: int = 256,
        patch_size: tuple[int, int, int] = (4, 4, 4),
        pos_grid_size: tuple[int, int, int] = (4, 4, 4),
        num_heads: int = 8,
        num_layers: int = 2,
        num_modalities: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.pos_grid_size = pos_grid_size
        self.num_modalities = num_modalities

        self.patch_embed = nn.ModuleList(
            [PatchEmbed3d(in_channels, embed_dim, patch_size) for _ in range(num_modalities)]
        )

        pos_tokens = num_modalities * math.prod(pos_grid_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, pos_tokens, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.transformer_blocks = nn.ModuleList(
            [TransformerEncoderBlock(embed_dim, num_heads, dropout=dropout) for _ in range(num_layers)]
        )

        # Project back to spatial feature maps
        self.unpatch_proj = nn.Sequential(
            nn.Linear(embed_dim, in_channels * math.prod(patch_size)),
        )

    def _position_embedding(
        self,
        grid_size: tuple[int, int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        gd, gh, gw = self.pos_grid_size
        td, th, tw = grid_size
        pos = self.pos_embed.view(1, self.num_modalities, gd, gh, gw, self.embed_dim)

        if (gd, gh, gw) != (td, th, tw):
            pos = pos.squeeze(0).permute(0, 4, 1, 2, 3).contiguous()
            pos = F.interpolate(pos, size=(td, th, tw), mode="trilinear", align_corners=False)
            pos = pos.permute(0, 2, 3, 4, 1).contiguous().unsqueeze(0)

        return pos.view(1, self.num_modalities * td * th * tw, self.embed_dim).to(device=device, dtype=dtype)

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Args:
            features: list of M tensors, each [B, C, D, H, W]
        Returns:
            list of M tensors, each [B, C, D, H, W]
        """
        M = len(features)
        B, C, D, H, W = features[0].shape
        device = features[0].device
        p_d, p_h, p_w = self.patch_size

        # Pad to multiples of patch size
        pad_d = (p_d - D % p_d) % p_d
        pad_h = (p_h - H % p_h) % p_h
        pad_w = (p_w - W % p_w) % p_w
        padded_features = []
        for feat in features:
            if pad_d > 0 or pad_h > 0 or pad_w > 0:
                feat = F.pad(feat, (0, pad_w, 0, pad_h, 0, pad_d))
            padded_features.append(feat)

        Dp, Hp, Wp = D + pad_d, H + pad_h, W + pad_w

        # Patch embed each modality
        tokens_list = []
        for m in range(M):
            tok = self.patch_embed[m](padded_features[m])  # [B, N_m, E]
            tokens_list.append(tok)

        # Concatenate across modalities: [B, sum(N_m), E]
        tokens = torch.cat(tokens_list, dim=1)  # [B, M*N, E]

        token_grid = (Dp // p_d, Hp // p_h, Wp // p_w)
        tokens = tokens + self._position_embedding(token_grid, device=device, dtype=tokens.dtype)

        # Transformer blocks
        for block in self.transformer_blocks:
            tokens = block(tokens)

        # Split back to modalities
        N_per_mod = tokens_list[0].shape[1]
        out_features = []
        for m in range(M):
            tok = tokens[:, m * N_per_mod : (m + 1) * N_per_mod, :]  # [B, N, E]
            tok = self.unpatch_proj(tok)  # [B, N, C * p_d * p_h * p_w]

            # Reshape to patches
            tok = tok.view(B, N_per_mod, C, p_d, p_h, p_w)

            # Fold patches back to volume
            n_d, n_h, n_w = Dp // p_d, Hp // p_h, Wp // p_w
            tok = tok.view(B, n_d, n_h, n_w, C, p_d, p_h, p_w)
            tok = tok.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
            tok = tok.view(B, C, Dp, Hp, Wp)

            # Crop back to original size and residual
            if pad_d > 0 or pad_h > 0 or pad_w > 0:
                tok = tok[:, :, :D, :H, :W]
            out_features.append(features[m] + tok)

        return out_features


# ---------------------------------------------------------------------------
# Modality-specific Encoder
# ---------------------------------------------------------------------------

class ModalityEncoder(nn.Module):
    """U-Net style encoder for a single modality."""

    def __init__(self, in_ch: int = 1, base_ch: int = 32) -> None:
        super().__init__()
        self.encoder_channels = [base_ch * (2**i) for i in range(5)]
        down_blocks = []
        current_ch = in_ch
        for out_ch in self.encoder_channels:
            down_blocks.append(Down3d(current_ch, out_ch))
            current_ch = out_ch
        self.downs = nn.ModuleList(down_blocks)
        self.bottleneck_channels = base_ch * 32
        self.bottleneck = DoubleConv3d(current_ch, self.bottleneck_channels)

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        skips: list[torch.Tensor] = []
        for down in self.downs:
            skip, x = down(x)
            skips.append(skip)
        return skips, self.bottleneck(x)


# ---------------------------------------------------------------------------
# Shared Decoder
# ---------------------------------------------------------------------------

class SharedDecoder(nn.Module):
    """U-Net style decoder with skip connections."""

    def __init__(
        self,
        base_ch: int = 32,
        out_ch: int = 4,
        decoder_type: str = "standard",
        frequency_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        decoder_type = decoder_type.strip().lower()
        encoder_channels = [base_ch * (2**i) for i in range(5)]
        bottleneck_channels = base_ch * 32
        up_in_channels = [bottleneck_channels] + list(reversed(encoder_channels[1:]))
        up_out_channels = list(reversed(encoder_channels))
        if decoder_type == "standard":
            self.ups = nn.ModuleList(
                [Up3d(in_ch, out_ch) for in_ch, out_ch in zip(up_in_channels, up_out_channels)]
            )
        elif decoder_type == "frequency_guided":
            self.ups = nn.ModuleList(
                [
                    FrequencyGuidedUp3d(in_ch, out_ch, frequency_kernel_size)
                    for in_ch, out_ch in zip(up_in_channels, up_out_channels)
                ]
            )
        else:
            raise ValueError(
                f"Unknown decoder_type '{decoder_type}'. Expected 'standard' or 'frequency_guided'."
            )
        self.out_conv = nn.Conv3d(base_ch, out_ch, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        skips: list[torch.Tensor],
    ) -> torch.Tensor:
        if len(skips) != len(self.ups):
            raise ValueError(f"Expected {len(self.ups)} skip tensors, got {len(skips)}")
        for up, skip in zip(self.ups, reversed(skips)):
            x = up(x, skip)
        return self.out_conv(x)


# ---------------------------------------------------------------------------
# DG-CMFNet
# ---------------------------------------------------------------------------

class DGCMFNet(nn.Module):
    """Dual-granularity Cross-Modal Fusion Network for brain tumor segmentation."""

    def __init__(
        self,
        num_classes: int = 4,
        num_modalities: int = 4,
        base_ch: int = 32,
        fg_gim_stages: list[int] | None = None,
        fg_gim_embed_dim: int = 64,
        fg_gim_num_heads: int = 4,
        fg_gim_pool_size: tuple[int, int, int] = (4, 4, 4),
        fg_gim_window_size: tuple[int, int, int] | None = None,
        cg_gfm_embed_dim: int = 256,
        cg_gfm_num_heads: int = 8,
        cg_gfm_num_layers: int = 2,
        cg_gfm_patch_size: tuple[int, int, int] = (1, 1, 1),
        cg_gfm_pos_grid_size: tuple[int, int, int] = (4, 4, 4),
        dropout: float = 0.0,
        decoder_type: str = "standard",
        decoder_frequency_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_modalities = num_modalities
        self.base_ch = base_ch
        self.encoder_channels = [base_ch * (2**i) for i in range(5)]
        self.bottleneck_channels = base_ch * 32

        # Modality-independent encoders
        self.encoders = nn.ModuleList(
            [ModalityEncoder(in_ch=1, base_ch=base_ch) for _ in range(num_modalities)]
        )

        # FG-GIM is applied to every encoder skip by default.
        stages = list(range(len(self.encoder_channels))) if fg_gim_stages is None else list(fg_gim_stages)
        self.fg_gim_stages = stages
        channels_at_stage = {stage: ch for stage, ch in enumerate(self.encoder_channels)}
        self.fg_gims = nn.ModuleDict()
        for stage in stages:
            if stage not in channels_at_stage:
                raise ValueError(f"Invalid FG-GIM stage {stage}; expected one of {sorted(channels_at_stage)}")
            ch = channels_at_stage[stage]
            self.fg_gims[str(stage)] = FineGrainedGraphInteractionModule(
                in_channels=ch,
                embed_dim=fg_gim_embed_dim,
                num_heads=fg_gim_num_heads,
                pool_size=fg_gim_pool_size,
                window_size=fg_gim_window_size,
                dropout=dropout,
            )

        # CG-GFM at bottleneck
        self.cg_gfm = CoarseGrainedGlobalFusionModule(
            in_channels=self.bottleneck_channels,
            embed_dim=cg_gfm_embed_dim,
            patch_size=cg_gfm_patch_size,
            pos_grid_size=cg_gfm_pos_grid_size,
            num_heads=cg_gfm_num_heads,
            num_layers=cg_gfm_num_layers,
            num_modalities=num_modalities,
            dropout=dropout,
        )

        # Fusion: combine modality features before decoder
        self.bottleneck_fusion = nn.Sequential(
            nn.Conv3d(self.bottleneck_channels * num_modalities, self.bottleneck_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(self.bottleneck_channels),
            nn.ReLU(inplace=True),
        )

        # Shared decoder
        self.decoder = SharedDecoder(
            base_ch=base_ch,
            out_ch=num_classes,
            decoder_type=decoder_type,
            frequency_kernel_size=decoder_frequency_kernel_size,
        )

    def forward(self, batch: Batch) -> ModelOutput:
        x = batch["signal"]  # [B, M, D, H, W]
        B, M, D, H, W = x.shape

        # Split modalities
        modality_inputs = [x[:, m : m + 1, ...] for m in range(M)]

        # Encode each modality independently
        all_skips: list[list[torch.Tensor]] = []
        all_bottlenecks: list[torch.Tensor] = []
        for m in range(M):
            skips, bottleneck = self.encoders[m](modality_inputs[m])
            all_skips.append(skips)
            all_bottlenecks.append(bottleneck)

        # Apply FG-GIM at selected stages
        for stage in self.fg_gim_stages:
            stage_feats = [all_skips[m][stage] for m in range(M)]
            refined = self.fg_gims[str(stage)](stage_feats)
            for m in range(M):
                all_skips[m][stage] = refined[m]

        # Apply CG-GFM at bottleneck
        refined_bottlenecks = self.cg_gfm(all_bottlenecks)

        # Fuse modality bottleneck features
        fused_bottleneck = torch.cat(refined_bottlenecks, dim=1)  # [B, M*C, D', H', W']
        fused_bottleneck = self.bottleneck_fusion(fused_bottleneck)

        # Aggregate skip connections (mean across modalities)
        fused_skips: list[torch.Tensor] = []
        for stage in range(len(all_skips[0])):
            stage_feats = torch.stack([all_skips[m][stage] for m in range(M)], dim=0)
            fused_skips.append(stage_feats.mean(dim=0))

        # Decode
        logits = self.decoder(fused_bottleneck, fused_skips)
        return logits
