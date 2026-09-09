#!/usr/bin/env python3
"""Shared scientific and visual contract for DG-CMFNet Nature vector figures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import tomli

MM_PER_INCH = 25.4
FIGURE_WIDTH_MM = 183.0
OVERALL_HEIGHT_MM = 122.0
MODULE_HEIGHT_MM = 78.0
FDFM_HEIGHT_MM = 76.0
COMPOSITE_HEIGHT_MM = 135.0
PNG_DPI = 300
TIFF_DPI = 600

MODALITY_NAMES = ("T1", "T1ce", "T2", "FLAIR")
MODALITY_KEYS = ("t1", "t1ce", "t2", "flair")
MODALITY_COLORS = ("#5778A4", "#4F9A98", "#8172A6", "#B87585")

NATURE_COLORS = {
    "ink": "#26313A",
    "muted": "#69747E",
    "hairline": "#AAB4BC",
    "panel": "#F7F9FA",
    "encoder_fill": "#EDF2F5",
    "encoder_edge": "#587084",
    "decoder_fill": "#DCECEF",
    "decoder_edge": "#2F7582",
    "skip": "#79AEB5",
    "fg": "#4E873B",
    "fg_fill": "#E3F1DC",
    "cg": "#B98512",
    "cg_fill": "#FFF0B8",
    "fdfm": "#BF5968",
    "fdfm_fill": "#F7E6E9",
    "blue_fill": "#E7EDF4",
    "purple": "#795C85",
    "purple_fill": "#E8D7ED",
    "peach": "#F2CDB0",
    "white": "#FFFFFF",
}


@dataclass(frozen=True)
class ArchitectureSpec:
    """Configuration values that must be represented by the manuscript figures."""

    model_name: str
    num_classes: int
    num_modalities: int
    base_channels: int
    modality_names: tuple[str, ...]
    encoder_channels: tuple[int, ...]
    fg_gim_stages: tuple[int, ...]
    fg_gim_embed_dims: tuple[int, ...]
    fg_gim_num_heads: int
    fg_gim_pool_sizes: tuple[tuple[int, int, int], ...]
    fg_gim_window_size: tuple[int, int, int]
    fg_gim_auxiliary_skip: bool
    fg_gim_modality_aware: bool
    fg_gim_relation_bias: bool
    fg_gim_edge_mode: str
    use_cg_gfm: bool
    cg_gfm_embed_dim: int
    cg_gfm_num_heads: int
    cg_gfm_num_layers: int
    cg_gfm_patch_size: tuple[int, int, int]
    cg_gfm_pos_grid_size: tuple[int, int, int]
    skip_fusion: str
    decoder_type: str
    decoder_frequency_position: str
    decoder_frequency_kernel_size: int
    decoder_frequency_stage_mapping: tuple[tuple[int, int], ...]
    decoder_frequency_gate_mode: str

    @property
    def encoder_level_labels(self) -> tuple[str, ...]:
        return tuple(f"L{index + 1}" for index in range(len(self.encoder_channels)))

    @property
    def fg_gim_level_labels(self) -> tuple[str, ...]:
        return tuple(f"L{index + 1}" for index in self.fg_gim_stages)

    @property
    def fused_channels(self) -> tuple[int, ...]:
        return tuple(self.num_modalities * channels for channels in self.encoder_channels)

    @property
    def decoder_feature_channels(self) -> tuple[int, ...]:
        return tuple(reversed(self.fused_channels))

    @property
    def decoder_labels(self) -> tuple[str, ...]:
        return tuple(f"D{index}" for index in range(len(self.encoder_channels)))

    @property
    def fdfm_mapping_labels(self) -> tuple[str, ...]:
        return tuple(f"D{source}→D{target}" for source, target in self.decoder_frequency_stage_mapping)

    @property
    def fg_pool_label(self) -> str:
        pool = self.fg_gim_pool_sizes[0]
        return "×".join(str(value) for value in pool)

    @property
    def fg_window_label(self) -> str:
        return "×".join(str(value) for value in self.fg_gim_window_size)

    @property
    def cg_patch_label(self) -> str:
        return "×".join(str(value) for value in self.cg_gfm_patch_size)

    @property
    def cg_pos_grid_label(self) -> str:
        return "×".join(str(value) for value in self.cg_gfm_pos_grid_size)


def _triple(value: Any, *, name: str) -> tuple[int, int, int]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must contain exactly three integers")
    result = tuple(int(item) for item in value)
    if any(item <= 0 for item in result):
        raise ValueError(f"{name} entries must be positive")
    return result  # type: ignore[return-value]


def _mapping(value: Any, *, name: str) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    pairs = tuple(tuple(int(item) for item in pair) for pair in value)
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError(f"{name} entries must contain source and target indices")
    return pairs  # type: ignore[return-value]


def _model_table(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    model = raw.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("configuration must define a [model] table")
    return model


def load_architecture_spec(config_path: Path) -> ArchitectureSpec:
    """Load and validate the current DG-CMFNet V2 figure contract."""

    with config_path.open("rb") as handle:
        model = _model_table(tomli.load(handle))

    num_modalities = int(model["num_modalities"])
    base_channels = int(model["base_ch"])
    fg_stages = tuple(int(value) for value in model["fg_gim_stages"])
    fg_embed_dims = tuple(int(value) for value in model["fg_gim_embed_dims"])
    pool_sizes = tuple(
        _triple(value, name=f"fg_gim_pool_sizes[{index}]")
        for index, value in enumerate(model["fg_gim_pool_sizes"])
    )
    encoder_channels = tuple(base_channels * (2**index) for index in range(6))

    spec = ArchitectureSpec(
        model_name=str(model["name"]),
        num_classes=int(model["num_classes"]),
        num_modalities=num_modalities,
        base_channels=base_channels,
        modality_names=MODALITY_NAMES,
        encoder_channels=encoder_channels,
        fg_gim_stages=fg_stages,
        fg_gim_embed_dims=fg_embed_dims,
        fg_gim_num_heads=int(model["fg_gim_num_heads"]),
        fg_gim_pool_sizes=pool_sizes,
        fg_gim_window_size=_triple(model["fg_gim_window_size"], name="fg_gim_window_size"),
        fg_gim_auxiliary_skip=bool(model["fg_gim_auxiliary_skip"]),
        fg_gim_modality_aware=bool(model["fg_gim_modality_aware"]),
        fg_gim_relation_bias=bool(model["fg_gim_relation_bias"]),
        fg_gim_edge_mode=str(model["fg_gim_edge_mode"]),
        use_cg_gfm=bool(model["use_cg_gfm"]),
        cg_gfm_embed_dim=int(model["cg_gfm_embed_dim"]),
        cg_gfm_num_heads=int(model["cg_gfm_num_heads"]),
        cg_gfm_num_layers=int(model["cg_gfm_num_layers"]),
        cg_gfm_patch_size=_triple(model["cg_gfm_patch_size"], name="cg_gfm_patch_size"),
        cg_gfm_pos_grid_size=_triple(model["cg_gfm_pos_grid_size"], name="cg_gfm_pos_grid_size"),
        skip_fusion=str(model["skip_fusion"]),
        decoder_type=str(model["decoder_type"]),
        decoder_frequency_position=str(model["decoder_frequency_position"]),
        decoder_frequency_kernel_size=int(model["decoder_frequency_kernel_size"]),
        decoder_frequency_stage_mapping=_mapping(
            model["decoder_frequency_stage_mapping"],
            name="decoder_frequency_stage_mapping",
        ),
        decoder_frequency_gate_mode=str(model["decoder_frequency_gate_mode"]),
    )
    validate_supported_spec(spec)
    return spec


def validate_supported_spec(spec: ArchitectureSpec) -> None:
    """Fail fast when the configured topology no longer matches this figure family."""

    expected = {
        "model_name": "dgcmfnet_V2",
        "num_classes": 4,
        "num_modalities": 4,
        "fg_gim_stages": (2, 3, 4),
        "fg_gim_embed_dims": (64, 128, 256),
        "fg_gim_num_heads": 4,
        "fg_gim_window_size": (3, 3, 3),
        "fg_gim_edge_mode": "all",
        "cg_gfm_embed_dim": 256,
        "cg_gfm_num_heads": 8,
        "cg_gfm_num_layers": 2,
        "cg_gfm_patch_size": (1, 1, 1),
        "cg_gfm_pos_grid_size": (4, 4, 4),
        "skip_fusion": "concat",
        "decoder_type": "frequency_guided",
        "decoder_frequency_position": "decoder_feature",
        "decoder_frequency_kernel_size": 3,
        "decoder_frequency_stage_mapping": ((0, 3), (1, 4), (2, 5)),
        "decoder_frequency_gate_mode": "residual",
    }
    for field, expected_value in expected.items():
        actual = getattr(spec, field)
        if actual != expected_value:
            raise ValueError(f"unsupported {field}: expected {expected_value!r}, got {actual!r}")

    if spec.encoder_channels != (8, 16, 32, 64, 128, 256):
        raise ValueError(f"unsupported encoder channels: {spec.encoder_channels!r}")
    if spec.fg_gim_pool_sizes != ((8, 8, 8),) * 3:
        raise ValueError(f"unsupported FG-GIM pool sizes: {spec.fg_gim_pool_sizes!r}")
    if not spec.fg_gim_auxiliary_skip:
        raise ValueError("the Nature vector contract requires FG-GIM auxiliary skip fusion")
    if not spec.fg_gim_modality_aware or not spec.fg_gim_relation_bias:
        raise ValueError("the Nature vector contract requires modality embeddings and relation bias")
    if not spec.use_cg_gfm:
        raise ValueError("the Nature vector contract requires CG-GFM at the bottleneck")
