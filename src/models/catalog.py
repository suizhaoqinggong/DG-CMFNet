"""Model registry catalog."""

from typing import cast

from framework.contracts.model import ModelAdapter
from framework.registry.registry import Registry

from .attention_unet import AttentionUNet
from .dgcmfnet import DGCMFNet
from .nnformer_adapter import NnFormerAdapter
from .nnunet_adapter import NnUNetAdapter
from .segformer3d_adapter import SegFormer3DAdapter
from .shared_encoder_concat_unet import BaselineV2, DGCMFNetV2, SharedEncoderConcatUNet
from .simple_net import SimpleNet
from .swinunetr_adapter import SwinUNETRAdapter
from .unet_variants import (
    DenseUNet3D,
    NestedFormerAdapter,
    ResUNet3D,
    SlimUNETRAdapter,
    TransBTSAdapter,
    UNet3D,
)
from .vtunet_adapter import VTUNetAdapter

ModelFactory = type[ModelAdapter]

MODEL_REGISTRY_TABLE: dict[str, ModelFactory] = {
    "simple_net": cast(ModelFactory, SimpleNet),
    "dgcmfnet": cast(ModelFactory, DGCMFNet),
    "unet": cast(ModelFactory, UNet3D),
    "resunet": cast(ModelFactory, ResUNet3D),
    "dense_unet": cast(ModelFactory, DenseUNet3D),
    "attention_unet": cast(ModelFactory, AttentionUNet),
    "transbts": cast(ModelFactory, TransBTSAdapter),
    "nestedformer": cast(ModelFactory, NestedFormerAdapter),
    "slim_unetr": cast(ModelFactory, SlimUNETRAdapter),
    "nnformer": cast(ModelFactory, NnFormerAdapter),
    "nnunet": cast(ModelFactory, NnUNetAdapter),
    "segformer3d": cast(ModelFactory, SegFormer3DAdapter),
    "vtunet": cast(ModelFactory, VTUNetAdapter),
    "swinunetr": cast(ModelFactory, SwinUNETRAdapter),
    "baseline_V2": cast(ModelFactory, BaselineV2),
    "dgcmfnet_V2": cast(ModelFactory, DGCMFNetV2),
    "shared_encoder_concat_unet": cast(ModelFactory, SharedEncoderConcatUNet),
}


def register_models(registry: Registry[ModelAdapter]) -> None:
    """Register all models into the given registry."""
    for name, factory in MODEL_REGISTRY_TABLE.items():
        registry.register(name, factory)
