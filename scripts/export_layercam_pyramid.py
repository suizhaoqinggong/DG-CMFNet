#!/usr/bin/env python3
"""Export decoder LayerCAM pyramids for comparable 3D segmentation models.

For each selected validation case, the script captures the post-stage decoder
features D5 -> D1.  In frequency-guided decoders, the captured tensor is the
output of the guidance module so that the feature is comparable to the tensor
actually passed to the following decoder stage/classifier.

The scalar LayerCAM target is the mean predicted whole-tumour probability
inside the input-derived brain mask::

    mean_{v in brain}(1 - softmax(z(v))_background).

Ground truth is not used to generate the heatmap.  It is exported only for
retrospective localization screening and figure contours.  LayerCAM is
computed without selecting individual feature channels:
ReLU(sum_c(ReLU(dy/dA_c) * A_c)).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from framework.core.device import move_batch_to_device, resolve_device  # noqa: E402
from framework.registry.defaults import create_default_registries  # noqa: E402
from framework.registry.factories import build_component_bundle, load_toml  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--case", action="append", dest="cases", required=True)
    parser.add_argument(
        "--storage-dtype",
        choices=("float16", "float32"),
        default="float16",
        help="LayerCAM storage dtype; computation always uses float32",
    )
    return parser.parse_args()


def select_batch(batch: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "signal": batch["signal"][index : index + 1],
        "label": batch["label"][index : index + 1],
        "id": [batch["id"][index]],
        "meta": [batch["meta"][index]],
    }


def decoder_stage_modules(model: torch.nn.Module) -> list[tuple[str, torch.nn.Module]]:
    decoder = getattr(model, "decoder", None)
    ups = getattr(decoder, "ups", None)
    boundary_guidance = getattr(decoder, "_boundary_guidance", {})
    frequency_guidance = getattr(decoder, "frequency_guidance", None)

    if isinstance(ups, torch.nn.ModuleList):
        raw_stage_modules = list(ups)
        final_projection = None
    else:
        conv_names = ("conv_5", "conv_4", "conv_3", "conv_2", "conv_1")
        raw_stage_modules = [getattr(decoder, name, None) for name in conv_names]
        if not all(isinstance(module, torch.nn.Module) for module in raw_stage_modules):
            raise AttributeError(
                "Expected either model.decoder.ups or V2 decoder conv_5 ... conv_1 stages"
            )
        final_projection = getattr(decoder, "conv", None)
        if not isinstance(final_projection, torch.nn.Module):
            raise AttributeError("Expected the V2 decoder to expose its final decoder.conv projection")

    modules: list[tuple[str, torch.nn.Module]] = []
    num_stages = len(raw_stage_modules)
    for up_index, raw_module in enumerate(raw_stage_modules):
        feature_index = up_index + 1
        label = f"D{num_stages - up_index}"
        if final_projection is not None and feature_index == num_stages:
            modules.append((label, final_projection))
            continue
        guidance = boundary_guidance.get(feature_index)
        if guidance is None:
            modules.append((label, raw_module))
            continue
        key, _semantic_index = guidance
        if not isinstance(frequency_guidance, torch.nn.ModuleDict):
            raise AttributeError("Frequency-guided decoder is missing frequency_guidance")
        modules.append((label, frequency_guidance[key]))
    return modules


def main() -> int:
    args = parse_args()
    requested_cases = set(args.cases)
    run_dir = args.run_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    method_dir = output_dir / args.label
    cases_dir = method_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    config = load_toml(run_dir / "experiment.snapshot.toml")
    bundle = build_component_bundle(config, create_default_registries())
    checkpoint_path = run_dir / "checkpoints" / "best.pt"
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    bundle.model.load_state_dict(payload["state_dict"])
    device = resolve_device(args.device)
    model = bundle.model.to(device).eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    stage_modules = decoder_stage_modules(model)
    layer_names = [name for name, _module in stage_modules]
    captured: dict[str, torch.Tensor] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def make_hook(name: str):
        def hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            if not isinstance(output, torch.Tensor):
                raise RuntimeError(f"Decoder stage {name} did not return a tensor")
            output.retain_grad()
            captured[name] = output

        return hook

    for name, module in stage_modules:
        handles.append(module.register_forward_hook(make_hook(name)))

    saved_cases: set[str] = set()
    storage_dtype = np.float16 if args.storage_dtype == "float16" else np.float32
    try:
        for batch in bundle.val_loader:
            for batch_index, case_id_raw in enumerate(batch["id"]):
                case_id = str(case_id_raw)
                if case_id not in requested_cases:
                    continue

                sample = move_batch_to_device(select_batch(batch, batch_index), device)
                sample["signal"] = sample["signal"].detach().requires_grad_(True)
                captured.clear()
                logits = model(sample)
                target = sample["label"]
                brain_mask_tensor = torch.any(sample["signal"].abs() > 1e-6, dim=1)
                foreground_probability = 1.0 - torch.softmax(logits, dim=1)[:, 0, ...]
                score = foreground_probability[brain_mask_tensor].mean()
                score.backward()

                if list(captured) != layer_names:
                    raise RuntimeError(
                        f"Unexpected captured stages for {case_id}: {list(captured)}; expected {layer_names}"
                    )

                output_shape = logits.shape[2:]
                layercams: list[np.ndarray] = []
                stage_shapes: dict[str, list[int]] = {}
                for name in layer_names:
                    activation = captured[name]
                    gradient = activation.grad
                    if gradient is None:
                        raise RuntimeError(f"Decoder stage {name} has no gradient for {case_id}")
                    cam = torch.sum(torch.relu(gradient.float()) * activation.float(), dim=1, keepdim=True)
                    cam = torch.relu(cam)
                    if cam.shape[2:] != output_shape:
                        cam = F.interpolate(cam, size=output_shape, mode="trilinear", align_corners=False)
                    layercams.append(cam[0, 0].detach().cpu().numpy().astype(storage_dtype))
                    stage_shapes[name] = list(activation.shape[2:])

                signal_np = sample["signal"][0].detach().cpu().numpy().astype(np.float32)
                target_np = target[0].detach().cpu().numpy().astype(np.uint8)
                prediction_np = torch.argmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.uint8)
                brain_mask = np.any(np.abs(signal_np) > 1e-6, axis=0)
                np.savez_compressed(
                    cases_dir / f"{case_id}.npz",
                    flair=signal_np[3],
                    target=target_np,
                    prediction=prediction_np,
                    brain_mask=brain_mask.astype(np.uint8),
                    layercam=np.stack(layercams, axis=0),
                    layer_names=np.asarray(layer_names),
                    target_score=np.float32(score.detach().cpu()),
                )
                saved_cases.add(case_id)
                print(
                    f"{args.label:10s} {case_id}: score={score.item():.5f} "
                    f"layers={layer_names} shapes={stage_shapes}",
                    flush=True,
                )

                del logits, score, foreground_probability, sample
                captured.clear()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        for handle in handles:
            handle.remove()

    missing = requested_cases - saved_cases
    if missing:
        raise RuntimeError(f"Requested cases not found in validation split: {sorted(missing)}")

    manifest = {
        "method": args.label,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": payload.get("epoch"),
        "checkpoint_metrics": payload.get("metrics"),
        "layer_names": layer_names,
        "layercam_definition": "ReLU(sum_c(ReLU(dy/dA_c) * A_c))",
        "target_definition": "mean predicted WT probability inside the input-derived brain mask",
        "ground_truth_used_for_layercam": False,
        "stored_order": "layer,Z,X,Y",
        "storage_dtype": args.storage_dtype,
        "saved_cases": sorted(saved_cases),
    }
    (method_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=True), encoding="utf-8"
    )
    print(f"Saved {len(saved_cases)} cases to {method_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
