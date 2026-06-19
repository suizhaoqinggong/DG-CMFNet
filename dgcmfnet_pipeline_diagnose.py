#!/usr/bin/env python3
"""Time the native DG-CMFNet training pipeline by phase."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from torch.amp import autocast

from framework.core.device import build_grad_scaler, move_batch_to_device, resolve_device
from framework.registry.factories import (
    build_component_bundle,
    create_default_registries,
    load_merged_experiment_config,
)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return ordered[idx]


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p90": 0.0, "max": 0.0, "sum": 0.0}
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p90": percentile(values, 0.90),
        "max": max(values),
        "sum": sum(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", default="configs/experiment.brats2020.toml")
    parser.add_argument("--model", default="configs/model.dgcmfnet.toml")
    parser.add_argument("--batches", type=int, default=80)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--prefetch-factor", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--no-metrics", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    config = load_merged_experiment_config(args.configs, args.model)
    data_cfg = config.setdefault("data", {})
    trainer_cfg = config.setdefault("trainer", {})
    trainer_cfg["device"] = args.device
    if args.num_workers is not None:
        data_cfg["num_workers"] = args.num_workers
        data_cfg["persistent_workers"] = args.num_workers > 0
    if args.prefetch_factor is not None:
        data_cfg["prefetch_factor"] = args.prefetch_factor
    if args.batch_size is not None:
        data_cfg["batch_size"] = args.batch_size

    registries = create_default_registries()
    bundle = build_component_bundle(config, registries)

    device = resolve_device(args.device)
    model = bundle.model.to(device)
    task = bundle.task
    optimizer = bundle.optimizer
    train_loader = bundle.train_loader
    metrics = bundle.train_metrics
    amp = bool(trainer_cfg.get("amp", False))
    grad_clip_norm = trainer_cfg.get("grad_clip_norm")
    grad_clip_norm = float(grad_clip_norm) if grad_clip_norm is not None else None
    scaler = build_grad_scaler(amp)
    device_type = str(device).split(":")[0]

    print(
        "CONFIG "
        + json.dumps(
            {
                "batch_size": data_cfg.get("batch_size"),
                "num_workers": data_cfg.get("num_workers"),
                "pin_memory": data_cfg.get("pin_memory"),
                "persistent_workers": data_cfg.get("persistent_workers"),
                "prefetch_factor": data_cfg.get("prefetch_factor"),
                "augment_train": data_cfg.get("augment_train"),
                "crop_size": data_cfg.get("crop_size"),
                "amp": amp,
                "device": str(device),
                "batches": args.batches,
                "warmup": args.warmup,
                "metrics": not args.no_metrics,
            },
            sort_keys=True,
        ),
        flush=True,
    )

    model.train()
    metrics.reset()
    iterator = iter(train_loader)
    timings: dict[str, list[float]] = {
        "data_wait": [],
        "h2d": [],
        "compute": [],
        "metrics": [],
        "step_total": [],
    }

    total_iters = args.warmup + args.batches
    for step in range(total_iters):
        step_start = time.perf_counter()

        t0 = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        t1 = time.perf_counter()

        batch = move_batch_to_device(batch, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t2 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device_type, enabled=amp):
            outputs = model(batch)
            loss = task.compute_loss(outputs, batch)

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t3 = time.perf_counter()

        if not args.no_metrics:
            preds = task.postprocess_outputs(outputs)
            targets = task.extract_targets(batch)
            metrics.update(preds, targets)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        t4 = time.perf_counter()

        if step >= args.warmup:
            timings["data_wait"].append(t1 - t0)
            timings["h2d"].append(t2 - t1)
            timings["compute"].append(t3 - t2)
            timings["metrics"].append(t4 - t3)
            timings["step_total"].append(t4 - step_start)

        if step == args.warmup - 1:
            print("WARMUP_DONE", flush=True)
        if step >= args.warmup and (step - args.warmup + 1) % 10 == 0:
            print(
                f"PROGRESS measured={step - args.warmup + 1}/{args.batches} "
                f"loss={loss.detach().item():.4f}",
                flush=True,
            )

    summary: dict[str, Any] = {name: summarize(values) for name, values in timings.items()}
    total = summary["step_total"]["sum"] or 1.0
    summary["shares"] = {
        name: summary[name]["sum"] / total
        for name in ("data_wait", "h2d", "compute", "metrics")
    }
    print("SUMMARY " + json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
