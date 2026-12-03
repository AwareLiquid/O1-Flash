"""Checkpoint I/O with config + calibration metadata.

A checkpoint is not just a state_dict: the architecture config, label set,
temperature and evaluation metrics travel with it so a service can load
the exact model without guessing.  Legacy v1 checkpoints (saved before the
config was embedded) are still loadable through ``load_checkpoint(legacy=True)``.
"""

from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import torch

from .config import FlashConfig
from .model import O1Flash

VERSION = "1.1.0"


def config_to_dict(cfg: FlashConfig) -> dict[str, Any]:
    d = asdict(cfg)
    d["tau_init"] = list(d["tau_init"])
    return d


def config_from_dict(d: dict[str, Any]) -> FlashConfig:
    valid = {f.name for f in fields(FlashConfig)}
    kw = {k: v for k, v in d.items() if k in valid}
    if "tau_init" in kw:
        kw["tau_init"] = tuple(kw["tau_init"])
    return FlashConfig(**kw)


def save_checkpoint(path: str | Path, model: O1Flash,
                    cats: list[str] | None = None,
                    metrics: dict[str, Any] | None = None,
                    extra: dict[str, Any] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": VERSION,
        "config": config_to_dict(model.cfg),
        "model": model.state_dict(),
        "temperature": model.heads.get_temperature(),
        "cats": list(cats or []),
        "metrics": dict(metrics or {}),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return path


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu",
                    legacy: bool | None = None
                    ) -> tuple[O1Flash, dict[str, Any]]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if "config" in ckpt:
        cfg = config_from_dict(ckpt["config"])
    else:
        if legacy is False:
            raise ValueError(f"{path}: no config and legacy=False")
        # Historical checkpoint from before config embedding: the 200K
        # banking77 run used the v1 core, bidirectional + hybrid readout.
        cfg = FlashConfig(arch_version="v1", bidirectional=True,
                          hybrid_readout=True)

    model = O1Flash(cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    temp = ckpt.get("temperature") or {}
    if temp:
        model.heads.set_temperature(
            choice=temp.get("choice"), score=temp.get("score"),
            prob=temp.get("prob"))
    model.eval()
    return model, ckpt
