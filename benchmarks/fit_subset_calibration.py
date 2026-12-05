"""Fit a subset temperature on non-public decision-corpus items.

The full-77 checkpoint carries a temperature fit on banking77.  At serving
time a caller may pass a smaller candidate set; the service uses raw
softmax (T=1.0) for those.  This script fits a *subset* temperature on a
held-out decision corpus (fact / noul / routing / extraction / ordinal;
intent rows are excluded to avoid banking77 train leakage), checks it on
the other half, and writes a copy of the checkpoint with
``subset_temperature`` metadata.

    python -m benchmarks.gen_decision_corpus calib.jsonl --per-family 800 --seed 42
    python -m benchmarks.fit_subset_calibration --ckpt checkpoints/o1flash_v2_distill_banking77_20k.pt \
        --corpus calib.jsonl --out checkpoints/o1flash_v2_distill_banking77_20k_cal.pt
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from benchmarks.decision_train import decision_scores, embed_options
from benchmarks.train_optionsets import batch_tensors
from mt_flash.calibration import (apply_temperature, expected_calibration_error,
                                 fit_temperature)
from mt_flash.checkpoint import load_checkpoint, save_checkpoint

HERE = Path(__file__).resolve().parent.parent


@torch.no_grad()
def collect(model, rows, device, batch=64):
    probs, targets = [], []
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        ids, mask, tgt = batch_tensors(model, chunk, device)
        y = model(ids)
        opts, omask = embed_options(model.heads, chunk, device)
        scores = decision_scores(model.heads, y, opts, omask, mask)
        probs.append(torch.softmax(scores, -1).cpu())
        targets.append(tgt.cpu())
    return torch.cat(probs, 0), torch.cat(targets, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.corpus, encoding="utf-8")
            if line.strip()]
    rows = [r for r in rows if r.get("family") != "intent"]
    random.Random(args.seed).shuffle(rows)
    model, ckpt = load_checkpoint(args.ckpt, map_location=args.device)
    model.to(args.device)
    probs, targets = collect(model, rows, torch.device(args.device))
    half = len(rows) // 2
    fit_p, fit_y = probs[:half], targets[:half]
    ev_p, ev_y = probs[half:], targets[half:]
    T = fit_temperature(fit_p, fit_y)
    acc = (ev_p.argmax(-1) == ev_y).float().mean().item()
    ece_b = expected_calibration_error(ev_p, ev_y)
    ece_a = expected_calibration_error(apply_temperature(ev_p, T), ev_y)
    metrics = {
        "n": len(rows), "acc": acc, "temperature": T,
        "ece_raw": ece_b, "ece_calibrated": ece_a,
        "corpus": str(args.corpus), "families": sorted({r["family"] for r in rows}),
    }
    print(json.dumps(metrics, indent=1), flush=True)

    # Persist the subset temperature next to the existing full-77 one.
    model, ckpt = load_checkpoint(args.ckpt, map_location="cpu")
    out = save_checkpoint(args.out, model, cats=ckpt.get("cats", []),
                          metrics=metrics,
                          extra={"subset_temperature": T,
                                 "subset_calibration": metrics})
    print(f"saved: {out}", flush=True)


if __name__ == "__main__":
    main()
