"""Measure calibration on per-row option subsets (the service shape).

The banking77 checkpoints are trained on all 77 options.  At serving time a
caller may pass a smaller candidate set; this script samples repeated
4-option sets, measures accuracy/ECE, and fits a subset temperature on a
held-out half.

    python -m benchmarks.subset_calibration --ckpt checkpoints/o1flash_v2_distill_banking77_20k.pt
"""
from __future__ import annotations

import argparse
import json
import random

import torch

from benchmarks.real_data_bench import load_banking77
from benchmarks.train_o1flash import encode_rows
from benchmarks.train_optionsets import batch_tensors, sample_rows
from benchmarks.decision_train import decision_scores, embed_options
from mt_flash.calibration import (apply_temperature, expected_calibration_error,
                                 fit_temperature)
from mt_flash.checkpoint import load_checkpoint


@torch.no_grad()
def collect(model, test, test_ids, cats, device, k=4, repeats=3, seed=0):
    model.eval()
    rng = random.Random(seed)
    probs, targets = [], []
    for _ in range(repeats):
        for start in range(0, len(test), 64):
            chunk = list(range(start, min(start + 64, len(test))))
            rows = sample_rows(chunk, test, cats, rng, k, k)
            ids, mask, tgt = batch_tensors(model, rows, device)
            y = model(ids)
            opts, omask = embed_options(model.heads, rows, device)
            scores = decision_scores(model.heads, y, opts, omask, mask)
            probs.append(torch.softmax(scores, -1).cpu())
            targets.append(tgt.cpu())
    return torch.cat(probs, 0), torch.cat(targets, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model, ckpt = load_checkpoint(args.ckpt, map_location=args.device)
    model.to(args.device)
    _, test, cats = load_banking77()
    ids = encode_rows(test, model.cfg.max_seq_len)
    probs, targets = collect(model, test, ids, cats,
                             torch.device(args.device),
                             k=args.k, repeats=args.repeats)
    acc = (probs.argmax(-1) == targets).float().mean().item()
    half = len(targets) // 2
    ece_b = expected_calibration_error(probs[half:], targets[half:])
    T = fit_temperature(probs[:half], targets[:half])
    ece_a = expected_calibration_error(apply_temperature(probs[half:], T),
                                       targets[half:])
    out = {"checkpoint": args.ckpt, "k": args.k, "repeats": args.repeats,
           "n": len(targets), "acc": acc, "ece_raw": ece_b,
           "ece_calibrated": ece_a, "subset_temperature": T}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
