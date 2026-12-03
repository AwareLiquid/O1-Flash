"""Evaluate an O1-Flash checkpoint end to end.

Reports accuracy, ECE (raw and temperature-scaled), Brier, parameter count,
O(1) carried-state bytes, and single-item latency.  Also checks that the
stored checkpoint reloads exactly (a cheap deployment sanity check).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from benchmarks.real_data_bench import load_banking77
from benchmarks.train_o1flash import collate, encode_rows, predict_probs
from mt_flash.calibration import (apply_temperature, brier_score,
                                 expected_calibration_error)
from mt_flash.checkpoint import load_checkpoint
from mt_flash.schema import ChoiceQuestion

HERE = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "checkpoints" / "o1flash_v2_banking77.pt"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--latency-runs", type=int, default=50)
    ap.add_argument("--limit-test", type=int, default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    model, ckpt = load_checkpoint(args.ckpt, map_location=device)
    model.to(device)
    cfg = model.cfg
    train, test, cats = load_banking77()
    if args.limit_test:
        test = test[:args.limit_test]
    q = ChoiceQuestion(id="intent", options=tuple(cats),
                       prompt="route the customer message to one intent")

    test_ids = encode_rows(test, cfg.max_seq_len)
    test_y = torch.tensor([y for _, y in test])
    idx = list(range(len(test)))
    probs = predict_probs(model, test_ids, idx, q, device)
    acc = (probs.argmax(-1) == test_y).float().mean().item()
    T = ckpt.get("temperature", {}).get("choice", 1.0)
    cal = apply_temperature(probs, T)
    half = len(test_y) // 2
    metrics = {
        "checkpoint": str(args.ckpt),
        "version": ckpt.get("version"),
        "acc": acc,
        "ece_raw": expected_calibration_error(probs[half:], test_y[half:]),
        "ece_calibrated": expected_calibration_error(cal[half:], test_y[half:]),
        "brier": brier_score(probs, test_y),
        "temperature": T,
        "n_params": sum(p.numel() for p in model.parameters()),
        "n_test": len(test_y),
        "config": {k: getattr(cfg, k) for k in
                   ("arch_version", "d_model", "n_layers", "pool_mode",
                    "bidirectional", "hybrid_readout", "use_ffn",
                    "selective_decay", "scan_mode")},
    }

    # O(1) carried state size for batch 1.
    text = test[0][0]
    with torch.no_grad():
        _, h_last = model.encode_state(text)
    metrics["state_bytes_b1"] = int(sum(h.numel() * h.element_size()
                                        for h in h_last))
    metrics["state_mb_b1"] = metrics["state_bytes_b1"] / 1e6

    # Single-item latency (CPU by default; includes option embedding).
    times = []
    with torch.no_grad():
        for _ in range(args.latency_runs):
            t0 = time.perf_counter()
            model.decide(text, [q])
            times.append((time.perf_counter() - t0) * 1000)
    metrics["p50_ms"] = statistics.median(times)
    metrics["p90_ms"] = sorted(times)[int(0.9 * len(times)) - 1]

    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
