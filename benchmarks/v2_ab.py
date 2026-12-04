"""Controlled A/B: v1 final-state vs v2 per-token liquid vs GRU.

Same byte tokens, same d_model/layers, same mean-pool + linear 77-way head,
same steps and batch.  This isolates the per-token scan fix from the typed
readout and from the GRU baseline.

    python -m benchmarks.v2_ab --steps 2000 --d-model 96 --n-layers 2
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

from benchmarks.real_data_bench import load_banking77
from mt_flash.calibration import (apply_temperature, calibration_step,
                                 expected_calibration_error, fit_temperature)
from mt_flash.config import FlashConfig
from mt_flash.liquid_core import LiquidStateEncoder
from mt_flash.liquid_core_v2 import LiquidStateEncoderV2
from mt_flash.state_tokenizer import encode

HERE = Path(__file__).resolve().parent.parent
MAX_TOK = 64


class MeanHead(nn.Module):
    def __init__(self, d: int, n: int = 77):
        super().__init__()
        self.fc = nn.Linear(d, n)

    def forward(self, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).float()
        pooled = (y * m).sum(1) / m.sum(1).clamp_min(1.0)
        return self.fc(pooled)


class LiquidNet(nn.Module):
    def __init__(self, version: str, cfg: FlashConfig):
        super().__init__()
        self.enc = (LiquidStateEncoderV2(cfg) if version == "v2"
                    else LiquidStateEncoder(cfg))
        rd = cfg.d_model * (2 if cfg.bidirectional else 1) \
            + (cfg.d_model if cfg.hybrid_readout else 0)
        self.head = MeanHead(rd)

    def forward(self, ids, mask):
        y, _ = self.enc(ids)
        return self.head(y, mask)


class GRUNet(nn.Module):
    def __init__(self, d: int = 96, n: int = 77):
        super().__init__()
        self.emb = nn.Embedding(260, d, padding_idx=256)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.head = MeanHead(d, n)

    def forward(self, ids, mask):
        y, _ = self.gru(self.emb(ids))
        return self.head(y, mask)


def encode_rows(rows) -> list[torch.Tensor]:
    return [torch.tensor(encode(text, MAX_TOK), dtype=torch.long)
            for text, _ in rows]


def batch(ids_list, indices):
    ids = torch.nn.utils.rnn.pad_sequence(
        [ids_list[i] for i in indices], batch_first=True, padding_value=256)
    return ids, ids != 256


@torch.no_grad()
def evaluate(model, ids_list, indices, y, batch_size=64):
    model.eval()
    out = []
    for start in range(0, len(indices), batch_size):
        part = indices[start:start + batch_size]
        ids, mask = batch(ids_list, part)
        logits = model(ids, mask)
        out.append(torch.softmax(logits, -1))
    probs = torch.cat(out, 0)
    acc = (probs.argmax(-1) == y).float().mean().item()
    half = len(y) // 2
    ece_b = expected_calibration_error(probs[half:], y[half:])
    T = fit_temperature(probs[:half], y[:half])
    ece_a = expected_calibration_error(apply_temperature(probs[half:], T),
                                       y[half:])
    return acc, ece_b, ece_a, T


def train_one(kind, cfg, train_ids, test_ids, train_y, test_y,
              steps, batch_size, lr, seed, gru_d=160):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    if kind == "gru":
        model = GRUNet(gru_d)
    else:
        model = LiquidNet(kind, cfg)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    t0 = time.time()
    for step in range(steps):
        warm = 300
        prog = min(1.0, max(0.0, (step - warm) / max(1, steps - warm)))
        cur = lr * ((step + 1) / warm if step < warm else
                    0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = cur
        idx = [rng.randrange(len(train_y)) for _ in range(batch_size)]
        ids, mask = batch(train_ids, idx)
        targets = train_y[idx]
        logits = model(ids, mask)
        loss = calibration_step(torch.softmax(logits, -1), targets)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 500 == 0:
            print(f"  [{kind}] step {step+1}/{steps} loss {loss.item():.4f}",
                  flush=True)
    acc, eb, ea, T = evaluate(model, test_ids, list(range(len(test_y))), test_y)
    print(f"  [{kind}] acc {acc*100:.2f}%  ECE {eb:.3f}->{ea:.3f} "
          f"(T={T:.2f})  {time.time()-t0:.0f}s  {n_params/1e6:.2f}M",
          flush=True)
    return {"acc": acc, "ece": eb, "ece_calibrated": ea, "T": T,
            "params": n_params, "sec": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--d-proto", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gru-d", type=int, default=160,
                    help="GRU width; default 160 roughly matches v1 params")
    ap.add_argument("--models", default="v1,v2,gru")
    ap.add_argument("--out", default=str(HERE / "results" / "v2_ab.json"))
    args = ap.parse_args()

    train, test, cats = load_banking77()
    train_ids = encode_rows(train)
    test_ids = encode_rows(test)
    train_y = torch.tensor([y for _, y in train])
    test_y = torch.tensor([y for _, y in test])
    cfg = FlashConfig(d_model=args.d_model, n_layers=args.n_layers,
                      d_proto=args.d_proto, use_ffn=False,
                      bidirectional=True, hybrid_readout=True)
    results = {}
    for kind in args.models.split(","):
        print(f"=== {kind} (d={args.d_model}, L={args.n_layers}) ===", flush=True)
        results[kind] = train_one(kind, cfg, train_ids, test_ids, train_y,
                                  test_y, args.steps, args.batch, args.lr,
                                  args.seed, gru_d=args.gru_d)
    print(json.dumps(results, indent=1), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
