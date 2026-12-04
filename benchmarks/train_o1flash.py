"""Train O1-Flash v2 on banking77 (real intent routing).

This is the complete training entry point for the corrected per-token
liquid core.  It precomputes byte ids once, trains with the calibrated
objective (Brier + decision CE), fits a post-hoc temperature on a held-out
half of the official test split, and saves a self-describing checkpoint.

Examples:
    python -m benchmarks.train_o1flash --steps 6000 --d-model 256 --n-layers 4
    python -m benchmarks.train_o1flash --steps 300 --limit-train 2000 --out checkpoints/smoke.pt

The baseline for comparison is ``decision_v2_gru.pt`` (1.75M GRU,
78.28% / ECE 0.049 after temperature scaling).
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
from mt_flash.calibration import (calibration_step, expected_calibration_error,
                                 fit_temperature, apply_temperature)
from mt_flash.checkpoint import save_checkpoint
from mt_flash.config import FlashConfig
from mt_flash.model import O1Flash
from mt_flash.schema import ChoiceQuestion
from mt_flash.state_tokenizer import encode

HERE = Path(__file__).resolve().parent.parent


def encode_rows(rows, max_tok: int) -> list[torch.Tensor]:
    return [torch.tensor(encode(text, max_tok), dtype=torch.long)
            for text, _ in rows]


def collate(ids_list, indices, pad_id: int = 256):
    ids = torch.nn.utils.rnn.pad_sequence(
        [ids_list[i] for i in indices], batch_first=True, padding_value=pad_id)
    return ids, ids != pad_id


@torch.no_grad()
def predict_probs(model, ids_list, indices, q, device, batch: int = 64):
    model.eval()
    out = []
    for start in range(0, len(indices), batch):
        part = indices[start:start + batch]
        ids, mask = collate(ids_list, part)
        ids, mask = ids.to(device), mask.to(device)
        y = model(ids)
        out.append(model.heads.train_forward(y, [q], pad_mask=mask)["intent"].cpu())
    return torch.cat(out, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--max-tok", type=int, default=64)
    ap.add_argument("--pool", choices=("mean", "attention"), default="mean")
    ap.add_argument("--ordinal", action="store_true")
    ap.add_argument("--selective", action="store_true")
    ap.add_argument("--scan-mode", choices=("chunked", "sequential"),
                    default="chunked")
    ap.add_argument("--no-ffn", action="store_true")
    ap.add_argument("--no-hybrid", action="store_true")
    ap.add_argument("--no-bidirectional", action="store_true")
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-test", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu",
                    help="cpu (default, reliable) or cuda")
    ap.add_argument("--val-every", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=5000,
                    help="periodic checkpoint (0 = only at the end)")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--out", default=str(HERE / "checkpoints" / "o1flash_v2_banking77.pt"))
    args = ap.parse_args()

    train, test, cats = load_banking77()
    if args.limit_train:
        train = train[:args.limit_train]
    if args.limit_test:
        test = test[:args.limit_test]
    q = ChoiceQuestion(id="intent", options=tuple(cats),
                       prompt="route the customer message to one intent")

    cfg = FlashConfig(
        arch_version="v2", d_model=args.d_model, n_layers=args.n_layers,
        max_seq_len=args.max_tok,
        pool_mode=args.pool, ordinal_score=args.ordinal,
        selective_decay=args.selective, scan_mode=args.scan_mode,
        use_ffn=not args.no_ffn,
        hybrid_readout=not args.no_hybrid,
        bidirectional=not args.no_bidirectional,
    )
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    model = O1Flash(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== O1-Flash v2 ({n_params/1e6:.2f}M params, {args.steps} steps, "
          f"pool={args.pool}, ffn={not args.no_ffn}) ===", flush=True)

    train_ids = encode_rows(train, args.max_tok)
    test_ids = encode_rows(test, args.max_tok)
    train_y = torch.tensor([y for _, y in train])
    test_y = torch.tensor([y for _, y in test])
    rng = random.Random(args.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    t0 = time.time()

    model.train()
    for step in range(args.steps):
        if step < args.warmup:
            cur = args.lr * (step + 1) / max(args.warmup, 1)
        else:
            prog = min(1.0, max(0.0, (step - args.warmup) /
                               max(1, args.steps - args.warmup)))
            cur = args.lr * (args.min_lr_ratio +
                             (1 - args.min_lr_ratio) * 0.5 *
                             (1 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = cur

        idx = [rng.randrange(len(train)) for _ in range(args.batch)]
        ids, mask = collate(train_ids, idx)
        ids, mask = ids.to(device), mask.to(device)
        targets = train_y[idx].to(device)
        opt.zero_grad()
        if use_amp:
            with torch.amp.autocast("cuda"):
                y = model(ids)
                probs = model.heads.train_forward(y, [q], pad_mask=mask)["intent"]
                loss = calibration_step(probs, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            y = model(ids)
            probs = model.heads.train_forward(y, [q], pad_mask=mask)["intent"]
            loss = calibration_step(probs, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if (step + 1) % args.log_every == 0:
            print(f"  step {step+1}/{args.steps} loss {loss.item():.4f} "
                  f"lr {cur:.2e} {(step+1)/(time.time()-t0):.1f} step/s",
                  flush=True)
        if args.val_every and (step + 1) % args.val_every == 0:
            v_idx = list(range(min(512, len(test))))
            p = predict_probs(model, test_ids, v_idx, q, device)
            acc = (p.argmax(-1) == test_y[v_idx]).float().mean().item()
            print(f"  [val] step {step+1} acc {acc:.4f}", flush=True)
            model.train()
        if args.save_every and (step + 1) % args.save_every == 0:
            save_checkpoint(args.out, model, cats=cats,
                            metrics={"step": step + 1, "partial": True,
                                     "loss": float(loss.item())})
            print(f"  [saved] {args.out} @ step {step+1}", flush=True)

    # -- final eval: raw probs, temperature on the first half -------------
    all_idx = list(range(len(test)))
    probs = predict_probs(model, test_ids, all_idx, q, device)
    acc = (probs.argmax(-1) == test_y).float().mean().item()
    half = len(test_y) // 2
    ece_before = expected_calibration_error(probs[half:], test_y[half:])
    T = fit_temperature(probs[:half], test_y[:half])
    cal = apply_temperature(probs[half:], T)
    ece_after = expected_calibration_error(cal, test_y[half:])
    model.heads.set_temperature(choice=T)

    metrics = {
        "acc": acc, "ece": ece_before, "ece_calibrated": ece_after,
        "temperature": T, "n_params": n_params,
        "n_train": len(train), "n_test": len(test),
        "n_classes": len(cats), "steps": args.steps,
        "train_sec": round(time.time() - t0, 1),
        "config": {"d_model": args.d_model, "n_layers": args.n_layers,
                   "max_tok": args.max_tok, "pool": args.pool,
                   "ffn": not args.no_ffn,
                   "hybrid": not args.no_hybrid,
                   "bidirectional": not args.no_bidirectional},
    }
    out = save_checkpoint(args.out, model, cats=cats, metrics=metrics)
    print(json.dumps(metrics, indent=1), flush=True)
    print(f"saved: {out} ({out.stat().st_size/1e6:.2f} MB)", flush=True)

    res_dir = HERE / "results"
    res_dir.mkdir(exist_ok=True)
    res_path = res_dir / f"{Path(args.out).stem}.json"
    res_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"result: {res_path}", flush=True)


if __name__ == "__main__":
    main()
