"""Fine-tune the v2 liquid student on the JevBench routing label set.

Starts from the 20K distilled checkpoint and mixes synthetic routing items
(exact public label names/descriptions, authored templates) with replay
items from the non-public decision corpus so other families do not collapse.

    python -m benchmarks.gen_routing_corpus routing.jsonl --n 2400 --seed 0
    python -m benchmarks.finetune_routing --routing routing.jsonl --replay calib.jsonl \
        --steps 1500 --out checkpoints/o1flash_v2_routing.pt
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.decision_train import decision_scores, embed_options
from benchmarks.gen_routing_corpus import CRITERIA, INSTRUCTIONS, LABELS
from benchmarks.train_o1flash import collate, encode_rows
from benchmarks.train_optionsets import batch_tensors
from mt_flash.calibration import calibration_step
from mt_flash.checkpoint import load_checkpoint, save_checkpoint
from mt_flash.schema import ChoiceQuestion

HERE = Path(__file__).resolve().parent.parent


def routing_batch(model, rows, device):
    ids = torch.nn.utils.rnn.pad_sequence(
        [model._ids_for(r["state"] + "\n" + r["instructions"])
         for r in rows], batch_first=True, padding_value=256).to(device)
    mask = ids != 256
    targets = torch.tensor([LABELS.index(r["expected"]) for r in rows],
                           device=device)
    return ids, mask, targets


@torch.no_grad()
def eval_routing(model, rows, device):
    model.eval()
    correct = 0
    q = ChoiceQuestion(id="route", options=tuple(
        f"{lab}: {CRITERIA[lab]}" for lab in LABELS), prompt=INSTRUCTIONS)
    for start in range(0, len(rows), 64):
        chunk = rows[start:start + 64]
        ids, mask, targets = routing_batch(model, chunk, device)
        y = model(ids)
        probs = model.heads.choice_probs(y, q, pad_mask=mask)
        correct += int((probs.argmax(-1) == targets).sum())
    model.train()
    return correct / max(len(rows), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(HERE / "checkpoints" /
                                          "o1flash_v2_distill_banking77_20k.pt"))
    ap.add_argument("--routing", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--routing-batch", type=int, default=8)
    ap.add_argument("--replay-batch", type=int, default=8)
    ap.add_argument("--replay-weight", type=float, default=1.0)
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--out", default=str(HERE / "checkpoints" /
                                         "o1flash_v2_routing.pt"))
    args = ap.parse_args()

    routing = [json.loads(l) for l in open(args.routing, encoding="utf-8")]
    replay = [json.loads(l) for l in open(args.replay, encoding="utf-8")]
    replay = [r for r in replay if r.get("family") != "intent"]
    rng = random.Random(args.seed)
    rng.shuffle(routing)
    n_val = max(32, int(len(routing) * 0.2))
    val, routing = routing[:n_val], routing[n_val:]
    print(f"routing {len(routing)} train / {len(val)} val; replay {len(replay)}",
          flush=True)

    model, ckpt = load_checkpoint(args.base, map_location=args.device)
    model.to(args.device)
    device = torch.device(args.device)
    if args.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    model.train()
    print(f"base acc(routing val) {eval_routing(model, val, device):.3f}",
          flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    t0 = time.time()
    for step in range(args.steps):
        if step < args.warmup:
            cur = args.lr * (step + 1) / max(1, args.warmup)
        else:
            prog = min(1.0, (step - args.warmup) /
                       max(1, args.steps - args.warmup))
            cur = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = cur

        r_rows = [routing[rng.randrange(len(routing))]
                  for _ in range(args.routing_batch)]
        ids, mask, targets = routing_batch(model, r_rows, device)
        q = ChoiceQuestion(id="route", options=tuple(
            f"{lab}: {CRITERIA[lab]}" for lab in LABELS), prompt=INSTRUCTIONS)
        y = model(ids)
        p_route = model.heads.choice_probs(y, q, pad_mask=mask)
        loss_r = calibration_step(p_route, targets)

        loss = loss_r
        if args.replay_weight > 0 and args.replay_batch > 0:
            p_rows = [replay[rng.randrange(len(replay))]
                      for _ in range(args.replay_batch)]
            p_ids, p_mask, p_targets = batch_tensors(model, p_rows, device)
            py = model(p_ids)
            opts, omask = embed_options(model.heads, p_rows, device)
            p_scores = decision_scores(model.heads, py, opts, omask, p_mask)
            loss_p = calibration_step(torch.softmax(p_scores, -1), p_targets)
            loss = loss + args.replay_weight * loss_p
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % args.log_every == 0:
            print(f"  step {step+1}/{args.steps} loss {loss.item():.4f} "
                  f"{(step+1)/(time.time()-t0):.1f} step/s", flush=True)

    acc = eval_routing(model, val, device)
    metrics = {"routing_val_acc": acc, "steps": args.steps,
               "n_params": sum(p.numel() for p in model.parameters()),
               "train_sec": round(time.time() - t0, 1)}
    out = save_checkpoint(args.out, model, cats=ckpt.get("cats", []),
                          metrics=metrics)
    print(json.dumps(metrics, indent=1), flush=True)
    print(f"saved: {out}", flush=True)


if __name__ == "__main__":
    main()
