"""Fine-tune a frozen-encoder task-family expert on a fixed label set.

The expert is routed only for its own label set, so it does not need replay:
specialisation is the point.  Training uses the differentiable option head
(``choice_probs``), unlike ``decision_train.embed_options`` which is
deliberately no-grad for batch option encoding.

    python -m benchmarks.finetune_expert --corpus intent.jsonl --steps 600 \
        --freeze-encoder --out checkpoints/o1flash_v2_intent_expert.pt
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from benchmarks.decision_train import option_text
from benchmarks.train_optionsets import batch_tensors
from mt_flash.calibration import calibration_step
from mt_flash.checkpoint import load_checkpoint, save_checkpoint
from mt_flash.schema import ChoiceQuestion

HERE = Path(__file__).resolve().parent.parent


def question_for(rows):
    labels = list(rows[0]["labels"])
    options = tuple(option_text(rows[0], lab) for lab in labels)
    return ChoiceQuestion(id="expert", options=options,
                          prompt=rows[0].get("instructions", "") or ""), labels


@torch.no_grad()
def eval_expert(model, rows, device, q):
    model.eval()
    correct = 0
    for start in range(0, len(rows), 64):
        chunk = rows[start:start + 64]
        ids, mask, targets = batch_tensors(model, chunk, device)
        y = model(ids)
        probs = model.heads.choice_probs(y, q, pad_mask=mask)
        correct += int((probs.argmax(-1) == targets).sum())
    model.train()
    return correct / max(len(rows), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(HERE / "checkpoints" /
                                          "o1flash_v2_distill_banking77_20k.pt"))
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--val-corpus", default=None,
                    help="held-out corpus (e.g. disjoint templates)")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--reset-head", action="store_true",
                    help="re-init option/readout heads before fine-tuning")
    ap.add_argument("--label-routing", action="store_true",
                    help="route by exact label set (omit expert_instructions)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tok", type=int, default=0,
                    help="override cfg.max_seq_len for long request/response")
    ap.add_argument("--pool-mode", choices=("mean", "attention"), default=None,
                    help="override readout pooling (attention helps constraints)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    corpus = [json.loads(l) for l in open(args.corpus, encoding="utf-8")]
    q, labels = question_for(corpus)
    family = corpus[0].get("family", "expert")
    rng = random.Random(args.seed)
    if args.val_corpus:
        val = [json.loads(l) for l in open(args.val_corpus, encoding="utf-8")]
        train = corpus
    else:
        rng.shuffle(corpus)
        n_val = max(32, int(len(corpus) * 0.2))
        val, train = corpus[:n_val], corpus[n_val:]
    print(f"{family}: {len(train)} train / {len(val)} val; labels={labels}",
          flush=True)

    model, ckpt = load_checkpoint(args.base, map_location=args.device)
    model.to(args.device)
    device = torch.device(args.device)
    if args.max_tok:
        model.cfg.max_seq_len = args.max_tok
        model.heads.max_len = args.max_tok
        model.heads._id_cache.clear()
    if args.pool_mode:
        model.cfg.pool_mode = args.pool_mode
        model.heads.pool_mode = args.pool_mode
        model.heads._opt_cache.clear()
    if args.reset_head:
        # The base head was trained on 77 options with a double-softmax CE
        # (fixed later); it can be saturated for a new 2/5-way expert.
        # Re-initialise the readout path so gradients are well-conditioned.
        for name in ("opt_proj", "choice_proj", "choice_attn", "attn_key",
                     "query_proj", "score_proj", "prob_head", "prob_pos"):
            mod = getattr(model.heads, name, None)
            if mod is not None and hasattr(mod, "weight"):
                torch.nn.init.normal_(mod.weight, std=0.02)
        if hasattr(model.heads, "choice_proj") and model.heads.choice_proj.bias is not None:
            torch.nn.init.zeros_(model.heads.choice_proj.bias)
        if hasattr(model.heads, "prob_head") and model.heads.prob_head.bias is not None:
            torch.nn.init.zeros_(model.heads.prob_head.bias)
        model.heads._opt_cache.clear()
    if args.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    model.train()
    print(f"base acc({family} val) {eval_expert(model, val, device, q):.3f}",
          flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr)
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
        rows = [train[rng.randrange(len(train))] for _ in range(args.batch)]
        ids, mask, targets = batch_tensors(model, rows, device)
        y = model(ids)
        probs = model.heads.choice_probs(y, q, pad_mask=mask)
        loss = calibration_step(probs, targets)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % args.log_every == 0:
            print(f"  step {step+1}/{args.steps} loss {loss.item():.4f} "
                  f"{(step+1)/(time.time()-t0):.1f} step/s", flush=True)

    acc = eval_expert(model, val, device, q)
    metrics = {"expert_family": family, "expert_labels": labels,
               "val_acc": acc, "steps": args.steps,
               "n_params": sum(p.numel() for p in model.parameters()),
               "train_sec": round(time.time() - t0, 1)}
    out = save_checkpoint(args.out, model, cats=ckpt.get("cats", []),
                          metrics=metrics,
                          extra={"expert_labels": labels,
                                 "expert_family": family,
                                 "expert_instructions": "" if args.label_routing
                                 else corpus[0].get("instructions", "")})
    print(json.dumps(metrics, indent=1), flush=True)
    print(f"saved: {out}", flush=True)


if __name__ == "__main__":
    main()
