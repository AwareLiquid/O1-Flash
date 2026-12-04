"""Train the v2 liquid student on per-row option sets (service/JevBench shape).

The banking77 checkpoints so far were trained with all 77 options at once,
so serving a smaller option subset changes the softmax normalisation (and
can look over-confident).  This script samples a random option set per row
(true label + distractors), exactly the shape of the JevBench decision
service, and distils the GRU teacher's distribution restricted to that set.

    python -m benchmarks.train_optionsets --steps 5000 --alpha 0.5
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

from benchmarks.decision_train import (batch_tensors, decision_scores,
                                       embed_options)
from benchmarks.real_data_bench import load_banking77
from benchmarks.train_decision_v2 import DecisionV2
from benchmarks.train_distill import teacher_probs
from benchmarks.train_o1flash import collate, encode_rows, predict_probs
from mt_flash.calibration import (apply_temperature, calibration_step,
                                 expected_calibration_error, fit_temperature)
from mt_flash.checkpoint import save_checkpoint
from mt_flash.config import FlashConfig
from mt_flash.model import O1Flash
from mt_flash.schema import ChoiceQuestion

HERE = Path(__file__).resolve().parent.parent


def sample_rows(indices, train, cats, rng, k_min, k_max):
    rows = []
    for i in indices:
        text, y = train[i]
        k = rng.randint(k_min, k_max)
        true_label = cats[y]
        others = rng.sample([c for c in cats if c != true_label], k - 1)
        labels = others + [true_label]
        rng.shuffle(labels)
        rows.append({"state": text, "instructions": "", "criteria": None,
                     "labels": labels, "expected": true_label})
    return rows


def subset_teacher(t_probs, indices, rows, cats):
    """Padded teacher distributions over each row's option set."""
    k_max = max(len(r["labels"]) for r in rows)
    out = torch.zeros(len(rows), k_max)
    for b, (i, r) in enumerate(zip(indices, rows)):
        idx = [cats.index(lab) for lab in r["labels"]]
        p = t_probs[i, idx]
        out[b, :len(idx)] = p / p.sum().clamp_min(1e-9)
    return out


@torch.no_grad()
def eval_subset(model, test, test_ids, cats, device, rng, k=4, repeats=3):
    model.eval()
    correct = total = 0
    for _ in range(repeats):
        for start in range(0, len(test), 64):
            chunk = list(range(start, min(start + 64, len(test))))
            rows = sample_rows(chunk, test, cats, rng, k, k)
            ids, mask, targets = batch_tensors(model, rows, device)
            y = model(ids)
            opts, omask = embed_options(model.heads, rows, device)
            scores = decision_scores(model.heads, y, opts, omask, mask)
            correct += int((scores.argmax(-1) == targets).sum())
            total += len(rows)
    return correct / max(total, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default=str(HERE / "checkpoints" /
                                             "decision_v2_gru.pt"))
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--teacher-temperature", type=float, default=1.0)
    ap.add_argument("--k-min", type=int, default=2)
    ap.add_argument("--k-max", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--max-tok", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--out", default=str(HERE / "checkpoints" /
                                         "o1flash_v2_optionsets_banking77.pt"))
    args = ap.parse_args()

    train, test, cats = load_banking77()
    train_ids = encode_rows(train, args.max_tok)
    test_ids = encode_rows(test, args.max_tok)
    train_y = torch.tensor([y for _, y in train])
    test_y = torch.tensor([y for _, y in test])

    tck = torch.load(args.teacher, map_location="cpu", weights_only=False)
    teacher = DecisionV2(tck["config"]["d"], len(tck["cats"]))
    teacher.load_state_dict(tck["model"])
    t_train = teacher_probs(teacher, train_ids,
                            temperature=args.teacher_temperature)
    print(f"teacher loaded; train-side acc "
          f"{(t_train.argmax(-1) == train_y).float().mean().item():.4f}",
          flush=True)

    cfg = FlashConfig(arch_version="v2", d_model=args.d_model,
                      n_layers=args.n_layers, max_seq_len=args.max_tok,
                      pool_mode="mean", use_ffn=False,
                      bidirectional=False, hybrid_readout=True)
    device = torch.device(args.device)
    student = O1Flash(cfg).to(device)
    print(f"student {sum(p.numel() for p in student.parameters())/1e6:.2f}M",
          flush=True)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr)
    t0 = time.time()
    student.train()
    for step in range(args.steps):
        if step < args.warmup:
            cur = args.lr * (step + 1) / max(1, args.warmup)
        else:
            prog = min(1.0, (step - args.warmup) /
                       max(1, args.steps - args.warmup))
            cur = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = cur
        idx = [rng.randrange(len(train)) for _ in range(args.batch)]
        rows = sample_rows(idx, train, cats, rng, args.k_min, args.k_max)
        ids, mask, targets = batch_tensors(student, rows, device)
        y = student(ids)
        opts, omask = embed_options(student.heads, rows, device)
        scores = decision_scores(student.heads, y, opts, omask, mask)
        probs = torch.softmax(scores, -1)
        loss = calibration_step(probs, targets)
        if args.alpha > 0:
            t_sub = subset_teacher(t_train, idx, rows, cats).to(device)
            tt = args.teacher_temperature
            # Per-row KL over the valid options only; padded options have
            # teacher mass 0 and student mass 0 (softmax of -inf).
            log_p = (probs.clamp_min(1e-9).log() / tt).log_softmax(-1)
            kd_rows = (t_sub * (t_sub.clamp_min(1e-9).log() - log_p))
            kd_rows = kd_rows.masked_fill(t_sub <= 0, 0.0).sum(-1)
            kd = kd_rows.mean() * (tt ** 2)
            loss = loss + args.alpha * kd
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if (step + 1) % args.log_every == 0:
            print(f"  step {step+1}/{args.steps} loss {loss.item():.4f} "
                  f"{(step+1)/(time.time()-t0):.1f} step/s", flush=True)

    q = ChoiceQuestion(id="intent", options=tuple(cats),
                       prompt="route the customer message to one intent")
    full = predict_probs(student, test_ids, list(range(len(test))), q, device)
    acc_full = (full.argmax(-1) == test_y).float().mean().item()
    acc_sub = eval_subset(student, test, test_ids, cats, device,
                          random.Random(args.seed + 1), k=4, repeats=3)
    metrics = {"acc_full77": acc_full, "acc_subset4": acc_sub,
               "n_params": sum(p.numel() for p in student.parameters()),
               "steps": args.steps, "alpha": args.alpha,
               "teacher_temperature": args.teacher_temperature,
               "k_min": args.k_min, "k_max": args.k_max,
               "train_sec": round(time.time() - t0, 1)}
    out = save_checkpoint(args.out, student, cats=cats, metrics=metrics)
    print(json.dumps(metrics, indent=1), flush=True)
    print(f"saved: {out}", flush=True)
    res_path = HERE / "results" / f"{Path(args.out).stem}.json"
    res_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"result: {res_path}", flush=True)


if __name__ == "__main__":
    main()
