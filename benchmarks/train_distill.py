"""Distil the 78.28% GRU teacher into the v2 liquid streaming student.

The teacher is `decision_v2_gru.pt` (byte GRU, mean-pool, linear 77-way).
The student is the v2 per-token liquid encoder + typed option-matching head
(the O1-Flash product path).  Loss = Brier+CE on labels + alpha * KL to the
teacher's soft distribution.

    python -m benchmarks.train_distill --steps 5000 --alpha 0.5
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

from benchmarks.real_data_bench import load_banking77
from benchmarks.train_decision_v2 import DecisionV2
from benchmarks.train_o1flash import collate, encode_rows, predict_probs
from mt_flash.calibration import (apply_temperature, calibration_step,
                                 expected_calibration_error, fit_temperature)
from mt_flash.checkpoint import save_checkpoint
from mt_flash.config import FlashConfig
from mt_flash.model import O1Flash
from mt_flash.schema import ChoiceQuestion

HERE = Path(__file__).resolve().parent.parent


@torch.no_grad()
def teacher_probs(model, ids_list, batch=64, temperature=1.0):
    model.eval()
    out = []
    for start in range(0, len(ids_list), batch):
        part = list(range(start, min(start + batch, len(ids_list))))
        ids, mask = collate(ids_list, part)
        out.append(torch.softmax(model(ids, mask) / temperature, -1))
    return torch.cat(out, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default=str(HERE / "checkpoints" /
                                             "decision_v2_gru.pt"))
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--alpha", type=float, default=0.5,
                    help="KL distillation weight")
    ap.add_argument("--teacher-temperature", type=float, default=1.0,
                    help="soften teacher labels (>1 = softer)")
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--max-tok", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--out", default=str(HERE / "checkpoints" /
                                         "o1flash_v2_distill_banking77.pt"))
    args = ap.parse_args()

    train, test, cats = load_banking77()
    q = ChoiceQuestion(id="intent", options=tuple(cats),
                       prompt="route the customer message to one intent")
    train_ids = encode_rows(train, args.max_tok)
    test_ids = encode_rows(test, args.max_tok)
    train_y = torch.tensor([y for _, y in train])
    test_y = torch.tensor([y for _, y in test])

    tck = torch.load(args.teacher, map_location="cpu", weights_only=False)
    teacher = DecisionV2(tck["config"]["d"], len(tck["cats"]))
    teacher.load_state_dict(tck["model"])
    print(f"teacher loaded ({sum(p.numel() for p in teacher.parameters())/1e6:.2f}M)",
          flush=True)
    t_train = teacher_probs(teacher, train_ids,
                            temperature=args.teacher_temperature)
    t_test = teacher_probs(teacher, test_ids,
                           temperature=args.teacher_temperature)
    t_acc = (t_train.argmax(-1) == train_y).float().mean().item()
    print(f"teacher train-side acc {t_acc:.4f}", flush=True)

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
        ids, mask = collate(train_ids, idx)
        ids, mask = ids.to(device), mask.to(device)
        targets = train_y[idx].to(device)
        t_probs = t_train[idx].to(device)
        y = student(ids)
        probs = student.heads.train_forward(y, [q], pad_mask=mask)["intent"]
        logits = probs.clamp_min(1e-9).log()
        # Standard KD: student/T_t vs teacher/T_t, multiplied by T_t^2
        # so the gradient scale is comparable across temperatures.
        tt = args.teacher_temperature
        kd = F.kl_div((logits / tt).log_softmax(-1), t_probs,
                      reduction="batchmean") * (tt ** 2)
        loss = calibration_step(probs, targets) + args.alpha * kd
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if (step + 1) % args.log_every == 0:
            print(f"  step {step+1}/{args.steps} loss {loss.item():.4f} "
                  f"{(step+1)/(time.time()-t0):.1f} step/s", flush=True)

    probs = predict_probs(student, test_ids, list(range(len(test))), q, device)
    acc = (probs.argmax(-1) == test_y).float().mean().item()
    half = len(test_y) // 2
    ece_b = expected_calibration_error(probs[half:], test_y[half:])
    T = fit_temperature(probs[:half], test_y[:half])
    ece_a = expected_calibration_error(apply_temperature(probs[half:], T),
                                       test_y[half:])
    student.heads.set_temperature(choice=T)
    metrics = {"acc": acc, "ece": ece_b, "ece_calibrated": ece_a,
               "temperature": T, "steps": args.steps, "alpha": args.alpha,
               "n_params": sum(p.numel() for p in student.parameters()),
               "teacher_train_acc": t_acc,
               "train_sec": round(time.time() - t0, 1)}
    out = save_checkpoint(args.out, student, cats=cats, metrics=metrics)
    print(json.dumps(metrics, indent=1), flush=True)
    print(f"saved: {out}", flush=True)
    res_dir = HERE / "results"
    res_dir.mkdir(exist_ok=True)
    res_path = res_dir / f"{Path(args.out).stem}.json"
    res_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"result: {res_path}", flush=True)


if __name__ == "__main__":
    main()
