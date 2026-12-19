"""Train one O1-Flash v2 liquid model on a mixed multi-family corpus.

This is the single-model counterpart to the service-level MoE.  Instead
of routing requests to per-family checkpoints, one 0.44M-parameter liquid
model learns every label-set group in one shared encoder/head.  Each step
samples a group, encodes its exact instruction/option prompt, and applies
the fixed probability cross-entropy (``calibration_step`` -> ``nll_loss``
on log-probabilities, not the old double-softmax).

Optional soft targets: if corpus rows carry
``teacher.probs = {label: p, ...}``, ``--teacher-alpha > 0`` adds a KL term
to those teacher distributions.

    python -m benchmarks.train_single_base --corpus a.jsonl --corpus b.jsonl \
        --val-corpus a_val.jsonl --include-banking77 --steps 8000 \
        --max-tok 512 --out checkpoints/o1flash_v2_single_base.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.decision_train import option_text
from benchmarks.real_data_bench import load_banking77
from mt_flash.calibration import calibration_step
from mt_flash.checkpoint import load_checkpoint, save_checkpoint
from mt_flash.config import FlashConfig
from mt_flash.model import O1Flash
from mt_flash.schema import ChoiceQuestion

HERE = Path(__file__).resolve().parent.parent
PAD_ID = 256


def core_text(row: dict) -> str:
    state = row.get("state", "")
    if not isinstance(state, str):
        state = json.dumps(state, ensure_ascii=False)
    instr = row.get("instructions", "") or ""
    return (state + "\n" + instr).strip()


def group_key(row: dict, ignore_instructions: bool = False) -> tuple:
    labels = tuple(str(x) for x in row["labels"])
    instr = "" if ignore_instructions else (row.get("instructions", "") or "")
    crit = row.get("criteria")
    ckey = json.dumps(crit, sort_keys=True, ensure_ascii=False) \
        if crit is not None else ""
    return instr, labels, ckey


def group_name(key: tuple) -> str:
    instr, labels, ckey = key
    tag = instr[:36].replace("\n", " ")
    digest = hashlib.sha1((instr + "||" + ckey).encode("utf-8")).hexdigest()[:6]
    return (f"{tag} | {len(labels)} labels: {','.join(labels[:3])} "
            f"[#{digest}]")


def prepare_rows(rows: list[dict], teacher_alpha: float) -> list[dict]:
    out = []
    for r in rows:
        labels = [str(x) for x in r["labels"]]
        expected = str(r["expected"])
        if expected not in labels:
            raise ValueError(f"expected {expected!r} not in labels {labels}")
        item = {
            "text": core_text(r),
            "y": labels.index(expected),
            "teacher": None,
            "family": r.get("family", ""),
        }
        if teacher_alpha > 0:
            t = r.get("teacher")
            probs = None
            if isinstance(t, dict):
                probs = t.get("probs")
            elif isinstance(r.get("teacher_probs"), dict):
                probs = r["teacher_probs"]
            if isinstance(probs, dict):
                vec = [float(probs.get(lab, 0.0)) for lab in labels]
                s = sum(vec)
                if s > 0:
                    item["teacher"] = [v / s for v in vec]
        out.append(item)
    return out


def canonical_key(key: tuple) -> str:
    return hashlib.sha1(json.dumps(list(key), ensure_ascii=False).encode("utf-8")).hexdigest()


def build_groups(rows: list[dict], teacher_alpha: float, holdout_frac: float,
                 seed: int, ignore_instructions: bool = False):
    raw: dict[tuple, list] = {}
    for r in rows:
        raw.setdefault(group_key(r, ignore_instructions), []).append(r)
    train_groups, val_groups = {}, {}
    for key, grp in raw.items():
        labels = list(key[1])
        instr = key[0] or (grp[0].get("instructions", "") or "")
        crit = grp[0].get("criteria")
        q = ChoiceQuestion(
            id="decision",
            options=tuple(option_text(grp[0], lab) for lab in labels),
            prompt=instr,
        )
        items = prepare_rows(grp, teacher_alpha)
        rng = random.Random(int(canonical_key(key)[:12], 16) ^ seed)
        rng.shuffle(items)
        if holdout_frac > 0 and len(items) >= 20:
            n_val = max(4, int(len(items) * holdout_frac))
            val, train = items[:n_val], items[n_val:]
        else:
            val, train = [], items
        if train:
            train_groups[key] = {"q": q, "labels": labels, "rows": train}
        if val:
            val_groups[key] = {"q": q, "labels": labels, "rows": val}
    return train_groups, val_groups


def add_extra_val(val_groups: dict, rows: list[dict], prefix: str,
                  ignore_instructions: bool = False):
    raw: dict[tuple, list] = {}
    for r in rows:
        raw.setdefault(group_key(r, ignore_instructions), []).append(r)
    for key, grp in raw.items():
        labels = list(key[1])
        instr = key[0] or (grp[0].get("instructions", "") or "")
        q = ChoiceQuestion(
            id="decision",
            options=tuple(option_text(grp[0], lab) for lab in labels),
            prompt=instr,
        )
        items = prepare_rows(grp, 0.0)
        name = prefix + " | " + group_name(key)
        val_groups[("extra", name)] = {"q": q, "labels": labels,
                                       "rows": items, "name": name}


def collate(model, rows: list[dict], device):
    seqs = [model._ids_for(r["text"]) for r in rows]
    ids = torch.nn.utils.rnn.pad_sequence(
        seqs, batch_first=True, padding_value=PAD_ID)
    mask = ids != PAD_ID
    targets = torch.tensor([r["y"] for r in rows], device=device)
    teacher = None
    if any(r.get("teacher") is not None for r in rows):
        k = len(rows[0]["teacher"]) if rows[0].get("teacher") else None
        if k is None:
            k = max(len(r["teacher"]) for r in rows if r.get("teacher"))
        teacher = torch.zeros(len(rows), k, device=device)
        for i, r in enumerate(rows):
            if r.get("teacher") is not None:
                teacher[i, :len(r["teacher"])] = torch.tensor(
                    r["teacher"], dtype=torch.float32, device=device)
    return ids, mask, targets, teacher


@torch.no_grad()
def evaluate_group(model, entry: dict, device, batch: int = 64):
    model.eval()
    q = entry["q"]
    rows = entry["rows"]
    correct = 0
    nll = 0.0
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        ids, mask, targets, _ = collate(model, chunk, device)
        y = model(ids)
        probs = model.heads.choice_probs(y, q, pad_mask=mask)
        correct += int((probs.argmax(-1) == targets).sum())
        nll += float(F.nll_loss(torch.log(probs.clamp_min(1e-9)), targets,
                                reduction="sum"))
    model.train()
    n = max(len(rows), 1)
    return {"n": len(rows), "acc": correct / n, "nll": nll / n}


def reset_readout(model) -> None:
    for name in ("opt_proj", "choice_proj", "choice_attn", "attn_key",
                 "query_proj", "score_proj", "prob_head", "prob_pos"):
        mod = getattr(model.heads, name, None)
        if mod is not None and hasattr(mod, "weight"):
            torch.nn.init.normal_(mod.weight, std=0.02)
    for name in ("choice_proj", "prob_head"):
        mod = getattr(model.heads, name, None)
        if mod is not None and getattr(mod, "bias", None) is not None:
            torch.nn.init.zeros_(mod.bias)
    model.heads._id_cache.clear()
    model.heads.clear_option_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="append", required=True)
    ap.add_argument("--val-corpus", action="append", default=[])
    ap.add_argument("--include-banking77", action="store_true",
                    help="add the 77-way banking77 train group (+512 test val)")
    ap.add_argument("--base", default="",
                    help="optional warm-start checkpoint; empty = train from scratch")
    ap.add_argument("--reset-head", action="store_true")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--max-tok", type=int, default=512)
    ap.add_argument("--holdout-frac", type=float, default=0.08)
    ap.add_argument("--sample-power", type=float, default=0.5,
                    help="group sampling weight = n_train ** power")
    ap.add_argument("--ignore-instructions-in-groups", action="store_true",
                    help="group rows by label set + criteria only (mean-pool "
                         "readout ignores the question prompt; permits varied "
                         "per-row instructions in one group)")
    ap.add_argument("--teacher-alpha", type=float, default=0.0)
    ap.add_argument("--teacher-temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    source_counts = {}
    for path in args.corpus:
        part = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        source_counts[Path(path).name] = len(part)
        rows.extend(part)
    extra_val_rows = []
    for path in args.val_corpus:
        extra_val_rows.extend(
            json.loads(l) for l in open(path, encoding="utf-8") if l.strip())
    if args.include_banking77:
        train77, test77, cats = load_banking77()
        b_rows = [{
            "family": "banking77", "state": text, "instructions": "",
            "criteria": None, "labels": list(cats), "expected": cats[y],
        } for text, y in train77]
        source_counts["banking77_train"] = len(b_rows)
        rows.extend(b_rows)
        rng = random.Random(args.seed + 77)
        idx = list(range(len(test77)))
        rng.shuffle(idx)
        sample = idx[:512]
        extra_val_rows.extend([{
            "family": "banking77_val", "state": test77[i][0],
            "instructions": "", "criteria": None, "labels": list(cats),
            "expected": cats[test77[i][1]],
        } for i in sample])

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    if args.base:
        model, ckpt = load_checkpoint(args.base, map_location=device)
        model.to(device)
        if args.reset_head:
            reset_readout(model)
        print(f"warm-start: {args.base}", flush=True)
    else:
        cfg = FlashConfig(
            arch_version="v2", d_model=96, n_layers=2,
            max_seq_len=args.max_tok, pool_mode="mean",
            use_ffn=False, bidirectional=False, hybrid_readout=True,
        )
        model = O1Flash(cfg).to(device)
        ckpt = {}
    model.cfg.max_seq_len = args.max_tok
    model.heads.max_len = args.max_tok
    model.heads._id_cache.clear()
    model.heads.clear_option_cache()
    print(f"model params: {sum(p.numel() for p in model.parameters())}", flush=True)

    train_groups, val_groups = build_groups(
        rows, args.teacher_alpha, args.holdout_frac, args.seed,
        ignore_instructions=args.ignore_instructions_in_groups)
    add_extra_val(val_groups, extra_val_rows, "heldout",
                  ignore_instructions=args.ignore_instructions_in_groups)
    print(f"rows {len(rows)} -> {len(train_groups)} train groups, "
          f"{len(val_groups)} val groups; sources={source_counts}", flush=True)
    keys = list(train_groups)
    weights = [max(1, len(train_groups[k]["rows"])) ** args.sample_power
               for k in keys]
    for k, w in sorted(zip(keys, weights), key=lambda x: -x[1]):
        e = train_groups[k]
        print(f"  [{w:7.1f}] n={len(e['rows']):5d} {group_name(k)}", flush=True)

    model.train()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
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

        key = rng.choices(keys, weights=weights, k=1)[0]
        entry = train_groups[key]
        batch_rows = [entry["rows"][rng.randrange(len(entry["rows"]))]
                      for _ in range(args.batch)]
        ids, mask, targets, teacher = collate(model, batch_rows, device)
        y = model(ids)
        probs = model.heads.choice_probs(y, entry["q"], pad_mask=mask)
        loss = calibration_step(probs, targets)
        if args.teacher_alpha > 0 and teacher is not None:
            tt = args.teacher_temperature
            log_p = (probs.clamp_min(1e-9).log() / tt).log_softmax(-1)
            t = teacher / teacher.sum(-1, keepdim=True).clamp_min(1e-9)
            has = t.sum(-1) > 0
            if has.any():
                kd_rows = (t * (t.clamp_min(1e-9).log() - log_p)).sum(-1)
                loss = loss + args.teacher_alpha * (
                    kd_rows[has].mean() * (tt ** 2))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % args.log_every == 0:
            print(f"  step {step+1}/{args.steps} loss {loss.item():.4f} "
                  f"lr {cur:.2e} {(step+1)/(time.time()-t0):.1f} step/s",
                  flush=True)
        if args.eval_every and ((step + 1) % args.eval_every == 0
                                or step + 1 == args.steps):
            vals = {name: evaluate_group(model, e, device)
                    for name, e in val_groups.items()}
            accs = [v["acc"] for v in vals.values()]
            print(f"  [val@{step+1}] groups={len(accs)} "
                  f"macro_acc={sum(accs)/len(accs):.4f} "
                  f"n=" + str(sum(v["n"] for v in vals.values())), flush=True)

    val_metrics = {}
    for key, e in val_groups.items():
        name = e.get("name") or group_name(key)
        val_metrics[name] = evaluate_group(model, e, device)
    print(json.dumps(val_metrics, indent=1, ensure_ascii=False), flush=True)
    accs = [v["acc"] for v in val_metrics.values()]
    metrics = {
        "single_base": True,
        "base": args.base or "scratch",
        "steps": args.steps,
        "batch": args.batch,
        "lr": args.lr,
        "max_tok": args.max_tok,
        "seed": args.seed,
        "teacher_alpha": args.teacher_alpha,
        "teacher_temperature": args.teacher_temperature,
        "n_trainable": n_trainable,
        "n_params": sum(p.numel() for p in model.parameters()),
        "sources": source_counts,
        "val_macro_acc": sum(accs) / max(len(accs), 1),
        "val_groups": val_metrics,
        "train_sec": round(time.time() - t0, 1),
    }
    out = save_checkpoint(args.out, model, cats=ckpt.get("cats", []),
                          metrics=metrics,
                          extra={"training_mode": "single_base"})
    print(f"saved: {out}", flush=True)
    res_path = HERE / "results" / f"{Path(args.out).stem}.json"
    res_path.parent.mkdir(exist_ok=True)
    res_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"result: {res_path}", flush=True)


if __name__ == "__main__":
    main()
