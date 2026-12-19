"""Label a non-public corpus with the service-level MoE teacher.

For every row the same routing rule as ``DecisionService._pick`` selects the
teacher (instruction-bound expert -> label-set expert -> routing expert ->
base), and the teacher's probability distribution over the exact options is
written to ``row["teacher"] = {"model": ..., "probs": {label: p}}``.

This is used for single-model distillation: the stronger multi-expert
teacher is only evaluated on our own non-public corpora, never on JevBench
public/hard items.

    python -m benchmarks.label_corpus_moe --corpus a.jsonl --corpus b.jsonl \
        --out labeled.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from benchmarks.decision_train import option_text
from jev_service_flash import ROUTING_LABELS
from mt_flash.checkpoint import load_checkpoint
from mt_flash.schema import ChoiceQuestion

HERE = Path(__file__).resolve().parent.parent
DEFAULT_BASE = HERE / "checkpoints" / "o1flash_v2_distill_banking77_20k_cal.pt"
DEFAULT_ROUTING = HERE / "checkpoints" / "o1flash_v2_routing_v3_full.pt"
DEFAULT_EXPERTS = [
    HERE / "checkpoints" / "o1flash_v2_tool_expert.pt",
    HERE / "checkpoints" / "o1flash_v2_adequacy_expert_v2.pt",
    HERE / "checkpoints" / "o1flash_v2_ext2_delivery_expert.pt",
    HERE / "checkpoints" / "o1flash_v2_ext2_payment_expert.pt",
    HERE / "checkpoints" / "o1flash_v2_ext2_priority_expert.pt",
    HERE / "checkpoints" / "o1flash_v2_ext2_shirt_expert.pt",
    HERE / "checkpoints" / "o1flash_v2_ext2_day_expert.pt",
    HERE / "checkpoints" / "o1flash_v2_intent3_commerce_expert.pt",
]


def load_model(path: str | Path, device: torch.device, max_seq_len: int):
    model, ck = load_checkpoint(path, map_location=device)
    model.to(device)
    model.eval()
    if max_seq_len:
        model.cfg.max_seq_len = max_seq_len
        model.heads.max_len = max_seq_len
        model.heads._id_cache.clear()
        model.heads.clear_option_cache()
    return model, ck, Path(path).stem


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=str(DEFAULT_BASE))
    ap.add_argument("--routing-ckpt", default=str(DEFAULT_ROUTING))
    ap.add_argument("--expert", action="append", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-seq-len", type=int, default=512)
    args = ap.parse_args()
    device = torch.device(args.device)

    base, bck, bname = load_model(args.base, device, args.max_seq_len)
    base_rec = (base, len(bck.get("cats", [])) or None,
                float(bck.get("subset_temperature", 1.0)), bname)
    routing = None
    routing_rec = None
    if args.routing_ckpt:
        routing, rck, rname = load_model(
            args.routing_ckpt, device, args.max_seq_len)
        routing_rec = (routing, len(rck.get("cats", [])) or None,
                       float(rck.get("subset_temperature", 1.0)), rname)
    experts = []
    expert_paths = args.expert if args.expert is not None else DEFAULT_EXPERTS
    for p in expert_paths:
        m, eck, ename = load_model(p, device, args.max_seq_len)
        elabels = eck.get("expert_labels") or []
        if not elabels:
            raise ValueError(f"{p}: missing expert_labels")
        rec = (m, len(eck.get("cats", [])) or None,
               float(eck.get("subset_temperature", 1.0)), ename)
        experts.append((rec, eck, [str(x) for x in elabels]))

    by_instr = {}
    by_labels = {}
    for rec, eck, elabels in experts:
        instr = eck.get("expert_instructions") or ""
        if instr:
            by_instr[instr] = rec
        else:
            by_labels[frozenset(elabels)] = rec

    def pick(labels, instructions):
        rec = by_instr.get(instructions)
        if rec is not None:
            return rec
        key = frozenset(str(x) for x in labels)
        if key in by_labels:
            return by_labels[key]
        if routing_rec is not None and set(labels) == ROUTING_LABELS:
            return routing_rec
        return base_rec

    rows = []
    for p in args.corpus:
        rows.extend(json.loads(l) for l in open(p, encoding="utf-8")
                    if l.strip())
    print(f"labeling {len(rows)} rows from {len(args.corpus)} files",
          flush=True)

    # group rows by exact (instructions, labels, criteria) as in training
    groups: dict[tuple, list[int]] = {}
    for i, r in enumerate(rows):
        labels = tuple(str(x) for x in r["labels"])
        instr = r.get("instructions", "") or ""
        crit = r.get("criteria")
        ckey = json.dumps(crit, sort_keys=True, ensure_ascii=False) \
            if crit is not None else ""
        groups.setdefault((instr, labels, ckey), []).append(i)

    labeled = 0
    correct = 0
    stats = {}
    with torch.no_grad():
        for key, indices in groups.items():
            instr, labels, _ = key
            group_rows = [rows[i] for i in indices]
            r0 = group_rows[0]
            q = ChoiceQuestion(
                id="decision",
                options=tuple(option_text(r0, lab) for lab in labels),
                prompt=instr,
            )
            model, train_n, sub_t, name = pick(labels, instr)
            subset = (train_n is not None and len(labels) != train_n)
            temp = sub_t if subset else 1.0
            g_correct = 0
            for start in range(0, len(indices), args.batch):
                chunk_idx = indices[start:start + args.batch]
                chunk_rows = [rows[i] for i in chunk_idx]
                seqs = []
                for r in chunk_rows:
                    state = r.get("state", "")
                    if not isinstance(state, str):
                        state = json.dumps(state, ensure_ascii=False)
                    text = (state + "\n" + instr).strip()
                    seqs.append(model._ids_for(text))
                ids = torch.nn.utils.rnn.pad_sequence(
                    seqs, batch_first=True, padding_value=256)
                mask = ids != 256
                y = model(ids)
                probs = model.heads.choice_probs(
                    y, q, pad_mask=mask, temperature=temp).cpu()
                for i, r, p in zip(chunk_idx, chunk_rows, probs):
                    pm = {lab: float(v) for lab, v in zip(labels, p.tolist())}
                    rows[i]["teacher"] = {"model": name, "probs": pm}
                    labeled += 1
                    if str(r["expected"]) in pm:
                        if max(sorted(pm), key=lambda k: pm[k]) == str(r["expected"]):
                            g_correct += 1
                            correct += 1
            n = len(indices)
            stats[f"{name} | {instr[:32]} | {','.join(labels[:2])}"] = (
                n, g_correct / max(n, 1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}: {labeled} labeled rows", flush=True)
    print(f"teacher top-1 vs gold: {correct}/{labeled} = "
          f"{correct / max(labeled, 1):.3f}", flush=True)
    for k, (n, acc) in sorted(stats.items(), key=lambda kv: -kv[1][1]):
        print(f"  {acc:.3f} n={n:5d} {k}", flush=True)


if __name__ == "__main__":
    main()
