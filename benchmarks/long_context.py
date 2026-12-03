"""Long-context streaming benchmark: memory stays flat as T grows.

This is the operational form of the O-series claim: no attention, no KV
cache, and no O(T) readout buffer.  The encoder carries an O(1) state and
the streaming session keeps O(1) readout accumulators, so only the current
chunk is materialised.

Smoke:
    python -m benchmarks.long_context --tokens 100000 --chunk 4096 --d-model 64

10M run (small model; takes minutes on CPU):
    python -m benchmarks.long_context --tokens 10000000 --chunk 4096 \
        --d-model 64 --n-layers 2 --no-hybrid
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from mt_flash.config import FlashConfig
from mt_flash.model import O1Flash
from mt_flash.schema import ChoiceQuestion

HERE = Path(__file__).resolve().parent.parent


def _rss_mb() -> float | None:
    try:
        import psutil  # optional
        return psutil.Process().memory_info().rss / 1e6
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=1_000_000)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--d-proto", type=int, default=16)
    ap.add_argument("--no-hybrid", action="store_true")
    ap.add_argument("--use-ffn", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--report-every", type=int, default=100_000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = torch.device(args.device)
    cfg = FlashConfig(
        arch_version="v2", d_model=args.d_model, n_layers=args.n_layers,
        d_proto=args.d_proto, bidirectional=False,
        hybrid_readout=not args.no_hybrid, use_ffn=args.use_ffn,
        scan_mode="chunked", scan_chunk=16,
        max_seq_len=args.chunk,
    )
    model = O1Flash(cfg).to(device).eval()
    q = ChoiceQuestion(id="route", options=("billing", "infra", "sales", "other"))
    session = model.stream([q])

    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params/1e6:.2f}M params, d={args.d_model}, "
          f"layers={args.n_layers}, chunk={args.chunk}, "
          f"hybrid={not args.no_hybrid}", flush=True)

    total = args.tokens
    t0 = time.time()
    next_report = args.report_every
    reports = []
    seen = 0
    while seen < total:
        n = min(args.chunk, total - seen)
        ids = torch.randint(0, 256, (1, n), device=device)
        session.feed(ids)
        seen += n
        if seen >= next_report or seen == total:
            rec = {
                "tokens": seen,
                "elapsed_s": round(time.time() - t0, 2),
                "tokens_per_s": round(seen / max(1e-9, time.time() - t0), 1),
                "state_bytes": session.state_bytes,
                "rss_mb": _rss_mb(),
                "cuda_mb": (torch.cuda.max_memory_allocated() / 1e6
                            if device.type == "cuda" else None),
            }
            reports.append(rec)
            print(json.dumps(rec), flush=True)
            while next_report <= seen:
                next_report += args.report_every

    resp = session.finish()
    ans = resp.answers["route"]
    final = {
        "tokens": seen,
        "elapsed_s": round(time.time() - t0, 2),
        "state_bytes": session.state_bytes,
        "state_flat": len({r["state_bytes"] for r in reports}) <= 1,
        "answer_distribution": ans.distribution,
        "answer_choice": ans.choice,
        "reports": reports,
    }
    print(json.dumps(final, indent=1), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(final, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
