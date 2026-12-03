"""Train and save the three-question synthetic O1-Flash v2 demo checkpoint.

This is the fast end-to-end artifact used by smoke tests / demos: one state
is encoded once, then Choice (dept), Score (severity) and Probability
(urgent) are answered in one parallel pass.  It is deliberately tiny and
synthetic; accuracy numbers are not a product claim.

    python -m benchmarks.train_synthetic --steps 600
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mt_flash.checkpoint import save_checkpoint
from mt_flash.config import o1_flash_tiny
from mt_flash.model import O1Flash
from mt_flash.train import default_questions, train

HERE = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "checkpoints" /
                                        "o1flash_v2_synthetic.pt"))
    args = ap.parse_args()

    model = O1Flash(o1_flash_tiny())
    metrics = train(model, default_questions(), steps=args.steps,
                    batch=args.batch, seed=args.seed)
    print(json.dumps(metrics, indent=1))
    path = save_checkpoint(args.out, model, metrics=metrics,
                           extra={"kind": "synthetic-3q"})
    print(f"saved: {path} ({path.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
