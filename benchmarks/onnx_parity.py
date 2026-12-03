"""Export a checkpoint to fixed-schema ONNX and check PyTorch/ONNX parity.

    python -m benchmarks.onnx_parity --ckpt checkpoints/o1flash_v2_stream_banking77.pt
"""
from __future__ import annotations

import argparse
import os

import torch

from benchmarks.real_data_bench import load_banking77
from mt_flash.checkpoint import load_checkpoint
from mt_flash.export_onnx import export_onnx
from mt_flash.schema import ChoiceQuestion


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, ckpt = load_checkpoint(args.ckpt)
    _, test, cats = load_banking77()
    q = ChoiceQuestion(id="intent", options=tuple(cats),
                       prompt="route the customer message to one intent")
    path = args.out or (os.path.splitext(args.ckpt)[0] + ".onnx")
    export_onnx(model, [q], path, seq_len=args.seq_len)

    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    ids = torch.nn.utils.rnn.pad_sequence(
        [model._ids_for(test[i][0]) for i in range(args.n)],
        batch_first=True, padding_value=256)
    if ids.shape[1] < args.seq_len:
        ids = torch.nn.functional.pad(
            ids, (0, args.seq_len - ids.shape[1]), value=256)
    with torch.no_grad():
        pt = model.heads.train_forward(
            model(ids), [q], pad_mask=ids != 256)["intent"]
    T = ckpt.get("temperature", {}).get("choice", 1.0)
    if T != 1.0:
        from mt_flash.calibration import apply_temperature
        pt = apply_temperature(pt, T)
    on = torch.tensor(sess.run(None, {"ids": ids.numpy()})[0])
    print(f"onnx: {path} ({os.path.getsize(path)/1e6:.2f} MB)")
    print("argmax_equal:", bool((pt.argmax(-1) == on.argmax(-1)).all()))
    print("max_abs_diff:", float((pt - on).abs().max()))


if __name__ == "__main__":
    main()
