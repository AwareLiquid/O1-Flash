"""AwareLiquid decision service — TypeSafe-compatible /v1/systemone.

Loads a self-describing O1-Flash checkpoint (v1 legacy or v2 per-token),
runs one forward pass, and returns schema-bounded typed decisions.

    python jev_service_flash.py --ckpt checkpoints/o1flash_v2_banking77.pt --port 8199
"""
from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

from benchmarks.decision_train import option_text
from mt_flash.checkpoint import load_checkpoint
from mt_flash.schema import ChoiceQuestion


def derive_labels(qtype: str, criteria):
    if qtype == "noul":
        return ["no", "yes"]
    if isinstance(criteria, dict):
        return [str(k) for k in criteria.keys()]
    if isinstance(criteria, list):
        return [str(i) for i in range(len(criteria))]
    return []


def row_from_request(payload: dict) -> tuple[dict, list[str], list[str]]:
    q = (payload.get("questions") or {}).get("decision") or {}
    criteria = q.get("criteria")
    labels = derive_labels(q.get("type"), criteria)
    state_ = payload.get("state", "")
    if not isinstance(state_, str):
        state_ = json.dumps(state_, ensure_ascii=False)
    row = {
        "state": state_,
        "instructions": q.get("instructions", "") or "",
        "criteria": criteria if isinstance(criteria, (dict, list)) else None,
        "labels": labels,
    }
    # The option text includes the criterion description, matching the
    # decision_train corpus format.  For noul, labels are already no/yes.
    options = [option_text(row, lab) for lab in labels]
    return row, labels, options


class DecisionService:
    def __init__(self, ckpt_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        self.model, self.ckpt = load_checkpoint(ckpt_path,
                                                map_location=self.device)
        self.model.to(self.device)
        self.model.eval()
        self.model_name = Path(ckpt_path).stem
        self.version = self.ckpt.get("version", "legacy")
        # Full-label-set checkpoints carry a temperature fit on that set.
        # Measured subset calibration (banking77 20K model) is best at T=1.0:
        # 4-option ECE 0.028 raw, 2-option ECE 0.059 raw.  Applying the
        # full-77 T to a subset makes ECE worse (0.109 / 0.135).
        self.train_n_options = len(self.ckpt.get("cats", [])) or None
        self.subset_temperature = float(
            self.ckpt.get("subset_temperature", 1.0))

    @torch.no_grad()
    def decide(self, payload: dict) -> dict:
        q = (payload.get("questions") or {}).get("decision") or {}
        qtype = q.get("type")
        row, labels, options = row_from_request(payload)
        if not labels:
            raise ValueError("no labels derivable")
        text = (row["state"] + "\n" + row["instructions"]).strip()
        question = ChoiceQuestion(id="decision", options=tuple(options),
                                  prompt=row["instructions"])
        subset = (self.train_n_options is not None
                  and len(options) != self.train_n_options)
        old_t = self.model.heads.get_temperature()["choice"]
        if subset:
            self.model.heads.set_temperature(choice=self.subset_temperature)
        try:
            ans = self.model.decide(text, [question]).answers["decision"]
        finally:
            if subset:
                self.model.heads.set_temperature(choice=old_t)
        probs = ans.distribution
        prob_map = {lab: float(p) for lab, p in zip(labels, probs)}
        if qtype == "noul":
            p_yes = float(probs[labels.index("yes")])
            answer = {"type": "noul", "noul": p_yes}
        elif qtype == "choice":
            best = labels[int(ans.choice)]
            answer = {"type": "choice", "choice": best,
                      "probabilities": prob_map}
        else:
            answer = {"type": qtype, "probabilities": prob_map}
        return {"answers": {"decision": answer}, "model": self.model_name,
                "version": self.version,
                "usage": {"input_tokens": len(self.model._ids_for(text)),
                          "output_tokens": 0}}


class Handler(BaseHTTPRequestHandler):
    service: DecisionService | None = None

    def _send(self, code: int, obj) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path.rstrip("/") in ("/health", "/"):
            self._send(200, {"status": "ok",
                             "model": self.service.model_name,
                             "version": self.service.version})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/v1/systemone":
            self._send(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n))
            t0 = time.time()
            resp = self.service.decide(payload)
            dt = (time.time() - t0) * 1000
            ans = resp["answers"]["decision"]
            print(f"[{ans.get('type')}] {dt:.1f}ms "
                  f"{ans.get('choice', ans.get('noul'))}", flush=True)
            self._send(200, resp)
        except Exception as ex:  # noqa: BLE001
            print("ERROR:", type(ex).__name__, str(ex)[:200], flush=True)
            self._send(500, {"error": f"{type(ex).__name__}: {str(ex)[:200]}"})

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    Handler.service = DecisionService(args.ckpt, args.device)
    print(f"serving {args.ckpt} on {args.host}:{args.port}", flush=True)
    HTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
