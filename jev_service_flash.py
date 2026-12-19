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

ROUTING_LABELS = {"math", "coding", "coding_agent", "document", "tools", "general"}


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


def _load_one(path: str, device: torch.device):
    model, ckpt = load_checkpoint(path, map_location=device)
    model.to(device)
    model.eval()
    return model, ckpt


def _apply_max_seq_len(model, max_seq_len: int | None) -> None:
    """Allow serving a longer byte window than the training config.

    The recurrent core is length-agnostic (O(1) carried state), so this is
    an inference-only input-budget override.  Clear tokenizer/option caches
    so cached truncations cannot leak across windows.
    """
    if not max_seq_len:
        return
    model.cfg.max_seq_len = int(max_seq_len)
    model.heads.max_len = int(max_seq_len)
    model.heads._id_cache.clear()
    model.heads.clear_option_cache()


class DecisionService:
    def __init__(self, ckpt_path: str, device: str = "cpu",
                 routing_ckpt: str | None = None,
                 experts: list[str] | None = None,
                 max_seq_len: int | None = None):
        self.device = torch.device(device)
        self.model, self.ckpt = _load_one(ckpt_path, self.device)
        _apply_max_seq_len(self.model, max_seq_len)
        self.model_name = Path(ckpt_path).stem
        self.version = self.ckpt.get("version", "legacy")
        # Full-label-set checkpoints carry a temperature fit on that set.
        # Measured subset calibration (banking77 20K model) is best at T=1.0:
        # 4-option ECE 0.028 raw, 2-option ECE 0.059 raw.  Applying the
        # full-77 T to a subset makes ECE worse (0.109 / 0.135).
        self.train_n_options = len(self.ckpt.get("cats", [])) or None
        self.subset_temperature = float(
            self.ckpt.get("subset_temperature", 1.0))

        # Optional task-family expert: the routing label set has its own
        # fine-tuned checkpoint; everything else uses the base model.
        self.routing_model = None
        self.routing_name = None
        self.routing_train_n = None
        self.routing_subset_temperature = 1.0
        if routing_ckpt:
            self.routing_model, rck = _load_one(routing_ckpt, self.device)
            _apply_max_seq_len(self.routing_model, max_seq_len)
            self.routing_name = Path(routing_ckpt).stem
            self.routing_train_n = len(rck.get("cats", [])) or None
            self.routing_subset_temperature = float(
                rck.get("subset_temperature", 1.0))

        # Generic fixed-label experts: checkpoint metadata names the exact
        # label set; routing is by frozenset equality.
        self.experts: dict[frozenset, tuple] = {}
        self.expert_by_instr: dict[str, tuple] = {}
        for path in (experts or []):
            emodel, eck = _load_one(path, self.device)
            _apply_max_seq_len(emodel, max_seq_len)
            elabels = eck.get("expert_labels") or []
            if not elabels:
                raise ValueError(f"{path}: missing expert_labels metadata")
            rec = (emodel, len(eck.get("cats", [])) or None,
                   float(eck.get("subset_temperature", 1.0)),
                   Path(path).stem)
            instr = eck.get("expert_instructions") or ""
            if instr:
                # Instruction-bound experts must not enter the label-set map:
                # adequacy and policy both use no/yes, but only adequacy has
                # this exact instruction.
                self.expert_by_instr[instr] = rec
            else:
                key = frozenset(str(x) for x in elabels)
                self.experts[key] = rec

    def _pick(self, labels: list[str], instructions: str):
        # Exact instructions win: adequacy and policy share no/yes labels,
        # but have different task instructions.
        rec = self.expert_by_instr.get(instructions)
        if rec is not None:
            return rec
        key = frozenset(labels)
        if key in self.experts:
            return self.experts[key]
        if self.routing_model is not None and set(labels) == ROUTING_LABELS:
            return (self.routing_model, self.routing_train_n,
                    self.routing_subset_temperature, self.routing_name)
        return (self.model, self.train_n_options,
                self.subset_temperature, self.model_name)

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
        model, train_n, sub_t, name = self._pick(labels, row["instructions"])
        subset = (train_n is not None and len(options) != train_n)
        old_t = model.heads.get_temperature()["choice"]
        if subset:
            model.heads.set_temperature(choice=sub_t)
        try:
            ans = model.decide(text, [question]).answers["decision"]
        finally:
            if subset:
                model.heads.set_temperature(choice=old_t)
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
        return {"answers": {"decision": answer}, "model": name,
                "version": self.version,
                "usage": {"input_tokens": len(model._ids_for(text)),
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
    ap.add_argument("--routing-ckpt", default=None,
                    help="optional task-family expert for the routing label set")
    ap.add_argument("--expert", action="append", default=[],
                    help="fixed-label expert checkpoint (repeatable); "
                         "routes by expert_labels metadata")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-seq-len", type=int, default=0,
                    help="optional inference byte-window override (0 = "
                         "checkpoint config); useful for long states on the "
                         "O(1) recurrent core")
    args = ap.parse_args()
    Handler.service = DecisionService(
        args.ckpt, args.device,
        routing_ckpt=args.routing_ckpt,
        experts=args.expert,
        max_seq_len=args.max_seq_len or None)
    extra = f" + routing {args.routing_ckpt}" if args.routing_ckpt else ""
    if args.expert:
        extra += " + experts " + ",".join(Path(p).stem for p in args.expert)
    print(f"serving {args.ckpt}{extra} on {args.host}:{args.port}", flush=True)
    HTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
