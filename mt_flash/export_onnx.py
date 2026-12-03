"""ONNX export for fixed-schema deployment.

Edge deployment shape: a trained O1Flash with a FIXED question schema (the
typed questions are baked in at export time).  Option embeddings and
per-question attention queries become constant tensors; the tokenizer drops
out entirely.  The graph is ids in, typed probability vectors out, runnable
on any ONNX runtime (CPU-first, no Python).

Mirrors the M1 repo's 5 MB ONNX wake-word export pattern: freeze the
schema, trace the forward, ship the bytes.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import O1Flash
from .schema import (ChoiceQuestion, ProbabilityQuestion, Question,
                     ScoreQuestion)
from .state_tokenizer import PAD_ID


class FixedSchemaModel(nn.Module):
    """O1Flash wrapped with a baked question schema for ONNX export."""

    def __init__(self, model: O1Flash, questions: list[Question]):
        super().__init__()
        self.model = model
        self.questions = list(questions)
        self._prep_questions()

    def _prep_questions(self) -> None:
        heads = self.model.heads
        device = next(heads.parameters()).device
        for q in self.questions:
            if isinstance(q, ChoiceQuestion):
                opts = heads._embed_options(q.options, device)
                self.register_buffer(f"_opt_{q.id}", opts, persistent=False)
                if heads.pool_mode == "attention":
                    query = heads._question_query(q, device)
                    self.register_buffer(f"_q_{q.id}", query, persistent=False)
            elif isinstance(q, ScoreQuestion):
                opts = heads._embed_options(q.levels, device)
                self.register_buffer(f"_opt_{q.id}", opts, persistent=False)
                if heads.pool_mode == "attention":
                    query = heads._question_query(q, device)
                    self.register_buffer(f"_q_{q.id}", query, persistent=False)
            elif isinstance(q, ProbabilityQuestion):
                query = heads._mean_embed(q.prompt, device)
                self.register_buffer(f"_q_{q.id}", query, persistent=False)

    def _pool(self, y: torch.Tensor, q: Question,
              pad_mask: torch.Tensor) -> torch.Tensor:
        heads = self.model.heads
        if heads.pool_mode == "attention":
            key_fn = {"choice": heads.choice_attn, "score": heads.score_attn,
                      "prob": heads.prob_attn}[
                          "choice" if isinstance(q, ChoiceQuestion) else
                          "score" if isinstance(q, ScoreQuestion) else "prob"]
            query = getattr(self, f"_q_{q.id}")
            qv = heads.query_proj(query)
            scores = torch.einsum("d,btd->bt", qv, key_fn(y)) * heads.scale
            scores = scores.masked_fill(~pad_mask, float("-inf"))
            alpha = torch.softmax(scores, dim=-1)
            return torch.einsum("bt,btd->bd", alpha, y)
        m = pad_mask.unsqueeze(-1).float()
        return (y * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, ...]:
        y, _ = self.model.encoder(ids)
        pad_mask = ids != PAD_ID
        heads = self.model.heads
        out: list[torch.Tensor] = []
        for q in self.questions:
            if isinstance(q, (ChoiceQuestion, ScoreQuestion)):
                pooled = self._pool(y, q, pad_mask)
                opts = getattr(self, f"_opt_{q.id}")
                if isinstance(q, ScoreQuestion) and heads.ordinal_score:
                    v = heads.ordinal_value(pooled).squeeze(-1) / heads.score_temperature
                    th = heads._ordinal_thresholds(len(q.levels)) / heads.score_temperature
                    cum = torch.sigmoid(th.unsqueeze(0) - v.unsqueeze(1))
                    zeros = torch.zeros(cum.shape[0], 1, device=cum.device,
                                        dtype=cum.dtype)
                    ones = torch.ones_like(zeros)
                    cum = torch.cat([zeros, cum, ones], dim=1)
                    probs = (cum[:, 1:] - cum[:, :-1]).clamp_min(1e-6)
                    out.append(probs / probs.sum(dim=-1, keepdim=True))
                else:
                    scores = torch.einsum("nd,bd->bn", opts[0], pooled) * heads.scale
                    temp = (heads.choice_temperature
                            if isinstance(q, ChoiceQuestion)
                            else heads.score_temperature)
                    out.append(torch.softmax(scores / temp, dim=-1))
            elif isinstance(q, ProbabilityQuestion):
                if heads.pool_mode == "attention":
                    pooled = self._pool(y, q, pad_mask)
                    logit = heads.prob_head(pooled) / heads.prob_temperature
                    p = torch.sigmoid(logit)
                else:
                    scores = heads.prob_pos(y).squeeze(-1)
                    scores = scores.masked_fill(~pad_mask, 0.0)
                    denom = pad_mask.sum(1, keepdim=True).clamp(min=1)
                    logit = scores.sum(-1, keepdim=True) / denom
                    p = torch.sigmoid(logit / heads.prob_temperature)
                out.append(torch.cat([p, 1.0 - p], dim=-1))
        return tuple(out)


def export_onnx(model: O1Flash, questions: list[Question], path: str,
                seq_len: int = 128, opset: int = 18) -> None:
    """Export the fixed-schema model to ONNX at a fixed sequence length."""
    wrapped = FixedSchemaModel(model, questions).eval()
    dummy = torch.zeros(1, seq_len, dtype=torch.long)
    # torch.onnx prints emoji status lines; a GBK Windows console raises
    # UnicodeEncodeError on them.  Capture stdout so export is encoding-safe.
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        torch.onnx.export(
            wrapped, dummy, path,
            input_names=["ids"],
            output_names=[q.id for q in questions],
            dynamic_axes={"ids": {0: "batch"}},
            opset_version=opset,
            do_constant_folding=True,
        )
