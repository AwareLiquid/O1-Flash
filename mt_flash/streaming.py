"""Constant-memory streaming decisions over arbitrarily long state.

The carried liquid state is O(1); this module makes the *readout* O(1) too,
so total inference memory is independent of the number of tokens.  Feed
byte-id chunks in order, then call :meth:`finish`.

Supported readouts:

* ``mean``      — running Σy and count (exact mean-pool over all tokens);
* ``attention`` — online-softmax accumulation per question (exact attention
                  pool over all tokens, one pass, no stored positions).

Streaming requires ``cfg.bidirectional == False``: a future token cannot be
seen in a causal stream.  For offline long-form reads that can afford two
passes, run a streaming config or use the full forward when T is bounded.

Example::

    model = O1Flash(FlashConfig(bidirectional=False))
    session = model.stream([ChoiceQuestion("route", ("billing", "infra"))])
    for chunk in chunks:                 # each (B, T_chunk) byte ids
        session.feed(chunk)
    response = session.finish()
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .decision_heads import _peakedness
from .schema import (ChoiceAnswer, ChoiceQuestion, DecisionResponse,
                     ProbabilityAnswer, ProbabilityQuestion, Question,
                     ScoreAnswer, ScoreQuestion)
from .state_tokenizer import PAD_ID


class StreamingSession:
    """One-pass O(1)-memory decision session over a byte stream."""

    def __init__(self, model, questions: list[Question]):
        if model.cfg.bidirectional:
            raise ValueError(
                "streaming requires cfg.bidirectional=False; a causal stream "
                "cannot run the reversed pass. Use a streaming checkpoint or "
                "the full forward for bounded T.")
        self.model = model
        self.questions = list(questions)
        self.heads = model.heads
        self.device = next(model.parameters()).device
        self.h_prev: list[torch.Tensor] | None = None
        self.tokens_seen = 0
        self._B: int | None = None
        self._rd: int | None = None
        self._count: torch.Tensor | None = None
        self._sum_y: torch.Tensor | None = None
        self._prob_sum: torch.Tensor | None = None
        self._attn: dict[str, dict[str, torch.Tensor]] = {}
        self._query_init()

    def _query_init(self) -> None:
        """Precompute per-question queries/keys for attention pooling."""
        if self.heads.pool_mode != "attention":
            return
        for q in self.questions:
            key_fn = (self.heads.choice_attn if isinstance(q, ChoiceQuestion)
                      else self.heads.score_attn if isinstance(q, ScoreQuestion)
                      else self.heads.prob_attn)
            query = self.heads._question_query(q, self.device)
            self._attn[q.id] = {
                "q": self.heads.query_proj(query),
                "key": key_fn,  # module, not a tensor
            }

    def _init_state(self, y: torch.Tensor) -> None:
        B, _, rd = y.shape
        self._B, self._rd = B, rd
        self._count = torch.zeros(B, 1, device=y.device, dtype=y.dtype)
        self._sum_y = torch.zeros(B, rd, device=y.device, dtype=y.dtype)
        if any(isinstance(q, ProbabilityQuestion) for q in self.questions) \
                and self.heads.pool_mode == "mean":
            self._prob_sum = torch.zeros(B, 1, device=y.device, dtype=y.dtype)
        for qid in list(self._attn):
            self._attn[qid]["m"] = torch.full(
                (B,), float("-inf"), device=y.device, dtype=y.dtype)
            self._attn[qid]["l"] = torch.zeros(B, device=y.device, dtype=y.dtype)
            self._attn[qid]["acc"] = torch.zeros(
                B, rd, device=y.device, dtype=y.dtype)

    @torch.no_grad()
    def feed(self, ids: torch.Tensor) -> None:
        """Consume one chunk of byte ids (B, T); state/readout stay O(1)."""
        if self.h_prev is not None and ids.shape[0] != self._B:
            raise ValueError(f"batch changed: {ids.shape[0]} vs {self._B}")
        ids = ids.to(self.device)
        y, h_last = self.model.encode_stream(ids, h_prev=self.h_prev)
        self.h_prev = h_last
        if self._B is None:
            self._init_state(y)

        mask = ids != PAD_ID
        if not bool(mask.any()):
            return
        m = mask.unsqueeze(-1).float()
        self._count += m.sum(dim=1)
        self._sum_y += (y * m).sum(dim=1)
        self.tokens_seen += int(mask.sum().item())

        # Probability mean-readout accumulator (per-position scorer).
        if self._prob_sum is not None:
            s = self.heads.prob_pos(y).squeeze(-1).masked_fill(~mask, 0.0)
            self._prob_sum += s.sum(dim=1, keepdim=True)

        # Online-softmax attention accumulators, one per question.
        for qid, st in self._attn.items():
            qv = st["q"]
            scores = torch.einsum("d,btd->bt", qv, st["key"](y)) * self.heads.scale
            scores = scores.masked_fill(~mask, float("-inf"))
            chunk_m = scores.max(dim=1).values
            new_m = torch.maximum(st["m"], chunk_m)
            # A chunk with no valid position is skipped above; this guard
            # also protects a fully-masked row.
            finite = torch.isfinite(new_m)
            new_m = torch.where(finite, new_m, torch.zeros_like(new_m))
            alpha = torch.exp(scores - new_m.unsqueeze(1))
            alpha = torch.where(mask, alpha, torch.zeros_like(alpha))
            scale_old = torch.exp(st["m"] - new_m)
            scale_old = torch.where(torch.isfinite(scale_old), scale_old,
                                    torch.zeros_like(scale_old))
            st["l"] = st["l"] * scale_old + alpha.sum(dim=1)
            st["acc"] = st["acc"] * scale_old.unsqueeze(-1) \
                + torch.einsum("bt,btd->bd", alpha, y)
            st["m"] = new_m

    def _pooled(self, qid: str | None = None) -> torch.Tensor:
        assert self._sum_y is not None and self._count is not None
        if qid is not None and qid in self._attn:
            st = self._attn[qid]
            return st["acc"] / st["l"].clamp_min(1e-9).unsqueeze(-1)
        return self._sum_y / self._count.clamp_min(1.0)

    @torch.no_grad()
    def finish(self) -> DecisionResponse:
        """Close the stream and return the typed decisions."""
        if self._B is None:
            raise RuntimeError("no chunks fed")
        heads = self.heads
        answers: dict[str, object] = {}
        for q in self.questions:
            if isinstance(q, ChoiceQuestion):
                pooled = self._pooled(q.id)
                dist = heads.choice_probs_from_pooled(
                    pooled, q, temperature=heads.choice_temperature)[0]
                answers[q.id] = ChoiceAnswer(
                    id=q.id, distribution=dist.tolist(),
                    choice=int(dist.argmax().item()),
                    confidence=float(_peakedness(dist).item()))
            elif isinstance(q, ScoreQuestion):
                pooled = self._pooled(q.id)
                dist = heads.score_probs_from_pooled(
                    pooled, q, temperature=heads.score_temperature)[0]
                answers[q.id] = ScoreAnswer(
                    id=q.id, distribution=dist.tolist(),
                    level=int(dist.argmax().item()),
                    confidence=float(_peakedness(dist).item()))
            elif isinstance(q, ProbabilityQuestion):
                if q.id in self._attn:
                    pooled = self._pooled(q.id)
                    logit = heads.prob_head(pooled)
                else:
                    assert self._prob_sum is not None
                    logit = self._prob_sum / self._count.clamp_min(1.0)
                p = heads.prob_from_logit(
                    logit, temperature=heads.prob_temperature)[0, 0].item()
                answers[q.id] = ProbabilityAnswer(
                    id=q.id, probability=p,
                    confidence=1.0 - 2.0 * abs(p - 0.5))
        return DecisionResponse(answers=answers)

    @property
    def state_bytes(self) -> int:
        """Current fixed-size state + accumulator footprint (batch 1)."""
        total = 0
        if self.h_prev is not None:
            total += sum(h.numel() * h.element_size() for h in self.h_prev)
        if self._sum_y is not None:
            total += self._sum_y.numel() * self._sum_y.element_size()
            total += self._count.numel() * self._count.element_size()
        if self._prob_sum is not None:
            total += self._prob_sum.numel() * self._prob_sum.element_size()
        for st in self._attn.values():
            for k in ("m", "l", "acc"):
                total += st[k].numel() * st[k].element_size()
        return total
