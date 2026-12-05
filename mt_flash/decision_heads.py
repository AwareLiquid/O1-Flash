"""Parallel typed decision heads with per-question readout (the
Jev-parallel piece, done faithfully).

Jev's architecture: the state is encoded once into a cache, then EACH
question branch reads that shared state with its OWN query — the branches
are independent and run in one forward pass.  This module has two readout
modes:

* ``mean``      — measured mean-pool option matching (the v1 default);
* ``attention`` — per-question query attends over positions, then matches
                  options (the Jev-faithful readout).

Two structural guarantees, tested:

1. Question independence: question A's answer is bit-identical whether B
   is in the request — no cross-question pathway exists.
2. Schema-bounded outputs: every answer is a probability vector over the
   caller-defined options/levels.  Out-of-schema values are impossible;
   wrong values are still possible — that is what confidence is for.

Confidence = peakedness of the returned distribution (Jev's definition).

The Score head optionally uses a cumulative-link (ordinal) parameterisation
so the order of the levels is part of the model, not just the label text.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FlashConfig
from .schema import (ChoiceAnswer, ChoiceQuestion, ProbabilityAnswer,
                     ProbabilityQuestion, Question, ScoreAnswer,
                     ScoreQuestion)


def _peakedness(probs: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Confidence = peakedness of the distribution (Jev's definition)."""
    return 1.0 - torch.special.entr(probs).sum(dim=dim) / torch.log(
        torch.tensor(probs.shape[dim], dtype=probs.dtype, device=probs.device)
    )


class ParallelDecisionHeads(nn.Module):
    """Per-question readout over the shared sequence, all in one forward."""

    def __init__(self, cfg: FlashConfig, embed: nn.Embedding,
                 tokenizer_encode, max_len: int):
        super().__init__()
        rd = cfg.d_model * (2 if cfg.bidirectional else 1) \
            + (cfg.d_model if cfg.hybrid_readout else 0)     # readout dim
        self.cfg = cfg
        self.embed = embed          # shared byte embedding (no recurrence)
        self.encode_fn = tokenizer_encode
        self.max_len = max_len
        self.scale = rd ** -0.5
        self.pool_mode = getattr(cfg, "pool_mode", "mean")
        self.ordinal_score = getattr(cfg, "ordinal_score", False)
        if self.pool_mode not in ("mean", "attention"):
            raise ValueError(f"unknown pool_mode: {self.pool_mode}")

        self.attn_key = nn.Linear(rd, rd, bias=False)     # position keys
        self.choice_attn = nn.Linear(rd, rd, bias=False)  # per-type position keys
        self.score_attn = nn.Linear(rd, rd, bias=False)   # (no cross-question
        self.prob_attn = nn.Linear(rd, rd, bias=False)    #  gradient interference)
        self.query_proj = nn.Linear(cfg.d_model, rd, bias=False)  # query -> readout dim
        self.opt_proj = nn.Linear(cfg.d_model, rd, bias=False)    # options -> readout dim
        self.choice_proj = nn.Linear(rd, rd, bias=False)  # per-question scorer
        self.score_proj = nn.Linear(rd, cfg.max_score_levels)
        self.prob_head = nn.Linear(rd, 1)
        self.prob_pos = nn.Linear(rd, 1, bias=False)   # per-position scorer

        # Ordinal Score head: one scalar + ordered thresholds.
        if self.ordinal_score:
            self.ordinal_value = nn.Linear(rd, 1)
            self.ordinal_base = nn.Parameter(torch.tensor(-1.0))
            self.ordinal_deltas = nn.Parameter(
                torch.full((cfg.max_score_levels - 1,), 0.5))

        # Post-hoc temperatures (non-persistent: old checkpoints still load).
        self.register_buffer("choice_temperature", torch.tensor(1.0),
                             persistent=False)
        self.register_buffer("score_temperature", torch.tensor(1.0),
                             persistent=False)
        self.register_buffer("prob_temperature", torch.tensor(1.0),
                             persistent=False)

        # Cache for byte-token ids (the option set is usually fixed; this
        # removes the Python tokenizer from the training inner loop).
        self._id_cache: dict[str, torch.Tensor] = {}
        # Inference-only cache for option embeddings.  A 77-option request
        # otherwise re-encodes and re-projects 77 short texts on every call;
        # caching makes the service latency dominated by the state encode.
        self._opt_cache: dict[tuple[str, ...], torch.Tensor] = {}

    # ------------------------------------------------------------------
    # text helpers
    # ------------------------------------------------------------------
    def _ids(self, text: str) -> torch.Tensor:
        ids = self._id_cache.get(text)
        if ids is None:
            ids = torch.tensor(self.encode_fn(text, self.max_len),
                               dtype=torch.long)
            if len(self._id_cache) > 8192:
                self._id_cache.clear()
            self._id_cache[text] = ids
        return ids

    def _mean_embed(self, text: str, device: torch.device) -> torch.Tensor:
        return self.embed(self._ids(text).to(device)).mean(dim=0)  # (d_model,)

    def _question_query(self, q: Question, device: torch.device) -> torch.Tensor:
        """Question descriptor -> (d_model,) query used by attention pooling."""
        if isinstance(q, ChoiceQuestion):
            texts = [q.prompt] if q.prompt else list(q.options)
        elif isinstance(q, ScoreQuestion):
            texts = [q.prompt] if q.prompt else list(q.levels)
        else:
            texts = [q.prompt]
        texts = [t for t in texts if t]
        if not texts:
            return torch.zeros(self.embed.embedding_dim, device=device)
        return torch.stack([self._mean_embed(t, device) for t in texts], 0).mean(0)

    # ------------------------------------------------------------------
    # pooling / scoring
    # ------------------------------------------------------------------
    def _pool_attention(self, y: torch.Tensor, query: torch.Tensor,
                        pad_mask: torch.Tensor | None = None,
                        attn_key: nn.Module | None = None) -> torch.Tensor:
        """Per-question attention-pool over the shared sequence -> (B, rd)."""
        q = self.query_proj(query)                       # (rd,)
        key_fn = attn_key if attn_key is not None else self.attn_key
        scores = torch.einsum("d,btd->bt", q, key_fn(y)) * self.scale
        if pad_mask is not None:
            scores = scores.masked_fill(~pad_mask, float("-inf"))
        alpha = torch.softmax(scores, dim=-1)
        return torch.einsum("bt,btd->bd", alpha, y)

    def _mean_pool(self, y: torch.Tensor,
                   pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        if pad_mask is None:
            return y.mean(dim=1)
        m = pad_mask.unsqueeze(-1).float()
        return (y * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    def _pool_question(self, y: torch.Tensor, q: Question,
                       pad_mask: torch.Tensor | None,
                       attn_key: nn.Module) -> torch.Tensor:
        if self.pool_mode == "attention":
            query = self._question_query(q, y.device)
            return self._pool_attention(y, query, pad_mask, attn_key)
        return self._mean_pool(y, pad_mask)

    def _embed_options(self, options: tuple[str, ...],
                       device: torch.device) -> torch.Tensor:
        """Options -> (1, n_opt, rd) in readout space.

        During eval the option set is usually fixed (77 intents, a routing
        label set, ...), so cache the projected embeddings.  Training never
        hits the cache because the shared embedding is still updating.
        """
        if not self.training:
            cached = self._opt_cache.get(options)
            if cached is not None:
                return cached.to(device)
        per_opt = [self.opt_proj(self._mean_embed(o, device))
                   for o in options]
        opts = torch.stack(per_opt, dim=0).unsqueeze(0)
        if not self.training:
            self._opt_cache[options] = opts.detach()
        return opts

    def clear_option_cache(self) -> None:
        self._opt_cache.clear()

    def train(self, mode: bool = True):
        """Drop the inference option cache when entering training."""
        if mode and hasattr(self, "_opt_cache"):
            self._opt_cache.clear()
        return super().train(mode)

    def _option_scores(self, y: torch.Tensor, options: tuple[str, ...],
                       q: Question, pad_mask: torch.Tensor | None,
                       attn_key: nn.Module) -> torch.Tensor:
        opts = self._embed_options(options, y.device)     # (1,N,rd)
        pooled = self._pool_question(y, q, pad_mask, attn_key)  # (B,rd)
        return torch.einsum("nd,bd->bn", opts[0], pooled) * self.scale

    def choice_probs_from_pooled(self, pooled: torch.Tensor,
                                 q: ChoiceQuestion,
                                 temperature: float | torch.Tensor = 1.0
                                 ) -> torch.Tensor:
        """Option match against an already-pooled state (streaming path)."""
        opts = self._embed_options(q.options, pooled.device)  # (1,N,rd)
        scores = torch.einsum("nd,bd->bn", opts[0], pooled) * self.scale
        return F.softmax(scores / temperature, dim=-1)

    def _ordinal_thresholds(self, k: int) -> torch.Tensor:
        """Ordered thresholds (k-1,) from a base + softplus increments."""
        if k <= 1:
            return torch.empty(0, device=self.ordinal_base.device)
        if k == 2:
            return self.ordinal_base.view(1)
        deltas = F.softplus(self.ordinal_deltas[:k - 2])
        return torch.cat([self.ordinal_base.view(1), self.ordinal_base + torch.cumsum(deltas, 0)])

    def score_probs_from_pooled(self, pooled: torch.Tensor,
                                q: ScoreQuestion,
                                temperature: float | torch.Tensor = 1.0
                                ) -> torch.Tensor:
        if not self.ordinal_score:
            opts = self._embed_options(q.levels, pooled.device)
            scores = torch.einsum("nd,bd->bn", opts[0], pooled) * self.scale
            return F.softmax(scores / temperature, dim=-1)

        v = self.ordinal_value(pooled).squeeze(-1) / temperature  # (B,)
        th = self._ordinal_thresholds(len(q.levels)) / temperature
        cum = torch.sigmoid(th.unsqueeze(0) - v.unsqueeze(1))      # (B,K-1)
        zeros = torch.zeros(cum.shape[0], 1, device=cum.device, dtype=cum.dtype)
        ones = torch.ones_like(zeros)
        cum = torch.cat([zeros, cum, ones], dim=1)                 # (B,K+1)
        probs = (cum[:, 1:] - cum[:, :-1]).clamp_min(1e-6)
        return probs / probs.sum(dim=-1, keepdim=True)

    def prob_from_logit(self, logit: torch.Tensor,
                        temperature: float | torch.Tensor = 1.0
                        ) -> torch.Tensor:
        return torch.sigmoid(logit / temperature)

    # ------------------------------------------------------------------
    # batched probs (training readouts)
    # ------------------------------------------------------------------
    def choice_probs(self, y: torch.Tensor, q: ChoiceQuestion,
                     pad_mask: torch.Tensor | None = None,
                     temperature: float | torch.Tensor = 1.0
                     ) -> torch.Tensor:
        pooled = self._pool_question(y, q, pad_mask, self.choice_attn)
        return self.choice_probs_from_pooled(pooled, q, temperature)

    def score_probs(self, y: torch.Tensor, q: ScoreQuestion,
                    pad_mask: torch.Tensor | None = None,
                    temperature: float | torch.Tensor = 1.0
                    ) -> torch.Tensor:
        pooled = self._pool_question(y, q, pad_mask, self.score_attn)
        return self.score_probs_from_pooled(pooled, q, temperature)

    def prob_scalar(self, y: torch.Tensor, q: ProbabilityQuestion,
                    pad_mask: torch.Tensor | None = None,
                    temperature: float | torch.Tensor = 1.0
                    ) -> torch.Tensor:
        """Probability readout.

        ``mean`` keeps the position-robust per-position scorer (measured:
        logsumexp was fooled by spurious peaks).  ``attention`` pools with
        the proposition text, then applies the scalar head.
        """
        if self.pool_mode == "attention":
            pooled = self._pool_question(y, q, pad_mask, self.prob_attn)
            logit = self.prob_head(pooled) / temperature          # (B,1)
            return torch.sigmoid(logit)

        scores = self.prob_pos(y).squeeze(-1)                     # (B,T)
        if pad_mask is not None:
            scores = scores.masked_fill(~pad_mask, 0.0)
            denom = pad_mask.sum(dim=1, keepdim=True).clamp(min=1)
        else:
            denom = y.shape[1]
        logit = scores.sum(dim=-1, keepdim=True) / denom
        return torch.sigmoid(logit / temperature)

    # ------------------------------------------------------------------
    # single-item answer builders (inference)
    # ------------------------------------------------------------------
    def _choice(self, y: torch.Tensor, q: ChoiceQuestion) -> ChoiceAnswer:
        dist = self.choice_probs(y, q, temperature=self.choice_temperature)[0]
        choice = int(dist.argmax().item())
        return ChoiceAnswer(id=q.id, distribution=dist.tolist(),
                            choice=choice,
                            confidence=float(_peakedness(dist).item()))

    def _score(self, y: torch.Tensor, q: ScoreQuestion) -> ScoreAnswer:
        dist = self.score_probs(y, q, temperature=self.score_temperature)[0]
        level = int(dist.argmax().item())
        return ScoreAnswer(id=q.id, distribution=dist.tolist(),
                           level=level,
                           confidence=float(_peakedness(dist).item()))

    def _probability(self, y: torch.Tensor,
                     q: ProbabilityQuestion) -> ProbabilityAnswer:
        p = self.prob_scalar(y, q, temperature=self.prob_temperature)[0, 0].item()
        return ProbabilityAnswer(id=q.id, probability=p,
                                 confidence=1.0 - 2.0 * abs(p - 0.5))

    def forward(self, y: torch.Tensor, questions: list[Question]
                ) -> dict[str, object]:
        """y: (B, T, D). All questions answered in parallel from it."""
        answers: dict[str, object] = {}
        for q in questions:
            if isinstance(q, ChoiceQuestion):
                answers[q.id] = self._choice(y, q)
            elif isinstance(q, ScoreQuestion):
                answers[q.id] = self._score(y, q)
            elif isinstance(q, ProbabilityQuestion):
                answers[q.id] = self._probability(y, q)
            else:  # pragma: no cover - schema exhaustiveness guard
                raise TypeError(f"unknown question type: {type(q)}")
        return answers

    def train_forward(self, y: torch.Tensor, questions: list[Question],
                      pad_mask: torch.Tensor | None = None
                      ) -> dict[str, torch.Tensor]:
        """Batch probs per question id — the training readout (B, n_classes).

        Temperature is deliberately not applied here: calibration is fit
        post-hoc on a held-out split and only used at inference.
        """
        out: dict[str, torch.Tensor] = {}
        for q in questions:
            if isinstance(q, ChoiceQuestion):
                out[q.id] = self.choice_probs(y, q, pad_mask=pad_mask)
            elif isinstance(q, ScoreQuestion):
                out[q.id] = self.score_probs(y, q, pad_mask=pad_mask)
            elif isinstance(q, ProbabilityQuestion):
                p = self.prob_scalar(y, q, pad_mask=pad_mask)
                out[q.id] = torch.cat([p, 1.0 - p], dim=-1)  # (B, 2)
            else:  # pragma: no cover
                raise TypeError(f"unknown question type: {type(q)}")
        return out

    # ------------------------------------------------------------------
    # calibration helpers
    # ------------------------------------------------------------------
    def set_temperature(self, choice: float | None = None,
                        score: float | None = None,
                        prob: float | None = None) -> None:
        if choice is not None:
            self.choice_temperature.fill_(float(choice))
        if score is not None:
            self.score_temperature.fill_(float(score))
        if prob is not None:
            self.prob_temperature.fill_(float(prob))

    def get_temperature(self) -> dict[str, float]:
        return {"choice": float(self.choice_temperature.item()),
                "score": float(self.score_temperature.item()),
                "prob": float(self.prob_temperature.item())}
