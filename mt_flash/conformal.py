"""Split conformal prediction for typed Choice decisions.

A calibrated probability is useful; a *set* with a distribution-free
coverage guarantee is often what a production decision layer actually
needs ("answer if the 90% set has one label, otherwise route").  This is
the standard split-conformal construction for classification:

    score_i = 1 - p_i(y_true)            (non-conformity)
    q = ceil((n + 1) * (1 - alpha)) / n quantile of calibration scores
    C(x) = { y : 1 - p_x(y) <= q }

Under exchangeability, P(y_true in C(x)) >= 1 - alpha.

The implementation is deliberately small and dependency-free; it is a
reporting/abstention helper, not part of the training loss.
"""

from __future__ import annotations

import math

import torch


class SplitConformal:
    """Split-conformal prediction sets for a fixed classifier."""

    def __init__(self, alpha: float = 0.1):
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0,1), got {alpha}")
        self.alpha = float(alpha)
        self.q: float | None = None
        self.n_cal: int = 0

    def fit(self, probs: torch.Tensor, targets: torch.Tensor) -> "SplitConformal":
        """Fit the non-conformity threshold on a held-out calibration set."""
        if probs.ndim != 2 or targets.ndim != 1:
            raise ValueError("probs must be (N,C), targets (N,)")
        n = probs.shape[0]
        if n == 0:
            raise ValueError("empty calibration set")
        true_p = probs.gather(1, targets.view(-1, 1)).squeeze(1)
        scores = 1.0 - true_p
        # Finite-sample corrected quantile.
        k = math.ceil((n + 1) * (1.0 - self.alpha))
        k = min(max(k, 1), n)
        self.q = float(torch.sort(scores).values[k - 1].item())
        self.n_cal = n
        return self

    def prediction_set(self, probs: torch.Tensor) -> torch.Tensor:
        """Boolean (N,C) mask: True = include this label in the set."""
        if self.q is None:
            raise RuntimeError("call fit() first")
        return (1.0 - probs) <= self.q + 1e-12

    def coverage(self, probs: torch.Tensor, targets: torch.Tensor) -> float:
        """Empirical coverage of the prediction sets on a test split."""
        mask = self.prediction_set(probs)
        return float(mask.gather(1, targets.view(-1, 1)).float().mean().item())

    def average_set_size(self, probs: torch.Tensor) -> float:
        return float(self.prediction_set(probs).float().sum(dim=1).mean().item())
