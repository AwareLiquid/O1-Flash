"""Calibrated-confidence training reference (RLCD-inspired).

Jev's RLCD (Reinforcement Learning for Calibrated Decisions) optimises for
probabilities that match outcomes: across many predictions, a 90% answer
should be right about 90% of the time. This module provides the open
reference objective for the same property:

- ``brier_loss``      proper scoring rule over the predicted distribution
- ``expected_calibration_error``   the standard ECE metric (with target bin
                      assignment by argmax — the "decision ECE" flavour)
- ``decision_ce_loss`` cross-entropy on the argmax target (the accuracy term)

A training step minimises brier + decision CE jointly. ECE is the report
metric, not the loss. No RL here: it is a reference recipe, honest about
that difference from TypeSafe's unpublished method.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def brier_loss(probs: torch.Tensor, target_onehot: torch.Tensor) -> torch.Tensor:
    """Mean squared error between distribution and one-hot outcome."""
    return torch.mean((probs - target_onehot) ** 2)


def decision_ce_loss(probs: torch.Tensor, target_idx: torch.Tensor) -> torch.Tensor:
    """Cross-entropy from *probabilities*, not logits.

    ``F.cross_entropy`` applies log_softmax internally; passing already
    softmaxed probabilities there is a double-softmax.  Once a model
    saturates (p -> one-hot), that path has vanishing gradients and can
    stall at a constant class.  Use log-probabilities explicitly.
    """
    logp = torch.log(probs.clamp_min(1e-9))
    return F.nll_loss(logp, target_idx)


def expected_calibration_error(probs: torch.Tensor, target_idx: torch.Tensor,
                               n_bins: int = 10) -> float:
    """ECE on decision tasks: confidence = peakedness, correctness = argmax."""
    conf = 1.0 - torch.special.entr(probs).sum(dim=-1) / torch.log(
        torch.tensor(probs.shape[-1], dtype=probs.dtype, device=probs.device)
    )
    correct = (probs.argmax(dim=-1) == target_idx).float()
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (conf >= lo) & (conf < hi)
        if mask.sum() == 0:
            continue
        acc = correct[mask].mean().item()
        avg_conf = conf[mask].mean().item()
        ece += (mask.sum().item() / probs.shape[0]) * abs(acc - avg_conf)
    return ece


def calibration_step(probs: torch.Tensor, target_idx: torch.Tensor,
                     brier_weight: float = 1.0) -> torch.Tensor:
    """Combined training objective; ECE is tracked separately, not trained on."""
    onehot = F.one_hot(target_idx, num_classes=probs.shape[-1]).float()
    return brier_weight * brier_loss(probs, onehot) \
        + decision_ce_loss(probs, target_idx)


def brier_score(probs: torch.Tensor, target_idx: torch.Tensor) -> float:
    """Mean Brier score (lower is better) for reporting."""
    onehot = F.one_hot(target_idx, num_classes=probs.shape[-1]).float()
    return float(((probs - onehot) ** 2).sum(dim=-1).mean().item())


def fit_temperature(probs: torch.Tensor, target_idx: torch.Tensor,
                    max_iter: int = 100) -> float:
    """Post-hoc temperature minimising NLL on a held-out calibration split.

    ``probs`` are the raw softmax probabilities from ``train_forward`` (T=1).
    Returns a scalar temperature; inference uses ``softmax(log(p) / T)``.
    """
    logits = torch.log(probs.clamp_min(1e-9))
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), target_idx)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def apply_temperature(probs: torch.Tensor, temperature: float) -> torch.Tensor:
    """Temperature-scale a probability vector (T>1 softens, T<1 sharpens)."""
    logits = torch.log(probs.clamp_min(1e-9))
    return F.softmax(logits / float(temperature), dim=-1)


class TemperatureCalibrator:
    """Small fit/apply wrapper used by the trainer and serving code."""

    def __init__(self, temperature: float = 1.0):
        self.temperature = float(temperature)

    def fit(self, probs: torch.Tensor, targets: torch.Tensor) -> "TemperatureCalibrator":
        self.temperature = fit_temperature(probs, targets)
        return self

    def __call__(self, probs: torch.Tensor) -> torch.Tensor:
        return apply_temperature(probs, self.temperature)
