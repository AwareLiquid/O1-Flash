"""Split-conformal coverage sanity checks."""

import torch

from mt_flash.conformal import SplitConformal


def test_split_conformal_covers_on_exchangeable_data():
    torch.manual_seed(0)
    n, c = 4000, 5
    logits = torch.randn(n, c)
    probs = torch.softmax(logits, -1)
    targets = torch.distributions.Categorical(probs=probs).sample()
    cal_probs, cal_y = probs[:2000], targets[:2000]
    te_probs, te_y = probs[2000:], targets[2000:]

    cp = SplitConformal(alpha=0.1).fit(cal_probs, cal_y)
    cov = cp.coverage(te_probs, te_y)
    assert cov >= 0.86
    assert 1.0 <= cp.average_set_size(te_probs) <= c


def test_split_conformal_rejects_invalid_alpha():
    try:
        SplitConformal(alpha=0.0)
    except ValueError:
        return
    raise AssertionError("alpha=0 should raise")
