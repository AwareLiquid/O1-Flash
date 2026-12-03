"""O1-Flash v2: per-token recurrence, chunked scan, streaming readout."""

import torch
import pytest

from mt_flash.checkpoint import load_checkpoint, save_checkpoint
from mt_flash.config import o1_flash_tiny
from mt_flash.model import O1Flash
from mt_flash.schema import ChoiceQuestion, ProbabilityQuestion, ScoreQuestion


def _cfg(**kw):
    cfg = o1_flash_tiny()
    cfg.bidirectional = False
    cfg.use_ffn = False
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _model(**kw):
    m = O1Flash(_cfg(**kw))
    m.eval()
    return m


def test_per_token_output_is_causal():
    """Changing the last token must not change earlier positions.

    The historical v1 core broadcast the final state over every position,
    so this test fails there; v2 keeps the actual per-token trajectory.
    """
    m = _model()
    ids = torch.randint(0, 256, (2, 24))
    ids2 = ids.clone()
    ids2[:, -1] = (ids2[:, -1] + 1) % 256
    with torch.no_grad():
        y1, _ = m.encoder(ids)
        y2, _ = m.encoder(ids2)
    assert torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-6)
    assert not torch.allclose(y1[:, -1], y2[:, -1])


def test_chunked_scan_matches_full_forward():
    m = _model()
    ids = torch.randint(0, 256, (2, 32))
    with torch.no_grad():
        y_full, h_full = m.encoder(ids)
        y_a, h_a = m.encoder.encode_stream(ids[:, :16])
        y_b, h_b = m.encoder.encode_stream(ids[:, 16:], h_prev=h_a)
        y_cat = torch.cat([y_a, y_b], dim=1)
    assert torch.allclose(y_cat, y_full, atol=1e-4)
    for a, b in zip(h_b, h_full):
        assert torch.allclose(a, b, atol=1e-4)


def test_streaming_mean_matches_full_decide():
    m = _model()
    text = "server down since 03:12; 400 tickets in the infra queue"
    q = ChoiceQuestion(id="route", options=("billing", "infra", "other"))
    with torch.no_grad():
        full = m.decide(text, [q]).answers["route"].distribution
        ids = m._ids_for(text).unsqueeze(0)
        half = ids.shape[1] // 2
        s = m.stream([q])
        s.feed(ids[:, :half])
        s.feed(ids[:, half:])
        streamed = s.finish().answers["route"].distribution
    assert torch.allclose(torch.tensor(full), torch.tensor(streamed), atol=1e-5)


def test_streaming_attention_matches_full_decide():
    m = _model(pool_mode="attention")
    text = "server down since 03:12; 400 tickets in the infra queue"
    q = ScoreQuestion(id="sev", levels=("low", "mid", "high"))
    with torch.no_grad():
        full = m.decide(text, [q]).answers["sev"].distribution
        ids = m._ids_for(text).unsqueeze(0)
        s = m.stream([q])
        for i in range(0, ids.shape[1], 5):
            s.feed(ids[:, i:i + 5])
        streamed = s.finish().answers["sev"].distribution
    assert torch.allclose(torch.tensor(full), torch.tensor(streamed), atol=1e-4)


def test_streaming_state_size_is_flat():
    m = _model(d_model=32, n_layers=1)
    q = ProbabilityQuestion(id="p", prompt="is this urgent")
    s = m.stream([q])
    sizes = []
    for _ in range(4):
        s.feed(torch.randint(0, 256, (1, 16)))
        sizes.append(s.state_bytes)
    assert len(set(sizes)) == 1


def test_streaming_rejects_bidirectional():
    cfg = o1_flash_tiny()
    cfg.bidirectional = True
    m = O1Flash(cfg)
    with pytest.raises(ValueError):
        m.stream([ChoiceQuestion(id="x", options=("a", "b"))])


def test_ordinal_score_is_schema_bounded():
    m = _model(ordinal_score=True)
    q = ScoreQuestion(id="s", levels=("low", "mid", "high", "critical"))
    ans = m.decide("review text", [q]).answers["s"]
    assert len(ans.distribution) == 4
    assert abs(sum(ans.distribution) - 1.0) < 1e-6
    assert all(p >= 0 for p in ans.distribution)


def test_checkpoint_roundtrip(tmp_path):
    m = _model()
    path = tmp_path / "m.pt"
    save_checkpoint(path, m, cats=["a", "b"], metrics={"acc": 0.5})
    m2, ckpt = load_checkpoint(path)
    assert ckpt["metrics"]["acc"] == 0.5
    text = "hello"
    q = ChoiceQuestion(id="q", options=("a", "b"))
    with torch.no_grad():
        a = m.decide(text, [q]).answers["q"].distribution
        b = m2.decide(text, [q]).answers["q"].distribution
    assert torch.allclose(torch.tensor(a), torch.tensor(b), atol=1e-6)
