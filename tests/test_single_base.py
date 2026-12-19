"""Single-model multi-family training + long-window service tests."""

import torch

from benchmarks.train_single_base import (build_groups, collate, core_text,
                                           prepare_rows)
from jev_service_flash import DecisionService
from mt_flash.checkpoint import save_checkpoint
from mt_flash.config import o1_flash_tiny
from mt_flash.model import O1Flash


def _row(state, labels, expected, instructions="Pick one.", criteria=None,
         teacher=None):
    row = {"family": "test", "state": state, "instructions": instructions,
           "criteria": criteria, "labels": labels, "expected": expected}
    if teacher is not None:
        row["teacher"] = teacher
    return row


def test_prepare_rows_maps_target_and_teacher():
    labels = ["a", "b", "c"]
    rows = [
        _row("x", labels, "b",
             teacher={"probs": {"a": 0.2, "b": 0.8}}),
        _row("y", labels, "a"),
    ]
    out = prepare_rows(rows, teacher_alpha=0.5)
    assert [r["y"] for r in out] == [1, 0]
    assert out[0]["teacher"] == [0.2, 0.8, 0.0]
    assert out[1]["teacher"] is None
    # Without a teacher objective, teacher metadata is ignored.
    out2 = prepare_rows(rows, teacher_alpha=0.0)
    assert all(r["teacher"] is None for r in out2)


def test_build_groups_keeps_label_sets_separate():
    rows = [
        _row("s1", ["a", "b"], "a", "Q1"),
        _row("s2", ["a", "b"], "b", "Q1"),
        _row("s3", ["a", "b", "c"], "c", "Q2"),
    ]
    groups, vals = build_groups(rows, teacher_alpha=0.0, holdout_frac=0.0,
                                seed=0)
    assert len(groups) == 2
    assert not vals
    assert len(groups[("Q1", ("a", "b"), "")]["rows"]) == 2
    assert len(groups[("Q2", ("a", "b", "c"), "")]["rows"]) == 1
    assert core_text(rows[0]) == "s1\nQ1"


def test_collate_tensors_with_teacher():
    model = O1Flash(o1_flash_tiny())
    rows = [
        {"text": "short", "y": 1, "teacher": [0.25, 0.75]},
        {"text": "a longer state", "y": 0, "teacher": None},
    ]
    ids, mask, targets, teacher = collate(model, rows, torch.device("cpu"))
    assert ids.shape[0] == 2 and mask.shape == ids.shape
    assert targets.tolist() == [1, 0]
    assert teacher.shape == (2, 2)
    assert torch.allclose(teacher[0], torch.tensor([0.25, 0.75]))
    assert torch.allclose(teacher[1], torch.zeros(2))


def test_service_max_seq_len_override(tmp_path):
    ck = tmp_path / "tiny.pt"
    save_checkpoint(ck, O1Flash(o1_flash_tiny()), cats=[])
    svc = DecisionService(str(ck), device="cpu", max_seq_len=4096)
    assert svc.model.cfg.max_seq_len == 4096
    assert svc.model.heads.max_len == 4096
    payload = {
        "state": "Order shipped on 3 September." * 30,
        "questions": {"decision": {
            "type": "noul", "instructions": "Was it shipped?",
            "criteria": {"true": "yes", "false": "no"},
        }},
    }
    resp = svc.decide(payload)
    assert resp["usage"]["input_tokens"] > 64
    assert 0.0 <= resp["answers"]["decision"]["noul"] <= 1.0
