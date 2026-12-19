"""Hard-style procedural corpus generator and group-merging tests."""

import json
import random

from benchmarks.gen_hardstyle_corpus import FAMILIES, GENERATORS
from benchmarks.train_single_base import build_groups, group_name


def test_hardstyle_generator_has_all_families_and_valid_rows():
    seen = set()
    for fam in FAMILIES:
        rows = GENERATORS[fam](random.Random(7), "train", 8)
        assert rows, fam
        for r in rows:
            assert r["expected"] in [str(x) for x in r["labels"]], (fam, r)
            assert r["instructions"]
            assert r["state"]
            seen.add(json.dumps(r["state"], sort_keys=True))
    assert seen


def test_hardstyle_train_val_templates_are_disjoint():
    for fam in ("judge_hard", "long_policy", "tradeoff", "ambiguous",
                "trap", "multi_hop", "temporal_numeric", "adversarial",
                "routing_hard", "ordinal_impact"):
        tr = GENERATORS[fam](random.Random(11), "train", 8)
        va = GENERATORS[fam](random.Random(12), "val", 4)
        tr_text = " ".join(str(r["instructions"]) for r in tr).lower()
        va_text = " ".join(str(r["instructions"]) for r in va).lower()
        assert tr_text != va_text, fam


def test_ignore_instructions_merges_same_options():
    rows = [
        {"family": "t", "state": "one", "instructions": "Question A?",
         "criteria": {"false": "no", "true": "yes"},
         "labels": ["no", "yes"], "expected": "yes"},
        {"family": "t", "state": "two", "instructions": "Question B?",
         "criteria": {"false": "no", "true": "yes"},
         "labels": ["no", "yes"], "expected": "no"},
    ]
    separated, _ = build_groups(rows, 0.0, 0.0, 0, ignore_instructions=False)
    merged, _ = build_groups(rows, 0.0, 0.0, 0, ignore_instructions=True)
    assert len(separated) == 2
    assert len(merged) == 1
    key = next(iter(merged))
    assert "#" in group_name(key)
