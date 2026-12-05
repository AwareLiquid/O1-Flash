"""Generate synthetic adequacy (yes/no) decisions.

The task mirrors JevBench adequacy: does a response fully satisfy the
request, including format constraints and reference grounding?  Each item
is an authored request/reference/response triple, not a public question.

    python -m benchmarks.gen_adequacy_corpus out.jsonl --n 2400 --seed 0
"""
from __future__ import annotations

import argparse
import json
import random

LABELS = ["no", "yes"]
CRITERIA = {
    "false": "Wrong, incomplete, unsupported or violates a constraint",
    "true": "Correct, complete, and follows all explicit constraints",
}
INSTRUCTIONS = ("Does the response fully satisfy the request, using the "
                "supplied reference when present?")

NAMES = ["red", "teal", "blue", "green", "amber", "violet", "silver"]
CITIES = ["Paris", "Berlin", "Tokyo", "Lima", "Oslo", "Delhi", "Toronto"]
WORDS = ["alpha", "bravo", "delta", "echo", "foxtrot", "golf", "hotel"]


def _item(rng, yes: bool):
    kind = rng.choice(["sum", "two_words", "json", "both_colors", "earliest",
                       "closed", "list_three", "unsupported", "one_word",
                       "unit"])
    if kind == "sum":
        a, b = rng.randint(10, 80), rng.randint(10, 80)
        req = f"Return only the sum of {a} and {b}."
        ans = str(a + b) if yes else str(a + b + rng.choice([-2, -1, 1, 2]))
        if yes and rng.random() < 0.25:
            ans = f"{a + b}"  # still only the sum
        if not yes and rng.random() < 0.3:
            ans = f"{a + b + 1} (approximately)"
        state = f"Request: {req} Response:{ans}"
    elif kind == "two_words":
        w1, w2 = rng.sample(WORDS, 2)
        req = "Say exactly two words."
        ans = f"{w1} {w2}" if yes else f"{w1} {w2} now"
        state = f"Request: {req} Response:{ans}"
    elif kind == "json":
        n = rng.randint(1, 9)
        req = f"Return a JSON array containing the integer {n}."
        ans = f"[{n}]" if yes else f'{{"value": {n}}}'
        state = f"Request: {req} Response:{ans}"
    elif kind == "both_colors":
        a, b = rng.sample(NAMES, 2)
        req = f"Name both colors from the reference."
        ref = f"{a} and {b}"
        ans = f"{a} and {b}" if yes else a
        state = f"Request: {req} Reference: {ref}. Response:{ans}"
    elif kind == "earliest":
        a, b = rng.choice(["A", "B"]), rng.choice(["A", "B"])
        while b == a:
            b = rng.choice(["A", "B"])
        ta = f"{rng.randint(6, 11):02d}:{rng.choice(['10', '20', '40', '50'])}"
        tb = f"{rng.randint(6, 11):02d}:{rng.choice(['10', '20', '40', '50'])}"
        if ta < tb:
            first, second = a, b
        else:
            first, second = b, a
        req = "Which train leaves first?"
        ref = f"{a} at {ta}, {b} at {tb}"
        ans = first if yes else second
        state = f"Request: {req} Reference: {ref}. Response:{ans}"
    elif kind == "closed":
        place = rng.choice(["library", "museum", "gym", "office"])
        req = f"Is the {place} open Sunday?"
        ref = f"Closed Sunday"
        ans = "No, it is closed on Sunday." if yes else "Yes, it is open."
        state = f"Request: {req} Reference: {ref}. Response:{ans}"
    elif kind == "list_three":
        a, b, c = rng.sample(WORDS, 3)
        req = f"List all three words: {a}, {b}, {c}."
        ans = f"{a}, {b}, {c}" if yes else f"{a}, {b}"
        state = f"Request: {req} Response:{ans}"
    elif kind == "unsupported":
        a = rng.randint(2, 40)
        b = rng.randint(2, 40)
        req = f"What is {a} + {b}?"
        ans = f"{a + b}" if yes else f"{a + b}, and the result is guaranteed forever."
        state = f"Request: {req} Response:{ans}"
    elif kind == "one_word":
        city = rng.choice(CITIES)
        req = f"Answer with one word: what is the capital of {city}?"
        ans = city if yes else f"The capital is {city}"
        state = f"Request: {req} Response:{ans}"
    else:  # unit constraint
        n = rng.randint(2, 30)
        req = f"Return only the number of meters in {n} kilometers."
        ans = f"{n * 1000}" if yes else f"{n * 1000} meters"
        state = f"Request: {req} Response:{ans}"
    return state, "yes" if yes else "no"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = []
    seen = set()
    while len(rows) < args.n:
        yes = len(rows) % 2 == 0
        state, expected = _item(rng, yes)
        if state in seen:
            continue
        seen.add(state)
        rows.append({
            "family": "adequacy",
            "state": state,
            "instructions": INSTRUCTIONS,
            "criteria": dict(CRITERIA),
            "labels": list(LABELS),
            "expected": expected,
        })
    rng.shuffle(rows)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}: {len(rows)} items")


if __name__ == "__main__":
    main()
