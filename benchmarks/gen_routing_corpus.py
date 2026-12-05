"""Generate synthetic routing decisions with the JevBench public label set.

Labels/descriptions mirror the public routing family (math / coding /
coding_agent / document / tools / general), but the items are authored
templates, not public questions.  Used to fine-tune the v2 student on a
family it currently scores 0/12 on.

    python -m benchmarks.gen_routing_corpus out.jsonl --n 2400 --seed 0
"""
from __future__ import annotations

import argparse
import json
import random

LABELS = ["math", "coding", "coding_agent", "document", "tools", "general"]
CRITERIA = {
    "coding": "Self-contained code writing or explanation without repository operations",
    "coding_agent": "Inspect/edit repository files or run tests",
    "document": "Answer from a supplied document",
    "general": "None of the specialist categories",
    "math": "Self-contained calculation or proof",
    "tools": "Carry out an external service action",
}
INSTRUCTIONS = ("Choose the specialist needed for the request. File edits with "
                "test execution use coding_agent, even if code-related.")


def _math(rng):
    a, b = rng.randint(2, 99), rng.randint(2, 99)
    templates = [
        f"Compute {a} * {b}.",
        f"What is the LCM of {a} and {b}?",
        f"Solve for x: {a}x + {b} = {a * 3 + b}.",
        f"What is {rng.randint(1, 90)}% of {rng.randint(20, 900)}?",
        "Prove that the sum of two even integers is even.",
        f"Find the derivative of x^{rng.randint(2, 5)} + {a}x.",
        f"Simplify ({a} + {b}) / {rng.randint(2, 12)}.",
        f"Is {a * b} divisible by {rng.choice([2, 3, 5, 7])}?",
        f"Compute the gcd of {a} and {b}.",
        f"How many ways can {rng.randint(3, 8)} people sit in a row?",
    ]
    return rng.choice(templates)


def _coding(rng):
    templates = [
        "Write a Python function that reverses a list.",
        "Explain how a hash map handles collisions.",
        "Implement quicksort in JavaScript.",
        f"Write a regex that matches {rng.choice(['dates', 'emails', 'hashtags', 'hex colors'])}.",
        "What does this code print: print([x*x for x in range(5)])?",
        "Write a SQL query selecting the top 10 customers by revenue.",
        "Explain the difference between a list and a tuple in Python.",
        "Implement a binary search in Rust.",
        "Write a TypeScript type for an API response with id and name.",
        "Explain Big-O for merge sort.",
    ]
    return rng.choice(templates)


def _coding_agent(rng):
    templates = [
        "Open the repository, find the failing test, and fix it.",
        "Add a unit test for src/auth.py and run pytest.",
        "Refactor the module in this repo without changing behavior.",
        "Inspect the codebase and update the README.",
        "Run the test suite and fix the import error.",
        "Use git to find which commit broke the build.",
        "Edit package.json and run the linter.",
        "Search the source tree for deprecated calls and patch them.",
        "Create a migration file and run the database tests.",
        "Read the CI log, reproduce the failure locally, and patch it.",
    ]
    return rng.choice(templates)


def _document(rng):
    templates = [
        "According to the attached contract, what is the termination notice period?",
        "Summarize the provided PDF.",
        "Answer from the supplied document: what is the refund policy?",
        "Using the document below, extract the effective date.",
        "What does the policy document say about data retention?",
        "According to the attached spec, which fields are required?",
        "Read the provided report and list the main risks.",
        "From the attached manual, how do I reset the device?",
        "Using the supplied memo, who approved the budget?",
        "What is the warranty term in the attached document?",
    ]
    return rng.choice(templates)


def _tools(rng):
    templates = [
        f"Send an email to {rng.choice(['Anna', 'the supplier', 'support', 'the team'])} about the delay.",
        f"Book a meeting with {rng.choice(['Sam', 'the design team', 'finance'])} next Tuesday.",
        f"Search the web for the population of {rng.choice(['Peru', 'Japan', 'Kenya', 'Chile'])}.",
        "Create a calendar event for the launch review.",
        "Post a message to Slack announcing the maintenance window.",
        "Call the weather API for tomorrow in Berlin.",
        "Open a ticket in the issue tracker for the login bug.",
        "Add the invoice to the shared drive.",
        "Send the weekly report to the leadership channel.",
        "Schedule a reminder for the renewal date.",
    ]
    return rng.choice(templates)


def _general(rng):
    templates = [
        "Tell me a joke.",
        "What is your name?",
        "Explain photosynthesis in one sentence.",
        "Suggest a good name for a cat.",
        "Recommend a movie for tonight.",
        "How do I stay motivated?",
        "What is a fun fact about the ocean?",
        "Give me a quote about perseverance.",
        "What should I cook for dinner?",
        "Describe a rainbow to a child.",
    ]
    return rng.choice(templates)


GENS = {"math": _math, "coding": _coding, "coding_agent": _coding_agent,
        "document": _document, "tools": _tools, "general": _general}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    per = max(1, args.n // len(LABELS))
    rows = []
    for lab in LABELS:
        gen = GENS[lab]
        seen = set()
        tries = 0
        while sum(1 for r in rows if r["expected"] == lab) < per and tries < per * 20:
            tries += 1
            text = gen(rng)
            if text in seen:
                continue
            seen.add(text)
            rows.append({
                "family": "routing",
                "state": text,
                "instructions": INSTRUCTIONS,
                "criteria": dict(CRITERIA),
                "labels": list(LABELS),
                "expected": lab,
            })
    rng.shuffle(rows)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}: {len(rows)} items")


if __name__ == "__main__":
    main()
