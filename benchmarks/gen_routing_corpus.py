"""Generate synthetic routing decisions with the JevBench public label set.

Labels/descriptions mirror the public routing family (math / coding /
coding_agent / document / tools / general), but the items are authored
templates, not public questions.  The template bank is deliberately broad:
each class has 25+ sentence patterns plus randomized entities/numbers.

    python -m benchmarks.gen_routing_corpus out.jsonl --n 4800 --seed 0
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

CITIES = ["Berlin", "Tokyo", "Lima", "Nairobi", "Oslo", "Delhi", "Toronto",
          "Lisbon", "Seoul", "Cairo", "Sydney", "Austin"]
PEOPLE = ["Anna", "Sam", "Maya", "Luis", "Priya", "Noah", "Elena", "Ken",
          "Fatima", "Omar", "Grace", "Diego"]
DOCS = ["contract", "PDF", "specification", "manual", "report", "memo",
        "policy document", "invoice", "lease", "security policy", "SOP",
        "statement of work"]
SERVICES = ["email", "the calendar", "Slack", "the issue tracker", "the CRM",
            "the weather API", "the payment API", "the shared drive",
            "the booking system", "the notification service", "GitHub",
            "the shipping API"]


def _num(rng, lo=2, hi=99):
    return rng.randint(lo, hi)


def _math(rng):
    a, b, c = _num(rng), _num(rng), _num(rng, 90, 500)
    p, n = rng.randint(1, 95), _num(rng, 50, 900)
    x = rng.randint(2, 9)
    templates = [
        f"Compute {a} * {b}.",
        f"What is {a} + {b} - {c}?",
        f"What is the LCM of {a} and {b}?",
        f"Find the gcd of {a} and {b}.",
        f"Solve for x: {a}x + {b} = {a * x + b}.",
        f"Solve the system: x + y = {a}, x - y = {b}.",
        f"What is {p}% of {n}?",
        f"Increase {n} by {p}%.",
        f"Simplify the fraction {a}/{b}.",
        f"Compute ({a} + {b}) / {rng.randint(2, 12)}.",
        f"Is {a * b} divisible by {rng.choice([2, 3, 5, 7, 11])}?",
        f"Find the derivative of x^{rng.randint(2, 6)} + {a}x + {b}.",
        f"Integrate {a}x + {b} with respect to x.",
        f"What is the area of a circle with radius {a}?",
        f"What is the hypotenuse of a right triangle with legs {a} and {b}?",
        f"How many ways can {rng.randint(3, 8)} people sit in a row?",
        f"How many 3-person committees can be chosen from {rng.randint(5, 12)} people?",
        f"What is the probability of rolling a {rng.randint(2, 6)} on a fair die?",
        f"Two fair coins are flipped; what is the probability of two heads?",
        f"Compute the mean of {a}, {b}, and {c}.",
        f"Find the median of {a}, {b}, {c}, and {_num(rng)}.",
        f"Convert {a} kilometers to meters.",
        f"Convert {a} degrees Celsius to Fahrenheit.",
        f"Prove that the sum of two even integers is even.",
        f"Prove that sqrt(2) is irrational.",
        f"Show that {a} + {b} = {b} + {a} using the commutative law.",
        f"What is the remainder when {a * b + c} is divided by {rng.randint(3, 12)}?",
        f"Factor x^2 + {a}x + {b}.",
        f"Find the slope of the line through ({a}, {b}) and ({c}, {_num(rng)}).",
        f"Evaluate the sum 1 + 2 + ... + {rng.randint(10, 100)}.",
    ]
    return rng.choice(templates)


def _coding(rng):
    n = _num(rng)
    templates = [
        "Write a Python function that reverses a list.",
        "Write a Python function that checks whether a string is a palindrome.",
        "Implement quicksort in JavaScript.",
        "Implement binary search in Rust.",
        "Explain how a hash map handles collisions.",
        "Explain the difference between a list and a tuple in Python.",
        f"Write a regex that matches {rng.choice(['dates', 'emails', 'hashtags', 'hex colors', 'phone numbers'])}.",
        f"What does this code print: print([x*x for x in range({rng.randint(3, 9)})])?",
        "Write a SQL query selecting the top 10 customers by revenue.",
        "Write a SQL query that joins orders and customers.",
        "Explain Big-O for merge sort.",
        "What is the time complexity of binary search?",
        "Implement a stack with push and pop in TypeScript.",
        "Write a function that removes duplicates from an array.",
        "Write a function that validates an email address.",
        "Explain how garbage collection works in Java.",
        "Implement memoized Fibonacci in Python.",
        "Write a unit test for a function that adds two numbers.",
        "Explain the difference between TCP and UDP.",
        "Write a shell command that counts lines in a file.",
        "Write a CSS rule that centers a div horizontally.",
        "Explain how promises work in JavaScript.",
        "Write a function that flattens a nested list.",
        "Explain the difference between a process and a thread.",
        "Write a Python decorator that logs function calls.",
        f"Implement a function that converts {rng.choice(['Celsius to Fahrenheit', 'binary to decimal', 'snake_case to camelCase'])}.",
        "Explain the difference between REST and GraphQL.",
        "Write a function that merges two sorted arrays.",
        "Write a JSON schema for an object with id and name.",
        "Explain how a Bloom filter works.",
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
        "Fix the TypeScript error in the checkout page and run the build.",
        "Update the API client in the repo to match the new schema.",
        "Run the integration tests and fix the timeout.",
        "Inspect the repository for unused dependencies and remove them.",
        "Add a regression test for the bug in src/parser.py.",
        "Run the formatter and commit the changes.",
        "Open the pull request, review the diff, and fix the failing check.",
        "Update the lockfile after adding a dependency.",
        "Find the memory leak in the test harness and patch it.",
        "Refactor the database layer across the repository.",
        "Run the benchmark and update the performance notes.",
        "Inspect the repo's CI configuration and fix the cache key.",
        "Add a feature flag in the source and run the tests.",
        "Edit the Dockerfile and verify the image builds.",
        "Use ripgrep to find all call sites and update them.",
        "Run the linter, fix the warnings, and rerun the tests.",
        "Patch the failing migration and run the test database.",
        "Update the changelog from the git log.",
        "Inspect the generated client and fix the type mismatch.",
        "Run the end-to-end tests and patch the selector.",
    ]
    return rng.choice(templates)


def _document(rng):
    doc = rng.choice(DOCS)
    templates = [
        f"According to the attached {doc}, what is the termination notice period?",
        f"Summarize the provided {doc}.",
        f"Answer from the supplied {doc}: what is the refund policy?",
        f"Using the {doc} below, extract the effective date.",
        f"What does the {doc} say about data retention?",
        f"According to the attached {doc}, which fields are required?",
        f"Read the provided {doc} and list the main risks.",
        f"From the attached {doc}, how do I reset the device?",
        f"Using the supplied {doc}, who approved the budget?",
        f"What is the warranty term in the attached {doc}?",
        f"Summarize section {rng.randint(2, 9)} of the {doc}.",
        f"Does the {doc} allow subcontracting?",
        f"According to the {doc}, what is the notice period for renewal?",
        f"Extract all dates mentioned in the {doc}.",
        f"What is the liability cap in the attached {doc}?",
        f"According to the {doc}, which jurisdiction governs disputes?",
        f"List the deliverables in the supplied {doc}.",
        f"What does the {doc} require for termination for cause?",
        f"Using the attached {doc}, what is the payment schedule?",
        f"Does the {doc} permit assignment to a third party?",
        f"Summarize the obligations in the {doc} in three bullets.",
        f"What is the confidentiality period in the {doc}?",
        f"According to the {doc}, what happens on late delivery?",
        f"Extract the parties named in the {doc}.",
        f"Using the {doc}, what is the support response time?",
        f"Does the {doc} include an audit right?",
        f"What does the {doc} say about intellectual property?",
        f"According to the {doc}, how are fees calculated?",
        f"List the exclusions in the {doc}.",
        f"Summarize the termination clauses in the {doc}.",
    ]
    return rng.choice(templates)


def _tools(rng):
    who = rng.choice(PEOPLE)
    city = rng.choice(CITIES)
    service = rng.choice(SERVICES)
    templates = [
        f"Send an email to {who} about the delay.",
        f"Book a meeting with {who} next Tuesday.",
        f"Search the web for the population of {city}.",
        "Create a calendar event for the launch review.",
        "Post a message to Slack announcing the maintenance window.",
        f"Call the weather API for tomorrow in {city}.",
        "Open a ticket in the issue tracker for the login bug.",
        "Add the invoice to the shared drive.",
        "Send the weekly report to the leadership channel.",
        "Schedule a reminder for the renewal date.",
        f"Email {who} the signed contract.",
        f"Check {who}'s calendar for an open slot on Friday.",
        f"Look up the latest exchange rate for USD to EUR.",
        f"Create a Jira ticket for the checkout regression.",
        f"Upload the deck to the shared drive and share the link.",
        f"Send a Slack DM to {who} with the incident summary.",
        f"Book a flight to {city} for next month.",
        f"Reserve a meeting room for the interview loop.",
        f"Post the release notes to the company blog.",
        f"Trigger the deployment pipeline for the staging environment.",
        f"Add {who} to the mailing list.",
        f"Fetch the current status from the payments API.",
        f"Create a recurring calendar event for the standup.",
        f"Send the onboarding checklist to the new hire.",
        f"Open a support ticket with the vendor.",
        f"Look up {who}'s profile in the CRM.",
        f"Schedule a follow-up call with {who}.",
        f"Update the CRM record with the new address.",
        f"Send a calendar invite for the design review.",
        f"Query the shipping API for the tracking status.",
    ]
    return rng.choice(templates)


def _general(rng):
    city = rng.choice(CITIES)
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
        "What is a good book to read on a plane?",
        "Tell me a story about a dragon.",
        "What are some tips for better sleep?",
        "Why is the sky blue?",
        "What is the capital of France?",
        "How do I make friends in a new city?",
        "What is a healthy breakfast idea?",
        "Give me a workout for beginners.",
        "What is the meaning of life?",
        "Tell me something interesting about {city}.",
        "What is a good hobby for rainy days?",
        "How do I improve my writing?",
        "What is the difference between a metaphor and a simile?",
        "Recommend a podcast about history.",
        "What should I name my band?",
        "How do I plan a weekend trip?",
        "What is a simple way to reduce stress?",
        "Tell me a riddle.",
        "What is the best way to learn a language?",
        "Give me a fun fact about space.",
    ]
    return rng.choice(templates)


GENS = {"math": _math, "coding": _coding, "coding_agent": _coding_agent,
        "document": _document, "tools": _tools, "general": _general}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=4800)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    per = max(1, args.n // len(LABELS))
    rows = []
    for lab in LABELS:
        gen = GENS[lab]
        seen = set()
        tries = 0
        while sum(1 for r in rows if r["expected"] == lab) < per and tries < per * 30:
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
