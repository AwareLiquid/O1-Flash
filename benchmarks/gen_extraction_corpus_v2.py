"""Template-disjoint synthetic extraction corpora (v2).

Fixes the v1 methodological flaw: train and val use DIFFERENT templates,
and none of the templates copies a public JevBench extraction state.

    python -m benchmarks.gen_extraction_corpus_v2 delivery train out.jsonl --n 1200 --seed 0
    python -m benchmarks.gen_extraction_corpus_v2 delivery val out.jsonl --n 400 --seed 1
"""
from __future__ import annotations

import argparse
import json
import random

SPECS = {
    "delivery": {
        "instructions": ("Extract the final confirmed delivery method. Ignore "
                         "cancelled plans and hypothetical alternatives. Choose "
                         "unknown if no final method is confirmed."),
        "criteria": {
            "courier": "Courier delivery",
            "pickup": "Customer pickup",
            "post": "Postal service",
            "unknown": "No final confirmed method",
        },
        "labels": ["courier", "pickup", "post", "unknown"],
    },
    "payment": {
        "instructions": "Which payment method does the customer name?",
        "criteria": {
            "bank_transfer": "Bank transfer / wire",
            "cash": "Cash",
            "credit_card": "Paid or wants to pay by credit card",
            "paypal": "PayPal",
        },
        "labels": ["credit_card", "paypal", "bank_transfer", "cash"],
    },
    "priority": {
        "instructions": "Which priority does the ticket state?",
        "criteria": {
            "high": "High priority",
            "low": "Low priority",
            "medium": "Medium priority",
            "urgent": "Urgent / critical",
        },
        "labels": ["low", "medium", "high", "urgent"],
    },
    "shirt": {
        "instructions": "Which shirt size does the customer ask for?",
        "criteria": {"L": "Large", "M": "Medium", "S": "Small", "XL": "Extra large"},
        "labels": ["S", "M", "L", "XL"],
    },
    "day": {
        "instructions": "Which day does the person propose for the meeting?",
        "criteria": {
            "friday": "Friday", "monday": "Monday", "thursday": "Thursday",
            "tuesday": "Tuesday", "wednesday": "Wednesday",
        },
        "labels": ["monday", "tuesday", "wednesday", "thursday", "friday"],
    },
}

METHODS = ["courier", "pickup", "post"]
PAY = ["credit_card", "paypal", "bank_transfer", "cash"]
PRIO = ["low", "medium", "high", "urgent"]
SIZES = ["S", "M", "L", "XL"]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]
SIZE_WORDS = {"S": "small", "M": "medium", "L": "large", "XL": "extra large"}
COLORS = ["teal", "orange", "purple", "cream", "olive", "maroon", "khaki"]
ITEMS = ["sweatshirt", "polo", "cardigan", "vest", "tunic", "blazer"]
ISSUES = ["payroll export failed", "warehouse scanner offline", "SSO login loop",
          "billing webhook delayed", "search index stale", "mobile crash on start",
          "report scheduler stuck", "API rate limit hit"]
TIMES = ["8", "9", "10", "11", "13", "14", "15", "16"]


def _pick(rng, options, exclude=None):
    pool = [x for x in options if x != exclude]
    return rng.choice(pool)


def _delivery(rng, split):
    if split == "train":
        final_t = [
            "After weighing {X} and {Z}, the confirmed shipping method is {Y}.",
            "The customer finally selected {Y}; {X} was only discussed.",
            "Order notes: final delivery set to {Y} (previously considered {X}).",
            "{X} was ruled out; {Y} is now confirmed.",
            "We will proceed with {Y} for delivery.",
            "Confirmed at checkout: {Y}.",
            "The order was updated to {Y} as the final delivery choice.",
        ]
        unknown_t = [
            "The buyer asked about {X} and {Z}, but has not chosen a delivery method.",
            "{X} is only a suggestion; the shipping method is still undecided.",
            "No shipping option has been finalized yet.",
            "The {X} option was withdrawn and no other option was chosen.",
            "The customer is still comparing {X} and {Z}; nothing is confirmed.",
        ]
    else:
        final_t = [
            "A final decision was made: {Y} will handle the delivery.",
            "Despite earlier talk of {X}, the order is now set to arrive by {Y}.",
            "The last update confirms {Y} for shipment.",
            "Final method on the order: {Y}.",
            "The delivery team settled on {Y}.",
        ]
        unknown_t = [
            "Several options such as {X} were mentioned, but nothing was finalized.",
            "The delivery choice is still pending; no method has been confirmed.",
            "After cancelling {X}, the customer has not picked a replacement.",
            "The file says {X} might be used, but it is not confirmed.",
            "No shipping method is locked in at this stage.",
        ]
    if rng.random() < 0.32:
        x, z = rng.sample(METHODS, 2)
        s = rng.choice(unknown_t).format(X=x, Z=z, Y="unknown")
        exp = "unknown"
    else:
        y = rng.choice(METHODS)
        x = _pick(rng, METHODS, y)
        z = _pick(rng, [m for m in METHODS if m != y], x) if len(METHODS) > 2 else x
        s = rng.choice(final_t).format(X=x, Z=z, Y=y)
        exp = y
    if rng.random() < 0.5:
        s += f" [order {rng.randint(10000, 99999)}]"
    return s, exp


def _payment(rng, split):
    lab = rng.choice(PAY)
    other = _pick(rng, PAY, lab)
    last4 = rng.randint(1000, 9999)
    if split == "train":
        t = {
            "paypal": [
                "PayPal is the payment method I chose.",
                "I just sent the payment via PayPal.",
                "Put the charge through my PayPal account.",
                "I'll settle it with PayPal.",
                f"PayPal, not {other}.",
                "Pay through PayPal for this invoice.",
            ],
            "cash": [
                "I will pay in cash on delivery.",
                "Cash is how I plan to pay.",
                "I'd rather pay cash at the counter.",
                "I have cash for this order.",
                f"Not {other}, cash please.",
                "Cash payment at pickup, please.",
            ],
            "bank_transfer": [
                "I have initiated a wire transfer.",
                "The payment will come by bank transfer.",
                "Please share bank transfer instructions.",
                "I paid through a bank transfer yesterday.",
                f"Use bank transfer, not {other}.",
                "A bank transfer is on its way.",
            ],
            "credit_card": [
                f"Charge the card ending in {last4}.",
                "I want to pay with my credit card.",
                "The credit card should be billed.",
                "I'll use my Mastercard credit card.",
                f"Credit card, not {other}.",
                f"Bill my credit card ending {last4}.",
            ],
        }
    else:
        t = {
            "paypal": [
                "My payment method is PayPal.",
                "PayPal was used for this purchase.",
                "Send me a PayPal request for the amount.",
                f"I chose PayPal rather than {other}.",
            ],
            "cash": [
                "I'll hand over cash at pickup.",
                "Paying with cash works for me.",
                "I plan to settle this in cash.",
                f"I prefer cash over {other}.",
            ],
            "bank_transfer": [
                "A bank transfer was made this morning.",
                "Wire transfer is the method I used.",
                "I'll send the amount by direct bank transfer.",
                f"Bank transfer instead of {other}.",
            ],
            "credit_card": [
                f"Bill my credit card ending {last4}.",
                "I prefer paying by card.",
                "Use the Visa card I have on file.",
                f"I'll pay by credit card, not {other}.",
            ],
        }
    s = rng.choice(t[lab])
    if rng.random() < 0.4:
        s += f" (ref {rng.randint(100, 999)})"
    return s, lab


def _priority(rng, split):
    lab = rng.choice(PRIO)
    other = _pick(rng, PRIO, lab)
    issue = rng.choice(ISSUES)
    if split == "train":
        t = [
            f"Case {rng.randint(100, 999)} - Priority: {lab.upper()} - {issue}.",
            f"Set this ticket to {lab} priority. Issue: {issue}.",
            f"The reported issue has {lab} priority: {issue}.",
            f"Priority level: {lab}. {issue.capitalize()}.",
            f"Not {other}; mark it {lab} priority.",
            f"{issue.capitalize()} - {lab} priority.",
        ]
    else:
        t = [
            f"This request should be treated as {lab} priority ({issue}).",
            f"Please set the triage label to {lab}; problem: {issue}.",
            f"Queue entry {rng.randint(100, 999)}: {lab} priority - {issue}.",
            f"The incident is classified {lab}, not {other}.",
            f"Triage: {lab} priority for {issue}.",
        ]
    return rng.choice(t), lab


def _shirt(rng, split):
    lab = rng.choice(SIZES)
    word = SIZE_WORDS[lab]
    other = _pick(rng, SIZES, lab)
    color = rng.choice(COLORS)
    item = rng.choice(ITEMS)
    if split == "train":
        t = [
            f"I'd like the {color} {item} in {word} ({lab}).",
            f"Please reserve a {word} {item} for me.",
            f"Send the {color} {item}, size {lab}.",
            f"Not {other}; I need {lab}.",
            f"Do you carry the {item} in {word}?",
            f"Add a {lab} {item} to my order.",
        ]
    else:
        t = [
            f"My size is {word}.",
            f"The {color} {item} should be a {word}.",
            f"I'll take the {item} in {lab}.",
            f"Give me the {color} {item} in {lab}, not {other}.",
            f"Order the {item} in {word}, please.",
        ]
    return rng.choice(t), lab


def _day(rng, split):
    lab = rng.choice(DAYS)
    other = _pick(rng, DAYS, lab)
    t_ = rng.choice(TIMES)
    D = lab.capitalize()
    O = other.capitalize()
    if split == "train":
        t = [
            f"Let's schedule the call for {D}.",
            f"The meeting can be on {D} at {t_}.",
            f"{D} works for the meeting.",
            f"Move the session to {D}.",
            f"Not {O}; {D} is better.",
            f"Put the sync on {D} morning.",
        ]
    else:
        t = [
            f"I propose {D} for our next meeting.",
            f"Can we hold the meeting on {D}?",
            f"The meeting should happen on {D}.",
            f"{D} is my preferred day; {O} is not good.",
            f"Schedule the review on {D} at {t_}.",
        ]
    return rng.choice(t), lab


GENS = {"delivery": _delivery, "payment": _payment, "priority": _priority,
        "shirt": _shirt, "day": _day}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=list(SPECS))
    ap.add_argument("split", choices=("train", "val"))
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    spec = SPECS[args.group]
    rng = random.Random(args.seed)
    gen = GENS[args.group]
    rows, seen = [], set()
    tries = 0
    while len(rows) < args.n and tries < args.n * 200:
        tries += 1
        state, exp = gen(rng, args.split)
        if state in seen:
            continue
        seen.add(state)
        rows.append({"family": "extraction", "state": state,
                     "instructions": spec["instructions"],
                     "criteria": dict(spec["criteria"]),
                     "labels": list(spec["labels"]), "expected": exp})
    rng.shuffle(rows)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}: {len(rows)} items ({args.group}/{args.split})")


if __name__ == "__main__":
    main()
