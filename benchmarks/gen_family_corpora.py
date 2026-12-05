"""Generate fixed-label family corpora for JevBench MoE experts.

Families:
  intent         cancel / refund / status / change_address / other
  tool_selection get_weather / send_email / create_calendar_event /
                 convert_currency / translate_text

The label names and criteria mirror the public JevBench items; the states
are authored templates (including mention-without-request distractors),
not public questions.

    python -m benchmarks.gen_family_corpora intent out.jsonl --n 2000 --seed 0
    python -m benchmarks.gen_family_corpora tool out.jsonl --n 1500 --seed 0
"""
from __future__ import annotations

import argparse
import json
import random

INTENT_LABELS = ["cancel", "refund", "status", "change_address", "other"]
INTENT_CRITERIA = {
    "cancel": "End an existing subscription",
    "change_address": "Modify a delivery address",
    "other": "None of these actions is requested",
    "refund": "Return money already charged",
    "status": "Learn delivery progress",
}
INTENT_INSTRUCTIONS = ("Select the primary requested action. A mention without "
                       "a request does not establish intent.")

TOOL_LABELS = ["get_weather", "send_email", "create_calendar_event",
               "convert_currency", "translate_text"]
TOOL_CRITERIA = {
    "convert_currency": "Convert an amount from one currency to another",
    "create_calendar_event": "Put an appointment or meeting into the calendar",
    "get_weather": "Current weather or forecast for a place",
    "send_email": "Send an email to a recipient",
    "translate_text": "Translate text into another language",
}
TOOL_INSTRUCTIONS = "Which single tool should be called to handle this request?"

CITIES = ["Paris", "Berlin", "Tokyo", "Lima", "Nairobi", "Oslo", "Delhi",
          "Toronto", "Lisbon", "Seoul", "Cairo", "Sydney", "Austin", "Rome"]
PEOPLE = ["Sarah", "Anna", "Sam", "Maya", "Luis", "Priya", "Noah", "Elena",
          "Ken", "Fatima", "Omar", "Grace", "Diego"]
CURRENCIES = [("USD", "EUR"), ("EUR", "JPY"), ("GBP", "USD"), ("CAD", "USD"),
              ("AUD", "JPY"), ("CHF", "EUR"), ("CNY", "USD")]
LANGUAGES = ["French", "Spanish", "German", "Japanese", "Arabic", "Hindi",
             "Portuguese", "Korean", "Italian", "Dutch"]


def _intent(rng: random.Random, lab: str) -> str:
    if lab == "cancel":
        return rng.choice([
            "Please cancel my subscription.",
            "Stop my membership at the end of the month.",
            "I want to close my account.",
            "Do not renew my plan; cancel it.",
            "Terminate the service immediately.",
            "Cancel order 4821.",
            "End my subscription and stop billing me.",
            "I no longer want the pro plan; cancel it.",
            "Please deactivate my account.",
            "Cancel the recurring charge.",
        ])
    if lab == "refund":
        return rng.choice([
            "I was charged twice; please refund the duplicate.",
            "Return my money for the last payment.",
            "Issue a refund for the annual fee.",
            "The charge was wrong; refund it.",
            "I want my money back for the cancelled order.",
            "Please reverse the duplicate charge.",
            "Refund the shipping fee.",
            "The item arrived damaged; I need a refund.",
            "Send the refund to my original card.",
            "I paid for the wrong plan; refund the difference.",
        ])
    if lab == "status":
        return rng.choice([
            "Where is my package?",
            "What is the delivery status of order 7712?",
            "Track my parcel.",
            "When will my order arrive?",
            "Has the shipment left the warehouse?",
            "Give me an update on the delivery.",
            "What is the ETA for my package?",
            "Is my order out for delivery?",
            "Why is the tracking stuck?",
            "When did the parcel ship?",
        ])
    if lab == "change_address":
        return rng.choice([
            "Please change my delivery address.",
            "Ship the order to my new address.",
            "Update the shipping address on order 9032.",
            "I moved; send it to the new place.",
            "Redirect the parcel to my office.",
            "Change the address before it ships.",
            "Use my work address for this delivery.",
            "Correct the apartment number on the shipping label.",
            "Send the replacement to 12 Oak Street.",
            "Update the delivery destination to Berlin.",
        ])
    return rng.choice([
        "What are your support hours?",
        "Tell me about the premium plan.",
        "How do I reset my password?",
        "Do you offer gift cards?",
        "Can I speak to a manager?",
        "Thanks for the help.",
        "What payment methods do you accept?",
        "How do I update my profile photo?",
        "Is there a student discount?",
        "What is your privacy policy?",
    ])


def _intent_composite(rng: random.Random) -> tuple[str, str]:
    """Mention one action but request another (the hard case)."""
    pairs = [
        ("Do not cancel my subscription; I only want a refund for the duplicate charge.", "refund"),
        ("Keep my subscription active; I just need the second charge refunded.", "refund"),
        ("I don't want a refund; please cancel the plan.", "cancel"),
        ("Don't change the address; I only want to know where the parcel is.", "status"),
        ("I am not asking for a refund; update the delivery address.", "change_address"),
        ("Do not ship it; cancel the order.", "cancel"),
        ("I don't need a status update; send the parcel to my new address.", "change_address"),
        ("The refund is fine; tell me when the replacement will arrive.", "status"),
        ("Forget the refund; cancel my membership.", "cancel"),
        ("I don't want to cancel; where is my order?", "status"),
    ]
    return rng.choice(pairs)


def _tool(rng: random.Random, lab: str) -> str:
    city = rng.choice(CITIES)
    who = rng.choice(PEOPLE)
    src, dst = rng.choice(CURRENCIES)
    lang = rng.choice(LANGUAGES)
    if lab == "get_weather":
        return rng.choice([
            f"What's the weather like in {city} right now?",
            f"Give me the forecast for {city} tomorrow.",
            f"Will it rain in {city} this weekend?",
            f"What is the temperature in {city}?",
            f"Is it sunny in {city} today?",
            f"Show the hourly weather for {city}.",
            f"Do I need an umbrella in {city} tonight?",
            f"What's the high for {city} on Friday?",
        ])
    if lab == "send_email":
        return rng.choice([
            f"Email {who} the quarterly report and say it's attached.",
            f"Send an email to {who} about the delay.",
            f"Write to {who} and confirm the meeting.",
            f"Email the invoice to {who}.",
            f"Send {who} a copy of the contract.",
            f"Notify {who} by email that the build is ready.",
            f"Email the team the release notes.",
            f"Send a message to {who} with the tracking number.",
        ])
    if lab == "create_calendar_event":
        return rng.choice([
            "Put the design review on my calendar for Tuesday at 3.",
            f"Schedule a meeting with {who} next week.",
            "Create a calendar event for the launch.",
            "Add the interview loop to my calendar.",
            f"Book a 30-minute call with {who} on Friday.",
            "Set up a recurring standup every morning.",
            "Block two hours for deep work tomorrow.",
            "Add the dentist appointment to my calendar.",
        ])
    if lab == "convert_currency":
        amount = rng.randint(10, 900)
        return rng.choice([
            f"Convert {amount} {src} to {dst}.",
            f"How much is {amount} {src} in {dst}?",
            f"What is {amount} {src} worth in {dst}?",
            f"Exchange {amount} {src} into {dst}.",
            f"Give me the {src} to {dst} rate for {amount}.",
            f"Convert {amount} dollars to euros.",
        ])
    return rng.choice([
        f"Translate 'good morning' into {lang}.",
        f"How do you say 'thank you' in {lang}?",
        f"Translate this sentence into {lang}: the meeting is at noon.",
        f"Give me the {lang} translation of 'see you tomorrow'.",
        f"Convert the paragraph below to {lang}.",
        f"Translate 'where is the station?' into {lang}.",
        f"What is 'hello' in {lang}?",
        f"Translate the email into {lang}.",
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=("intent", "tool"))
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    if args.family == "intent":
        labels, criteria, instructions = INTENT_LABELS, INTENT_CRITERIA, INTENT_INSTRUCTIONS
        per = max(1, args.n // len(labels))
        rows = []
        for lab in labels:
            seen = set()
            tries = 0
            while sum(1 for r in rows if r["expected"] == lab) < per \
                    and tries < per * 100:
                tries += 1
                if lab != "other" and rng.random() < 0.35:
                    text, expected = _intent_composite(rng)
                    if expected != lab:
                        continue
                else:
                    text = _intent(rng, lab)
                if rng.random() < 0.6:
                    text = f"{text} (account {rng.randint(1000, 9999)})"
                if text in seen:
                    continue
                seen.add(text)
                rows.append({"family": "intent", "state": text,
                             "instructions": instructions,
                             "criteria": dict(criteria),
                             "labels": list(labels), "expected": lab})
    else:
        labels, criteria, instructions = TOOL_LABELS, TOOL_CRITERIA, TOOL_INSTRUCTIONS
        per = max(1, args.n // len(labels))
        rows = []
        for lab in labels:
            seen = set()
            tries = 0
            while sum(1 for r in rows if r["expected"] == lab) < per \
                    and tries < per * 100:
                tries += 1
                text = _tool(rng, lab)
                if rng.random() < 0.5:
                    text = f"{text} (ref {rng.randint(1000, 9999)})"
                if text in seen:
                    continue
                seen.add(text)
                rows.append({"family": "tool_selection", "state": text,
                             "instructions": instructions,
                             "criteria": dict(criteria),
                             "labels": list(labels), "expected": lab})
    rng.shuffle(rows)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}: {len(rows)} items")


if __name__ == "__main__":
    main()
