"""Intent experts v3: commerce / assistant / primary (template-disjoint).

- commerce : track_order, cancel_order, change_address, report_damage, billing_question
- assistant: set_alarm, play_music, weather, send_message, turn_off_lights
- primary  : cancel, change_address, other, refund, status
  (train can also include real banking77 train utterances mapped to these
   five labels; val never includes them)

Train and val use different template sets; no public JevBench state is copied.

    python -m benchmarks.gen_intent_corpus_v3 commerce train out.jsonl --n 600 --seed 20
    python -m benchmarks.gen_intent_corpus_v3 commerce val out.jsonl --n 200 --seed 21
"""
from __future__ import annotations

import argparse
import json
import random

PRIMARY_INSTR = ("Select the primary requested action. A mention without a "
                 "request does not establish intent.")
COMMERCE_INSTR = "Which intent does the user's message express?"
ASSISTANT_INSTR = "Which intent does the user's message express?"

SPECS = {
    "commerce": {
        "instructions": COMMERCE_INSTR,
        "criteria": {
            "billing_question": "Asks about a charge, invoice or payment",
            "cancel_order": "Wants to cancel an order",
            "change_address": "Wants to change the delivery address",
            "report_damage": "Received an item that is broken or damaged",
            "track_order": "Wants to know where an order is or when it arrives",
        },
        "labels": ["track_order", "cancel_order", "change_address",
                   "report_damage", "billing_question"],
    },
    "assistant": {
        "instructions": ASSISTANT_INSTR,
        "criteria": {
            "play_music": "Play a song, album, artist or playlist",
            "send_message": "Send a text message to someone",
            "set_alarm": "Set an alarm or wake-up time",
            "turn_off_lights": "Switch lights off",
            "weather": "Ask about the weather or forecast",
        },
        "labels": ["set_alarm", "play_music", "weather", "send_message",
                   "turn_off_lights"],
    },
    "primary": {
        "instructions": PRIMARY_INSTR,
        "criteria": {
            "cancel": "End an existing subscription",
            "change_address": "Modify a delivery address",
            "other": "None of these actions is requested",
            "refund": "Return money already charged",
            "status": "Learn delivery progress",
        },
        "labels": ["cancel", "refund", "status", "change_address", "other"],
    },
}

ADDRESSES = ["14 Pine Road", "88 Lake View", "5 King Street", "22 Harbor Lane",
             "77 Cedar Ave", "31 Maple Court", "9 River Way"]
ITEMS = ["mug", "lamp", "vase", "plate", "chair", "blender", "headphones"]
ARTISTS = ["Beyonce", "Coldplay", "Adele", "Muse", "Radiohead", "Rihanna",
           "The Weeknd", "Dua Lipa"]
GENRES = ["jazz", "rock", "classical", "lo-fi", "pop", "ambient"]
SONGS = ["Imagine", "Yellow", "Halo", "Rolling in the Deep", "Viva La Vida"]
CITIES = ["Madrid", "Oslo", "Lima", "Seoul", "Cairo", "Rome", "Toronto",
          "Sydney", "Nairobi"]
NAMES = ["Sam", "Maya", "Luis", "Priya", "Noah", "Elena", "Ken", "Grace"]
MESSAGES = ["I am running late", "I will call later", "the meeting moved to 3",
            "I arrived safely", "please wait for me", "dinner is at 8"]
ROOMS = ["kitchen", "basement", "hallway", "garage", "study", "porch"]
TIMES = ["6:15", "6:45", "7:10", "7:30", "8:00", "5:50"]


def _commerce(rng, split):
    lab = rng.choice(SPECS["commerce"]["labels"])
    order = rng.randint(1000, 9999)
    addr = rng.choice(ADDRESSES)
    item = rng.choice(ITEMS)
    if split == "train":
        t = {
            "track_order": [
                "Can you tell me where my order is?",
                "My package has not arrived yet; what is its status?",
                f"Please track shipment {order} for me.",
                "When should my delivery get here?",
                "Has my order shipped?",
            ],
            "cancel_order": [
                f"Cancel order {order}, please.",
                "I would like to cancel my purchase.",
                f"Stop shipment for order {order}.",
                "I changed my mind; cancel the order.",
            ],
            "change_address": [
                f"Please send order {order} to {addr} instead.",
                "Update the shipping address for my order.",
                "Can you change the delivery destination?",
                "Use my new address for the parcel.",
            ],
            "report_damage": [
                f"The {item} arrived cracked.",
                "My order came damaged.",
                f"The {item} was broken when I opened the box.",
                "The package arrived crushed.",
            ],
            "billing_question": [
                "Why is there an extra charge on my bill?",
                "I see two charges for one order.",
                "Can you explain the invoice amount?",
                "What is this payment on my statement?",
            ],
        }
    else:
        t = {
            "track_order": [
                "What happened to my delivery?",
                f"Give me the tracking status for order {order}.",
                "Is my package on the way?",
                "When can I expect the parcel?",
            ],
            "cancel_order": [
                f"Can you call off order {order}?",
                "I don't want the order anymore; cancel it.",
                f"Please abort shipment {order}.",
            ],
            "change_address": [
                f"The delivery should go to {addr}, not the old place.",
                f"Change where order {order} is being sent.",
                f"Please switch the shipping address to {addr}.",
            ],
            "report_damage": [
                f"The {item} is shattered; it arrived that way.",
                "My delivery was damaged in transit.",
                f"I found the {item} broken inside the package.",
            ],
            "billing_question": [
                "Why did my invoice go up?",
                "There is a charge I do not recognize.",
                f"Can you check the billing total for order {order}?",
            ],
        }
    return rng.choice(t[lab]), lab


def _assistant(rng, split):
    lab = rng.choice(SPECS["assistant"]["labels"])
    time = rng.choice(TIMES)
    artist = rng.choice(ARTISTS)
    genre = rng.choice(GENRES)
    song = rng.choice(SONGS)
    city = rng.choice(CITIES)
    name = rng.choice(NAMES)
    msg = rng.choice(MESSAGES)
    room = rng.choice(ROOMS)
    if split == "train":
        t = {
            "set_alarm": [
                f"Wake me at {time}.",
                f"Set an alarm for {time}.",
                f"Alarm for {time}, please.",
                f"Can you wake me at {time}?",
            ],
            "play_music": [
                f"Put on {genre} music.",
                f"Play the song {song}.",
                f"I want to hear {artist}.",
                f"Start a playlist of {genre}.",
            ],
            "weather": [
                f"What is the weather in {city}?",
                f"Do I need an umbrella in {city}?",
                f"Give me the forecast for {city}.",
                f"How hot is it in {city} today?",
            ],
            "send_message": [
                f"Text {name} that {msg}.",
                f"Send {name} a message: {msg}.",
                f"Message {name} to say {msg}.",
                f"Can you text {name}?",
            ],
            "turn_off_lights": [
                f"Turn off the lights in the {room}.",
                f"Switch off the {room} lights.",
                f"Lights off in the {room}, please.",
                f"Kill the lights in the {room}.",
            ],
        }
    else:
        t = {
            "set_alarm": [
                f"I need to get up at {time}.",
                f"Put an alarm at {time}.",
                f"Set my wake-up time to {time}.",
            ],
            "play_music": [
                f"Music please: {artist}.",
                f"Can you play {song}?",
                f"Put {artist} on the speaker.",
            ],
            "weather": [
                f"Is it going to snow in {city}?",
                f"Weather report for {city}, please.",
                f"Should I wear a coat in {city} tomorrow?",
            ],
            "send_message": [
                f"Let {name} know by text that {msg}.",
                f"Send a text to {name} saying {msg}.",
                f"Text {name}: {msg}.",
            ],
            "turn_off_lights": [
                f"Please switch the {room} lights off.",
                f"Turn the {room} lights off.",
                f"Lights in the {room} should be off.",
            ],
        }
    return rng.choice(t[lab]), lab


def _primary_synth(rng, split):
    lab = rng.choice(SPECS["primary"]["labels"])
    if split == "train":
        t = {
            "cancel": [
                "Please end my subscription.",
                "Stop my plan after this billing cycle.",
                "I want to close my membership.",
                "Do not renew my account.",
                "Cancel my service.",
                "Don't refund anything; just cancel my membership.",
                "I don't need the plan; cancel it.",
            ],
            "refund": [
                "Please return my money for the duplicate charge.",
                "I need a refund for the last payment.",
                "Reverse the extra charge.",
                "Refund the annual fee.",
                "I was billed twice; return the second payment.",
                "Don't cancel my plan; just refund the duplicate charge.",
                "Keep my subscription; I only want the second charge returned.",
            ],
            "status": [
                "Where is my package?",
                "What is the delivery progress?",
                "Track my parcel.",
                "When will my order arrive?",
                "Has the shipment left the warehouse?",
                "Don't change the address; where is my parcel?",
                "I am not cancelling; has my order shipped?",
            ],
            "change_address": [
                "Please update my shipping address.",
                "Send the order to my new office.",
                "Change the delivery address before dispatch.",
                "Redirect the parcel to the new place.",
                "Don't cancel the order; change the shipping address.",
                "I don't want a refund; send it to my new address.",
            ],
            "other": [
                "What are your support hours?",
                "Tell me about the premium plan.",
                "Do you offer gift cards?",
                "How do I reset my password?",
                "What payment methods do you accept?",
                "Is there a student discount?",
            ],
        }
    else:
        t = {
            "cancel": [
                "Terminate my membership at renewal.",
                "I no longer want the service; end it.",
                "Please stop my subscription.",
                "No refund requested; just end my membership.",
            ],
            "refund": [
                "Return the money I was charged.",
                "I want the duplicate payment reversed.",
                "Send back the fee I paid.",
                "Keep the plan active; refund the duplicate payment.",
            ],
            "status": [
                "Tell me where the parcel is.",
                "What is the shipment progress?",
                "When is my delivery due?",
                "Don't modify the address; tell me where the parcel is.",
            ],
            "change_address": [
                "Ship it to my new address.",
                "I moved; update the delivery destination.",
                "Use a different address for the order.",
                "Don't cancel; ship the order to my office.",
            ],
            "other": [
                "Thanks, that answers my question.",
                "What is included in the basic plan?",
                "How do I contact support?",
                "Is there a mobile app?",
            ],
        }
    return rng.choice(t[lab]), lab


# Real banking77 train utterances mapped conservatively to the primary labels.
REAL_MAP = {
    "cancel": {"cancel_transfer", "terminate_account"},
    "refund": {"request_refund", "Refund_not_showing_up"},
    "status": {"card_arrival", "card_delivery_estimate", "order_physical_card",
               "pending_card_payment", "pending_transfer", "transfer_timing",
               "receiving_money", "pending_top_up"},
    "change_address": set(),
    "other": {"exchange_rate", "fiat_currency_support",
              "supported_cards_and_currencies", "top_up_limits", "age_limit",
              "country_support", "visa_or_mastercard", "why_verify_identity",
              "atm_support", "card_about_to_expire", "apple_pay_or_google_pay",
              "card_acceptance"},
}


def _real_primary(max_per_label: int, seed: int):
    from benchmarks.real_data_bench import load_banking77
    train, _test, cats = load_banking77()
    label_of = {}
    for lab, cs in REAL_MAP.items():
        for c in cs:
            label_of[c] = lab
    rng = random.Random(seed)
    rng.shuffle(train)
    counts = {lab: 0 for lab in SPECS["primary"]["labels"]}
    out = []
    for text, idx in train:
        lab = label_of.get(cats[idx])
        if lab is None or counts[lab] >= max_per_label:
            continue
        counts[lab] += 1
        out.append({"family": "intent", "state": text,
                    "instructions": PRIMARY_INSTR,
                    "criteria": dict(SPECS["primary"]["criteria"]),
                    "labels": list(SPECS["primary"]["labels"]),
                    "expected": lab, "source": "banking77"})
    return out


GENS = {"commerce": _commerce, "assistant": _assistant,
        "primary": _primary_synth}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=list(SPECS))
    ap.add_argument("split", choices=("train", "val"))
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--real-per-label", type=int, default=0,
                    help="primary/train only: add real banking77 rows")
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
        rows.append({"family": "intent", "state": state,
                     "instructions": spec["instructions"],
                     "criteria": dict(spec["criteria"]),
                     "labels": list(spec["labels"]), "expected": exp})
    if args.group == "primary" and args.split == "train" and args.real_per_label > 0:
        real = _real_primary(args.real_per_label, args.seed + 100)
        for r in real:
            if r["state"] not in seen:
                seen.add(r["state"])
                rows.append(r)
    rng.shuffle(rows)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}: {len(rows)} items ({args.group}/{args.split})")


if __name__ == "__main__":
    main()
