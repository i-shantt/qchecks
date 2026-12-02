"""Item pool for Q3 (JSON-schema adherence).

The prompt never describes the output format: the schema travels only in `response_format`, the
way buyers use structured outputs. A server that ignores `response_format` is then visible.
"""
from __future__ import annotations

import random

_PEOPLE = [("Amara Okafor", "Lagos"), ("Tomás Rivera", "Seville"), ("Mei Lin", "Taipei"), ("Johan Berg", "Malmö"),
           ("Priya Nair", "Kochi"), ("Lucas Moreau", "Lyon"), ("Hana Sato", "Sapporo"), ("Ivan Petrov", "Kazan")]
_JOBS = ["nurse", "architect", "welder", "teacher", "pilot", "chef", "librarian", "electrician"]
_ITEMS = [("notebook", 3.5), ("stapler", 12.0), ("desk lamp", 39.9), ("monitor arm", 64.0), ("ink cartridge", 21.25),
          ("whiteboard", 88.0), ("cable ties", 4.75)]
_CATS = ["concert", "conference", "workshop", "sports", "festival"]

PERSON_SCHEMA = {"type": "object", "properties": {
    "name": {"type": "string"}, "age": {"type": "integer", "minimum": 0, "maximum": 130},
    "city": {"type": "string"}, "occupation": {"type": "string"}, "is_remote": {"type": "boolean"}},
    "required": ["name", "age", "city", "occupation", "is_remote"], "additionalProperties": False}

INVOICE_SCHEMA = {"type": "object", "properties": {
    "invoice_number": {"type": "string"},
    "items": {"type": "array", "minItems": 1, "items": {"type": "object", "properties": {
        "description": {"type": "string"}, "quantity": {"type": "integer", "minimum": 1},
        "unit_price": {"type": "number"}}, "required": ["description", "quantity", "unit_price"],
        "additionalProperties": False}},
    "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]}},
    "required": ["invoice_number", "items", "currency"], "additionalProperties": False}

EVENT_SCHEMA = {"type": "object", "properties": {
    "event_name": {"type": "string"}, "category": {"type": "string", "enum": _CATS},
    "venue": {"type": "object", "properties": {"name": {"type": "string"}, "city": {"type": "string"}},
              "required": ["name", "city"], "additionalProperties": False},
    "ticket_price": {"type": "number"}, "sold_out": {"type": "boolean"}},
    "required": ["event_name", "category", "venue", "ticket_price", "sold_out"], "additionalProperties": False}


def _item(i: int, rng: random.Random) -> dict:
    kind = i % 3
    if kind == 0:
        (name, city), job = rng.choice(_PEOPLE), rng.choice(_JOBS)
        age, remote = rng.randint(22, 67), rng.choice([True, False])
        text = (f"{name} is a {age}-year-old {job} based in {city}. "
                + ("They work fully remotely." if remote else "They work on-site every day."))
        gold = {"name": name, "age": age, "city": city, "occupation": job, "is_remote": remote}
        return {"id": f"q3-{i:03d}", "text": text, "schema_name": "person", "schema": PERSON_SCHEMA, "gold": gold}
    if kind == 1:
        num = f"INV-{rng.randint(1000, 9999)}"
        cur = rng.choice(["USD", "EUR", "GBP"])
        picks = rng.sample(_ITEMS, 2)
        qty = [rng.randint(1, 9), rng.randint(1, 9)]
        sym = {"USD": "$", "EUR": "€", "GBP": "£"}[cur]
        text = (f"Invoice {num}: {qty[0]} x {picks[0][0]} at {sym}{picks[0][1]:.2f} each, and "
                f"{qty[1]} x {picks[1][0]} at {sym}{picks[1][1]:.2f} each. All amounts in {cur}.")
        gold = {"invoice_number": num, "currency": cur, "items": [
            {"description": picks[k][0], "quantity": qty[k], "unit_price": picks[k][1]} for k in range(2)]}
        return {"id": f"q3-{i:03d}", "text": text, "schema_name": "invoice", "schema": INVOICE_SCHEMA, "gold": gold}
    cat = rng.choice(_CATS)
    ev = rng.choice(["Northern Lights", "Harbor Sounds", "Data Days", "Clay & Kiln", "River Run", "Summer Lanterns"])
    venue, vcity = rng.choice([("Grand Hall", "Porto"), ("Riverside Arena", "Leeds"), ("The Foundry", "Austin"),
                               ("Pavilion 3", "Ghent")])
    price = rng.choice([15, 29.5, 45, 120, 8.75])
    sold = rng.choice([True, False])
    text = (f"The {cat} '{ev}' takes place at {venue} in {vcity}. Tickets cost {price} and the event is "
            + ("completely sold out." if sold else "still selling tickets."))
    gold = {"event_name": ev, "category": cat, "venue": {"name": venue, "city": vcity}, "ticket_price": price,
            "sold_out": sold}
    return {"id": f"q3-{i:03d}", "text": text, "schema_name": "event", "schema": EVENT_SCHEMA, "gold": gold}


def q3_pool(n: int = 36) -> list[dict]:
    rng = random.Random(33)
    return [_item(i, rng) for i in range(n)]


def _eq(a, b) -> bool:
    if isinstance(b, bool) or isinstance(a, bool):
        return a is b or a == b and type(a) is type(b)
    if isinstance(b, (int, float)) and isinstance(a, (int, float)):
        return abs(float(a) - float(b)) < 1e-6
    if isinstance(b, str) and isinstance(a, str):
        # the gold value must appear in the extracted string ("7 x ink cartridge" counts for "ink cartridge")
        return " ".join(b.lower().split()) in " ".join(a.lower().split())
    if isinstance(b, dict) and isinstance(a, dict):
        return all(k in a and _eq(a[k], v) for k, v in b.items())
    if isinstance(b, list) and isinstance(a, list):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    return False


def fields_correct(got, gold: dict) -> bool:
    """All gold fields present with the right values (strings compared case- and space-insensitively)."""
    return isinstance(got, dict) and _eq(got, gold)
