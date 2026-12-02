"""Item pools for Q1 (tool calls) and Q2 (tool results in a multi-turn conversation).

Pools are generated from a fixed seed, so every item has a stable id and the reference cache can
be keyed by it. Every expected argument value appears literally in the user's request.
"""
from __future__ import annotations

import json
import random

TOOLS = [
    {"name": "get_weather", "description": "Get the current weather for a city.",
     "parameters": {"type": "object", "properties": {
         "city": {"type": "string", "description": "City name"},
         "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
         "required": ["city", "unit"], "additionalProperties": False}},
    {"name": "convert_currency", "description": "Convert an amount of money between two currencies.",
     "parameters": {"type": "object", "properties": {
         "amount": {"type": "number"},
         "from_currency": {"type": "string", "description": "ISO 4217 code, e.g. USD"},
         "to_currency": {"type": "string", "description": "ISO 4217 code, e.g. EUR"}},
         "required": ["amount", "from_currency", "to_currency"], "additionalProperties": False}},
    {"name": "create_event", "description": "Create a calendar event.",
     "parameters": {"type": "object", "properties": {
         "title": {"type": "string"},
         "date": {"type": "string", "description": "YYYY-MM-DD"},
         "start_time": {"type": "string", "description": "24-hour HH:MM"},
         "duration_minutes": {"type": "integer", "minimum": 1}},
         "required": ["title", "date", "start_time", "duration_minutes"], "additionalProperties": False}},
    {"name": "search_products", "description": "Search the product catalog.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string"},
         "category": {"type": "string", "enum": ["electronics", "books", "garden", "kitchen", "toys"]},
         "max_price": {"type": "number"},
         "in_stock_only": {"type": "boolean"}},
         "required": ["query", "category", "max_price", "in_stock_only"], "additionalProperties": False}},
    {"name": "set_thermostat", "description": "Set a room's thermostat.",
     "parameters": {"type": "object", "properties": {
         "room": {"type": "string", "enum": ["kitchen", "bedroom", "office", "living_room"]},
         "temperature_c": {"type": "number"},
         "mode": {"type": "string", "enum": ["heat", "cool", "auto"]}},
         "required": ["room", "temperature_c", "mode"], "additionalProperties": False}},
    {"name": "get_order_status", "description": "Look up the status of an order.",
     "parameters": {"type": "object", "properties": {
         "order_id": {"type": "string"}},
         "required": ["order_id"], "additionalProperties": False}},
]
TOOL_BY_NAME = {t["name"]: t for t in TOOLS}

_CITIES = ["Lisbon", "Nairobi", "Osaka", "Calgary", "Valparaiso", "Tbilisi", "Hobart", "Reykjavik", "Accra", "Kraków"]
_CUR = ["USD", "EUR", "JPY", "GBP", "INR", "CHF", "BRL", "KRW"]
_TITLES = ["Dentist appointment", "Team retro", "Piano lesson", "Budget review", "Call with Priya", "Yoga class"]
_QUERIES = [("wireless earbuds", "electronics"), ("cast iron skillet", "kitchen"), ("tomato seeds", "garden"),
            ("graphic novel", "books"), ("wooden puzzle", "toys"), ("usb-c hub", "electronics")]
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"]


def _q1_item(i: int, rng: random.Random) -> dict:
    kind = i % 8
    if kind == 7:
        a, b = rng.randint(11, 49), rng.randint(11, 49)
        return {"id": f"q1-{i:03d}", "prompt": f"What is {a} plus {b}? Answer directly without using any tool.",
                "expect": None}
    if kind in (0, 6):
        city, unit = rng.choice(_CITIES), rng.choice(["celsius", "fahrenheit"])
        p = rng.choice([f"What's the weather like in {city} right now? Give it to me in {unit}.",
                        f"Check the current weather in {city}, {unit} please."])
        return {"id": f"q1-{i:03d}", "prompt": p, "expect": {"name": "get_weather", "args": {"city": city, "unit": unit}}}
    if kind == 1:
        amt = rng.choice([25, 120, 349.5, 1000, 75.25, 18])
        f, t = rng.sample(_CUR, 2)
        p = f"How much is {amt} {f} in {t}?"
        return {"id": f"q1-{i:03d}", "prompt": p,
                "expect": {"name": "convert_currency", "args": {"amount": amt, "from_currency": f, "to_currency": t}}}
    if kind == 2:
        title = rng.choice(_TITLES)
        m, d = rng.randint(1, 12), rng.randint(1, 28)
        hh, mm = rng.randint(8, 18), rng.choice([0, 15, 30, 45])
        dur = rng.choice([30, 45, 60, 90])
        p = (f"Put '{title}' on my calendar for {_MONTHS[m-1]} {d}, 2027 at {hh:02d}:{mm:02d}, "
             f"lasting {dur} minutes.")
        return {"id": f"q1-{i:03d}", "prompt": p, "expect": {"name": "create_event", "args": {
            "title": title, "date": f"2027-{m:02d}-{d:02d}", "start_time": f"{hh:02d}:{mm:02d}", "duration_minutes": dur}}}
    if kind == 3:
        q, cat = rng.choice(_QUERIES)
        price = rng.choice([20, 35, 50, 80, 150])
        stock = rng.choice([True, False])
        p = (f"Find {q} in {cat} under {price} dollars" +
             (", only items that are in stock." if stock else ", include out-of-stock items too."))
        return {"id": f"q1-{i:03d}", "prompt": p, "expect": {"name": "search_products", "args": {
            "query": q, "category": cat, "max_price": price, "in_stock_only": stock}}}
    if kind == 4:
        room = rng.choice(["kitchen", "bedroom", "office", "living_room"])
        temp = rng.choice([18, 19.5, 21, 22.5, 24])
        mode = rng.choice(["heat", "cool", "auto"])
        p = f"Set the {room.replace('_', ' ')} thermostat to {temp} °C in {mode} mode."
        return {"id": f"q1-{i:03d}", "prompt": p, "expect": {"name": "set_thermostat", "args": {
            "room": room, "temperature_c": temp, "mode": mode}}}
    oid = f"ORD-{rng.randint(10000, 99999)}"
    p = rng.choice([f"Where is my order {oid}?", f"Can you check the status of order {oid}?"])
    return {"id": f"q1-{i:03d}", "prompt": p, "expect": {"name": "get_order_status", "args": {"order_id": oid}}}


def q1_pool(n: int = 64) -> list[dict]:
    rng = random.Random(11)
    return [_q1_item(i, rng) for i in range(n)]


def _norm(v):
    if isinstance(v, str):
        return " ".join(v.lower().replace("_", " ").split())
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    return v


def args_match(expected: dict, got) -> bool:
    if not isinstance(got, dict):
        return False
    for k, v in expected.items():
        if k not in got:
            return False
        g = got[k]
        if isinstance(v, bool) or isinstance(g, bool):
            if not (isinstance(g, bool) and g == v):
                return False
        elif isinstance(v, (int, float)):
            try:
                if abs(float(g) - float(v)) > 1e-6:
                    return False
            except (TypeError, ValueError):
                return False
        elif _norm(g) != _norm(v):
            return False
    return True


# ---------------------------------------------------------------- Q2 pool
_CARRIERS = ["DHL", "UPS", "FedEx", "Royal Mail", "Correos"]
_CONDITIONS = ["light drizzle", "freezing fog", "scattered hail", "dust haze", "clear skies"]


def _code(rng: random.Random) -> str:
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    return f"{rng.choice(letters)}{rng.choice(letters)}-{rng.randint(1000, 9999)}-{rng.choice(letters)}"


def _q2_item(i: int, rng: random.Random) -> dict:
    kind = i % 3
    if kind == 0:
        oid = f"ORD-{rng.randint(10000, 99999)}"
        track, carrier = _code(rng), rng.choice(_CARRIERS)
        day = rng.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
        result = {"order_id": oid, "status": "shipped", "carrier": carrier, "tracking_number": track,
                  "estimated_delivery": day}
        calls = [("get_order_status", {"order_id": oid}, result)]
        user = f"Where is my order {oid}? Tell me the carrier, the tracking number and the delivery day."
        must = [carrier, track, day]
    elif kind == 1:
        city = rng.choice(_CITIES)
        temp = rng.choice([-7, 3, 11, 17, 26, 34]) + rng.choice([0, 0.5])
        cond = rng.choice(_CONDITIONS)
        humid = rng.randint(21, 97)
        result = {"city": city, "temperature": temp, "unit": "celsius", "conditions": cond, "humidity_pct": humid}
        calls = [("get_weather", {"city": city, "unit": "celsius"}, result)]
        user = f"What's the weather in {city}? Include temperature, conditions and humidity."
        must = [str(temp), cond, str(humid)]
    else:
        a, b = rng.sample(_CITIES, 2)
        ta, tb = rng.randint(-5, 35), rng.randint(-5, 35)
        while tb == ta:
            tb = rng.randint(-5, 35)
        ca, cb = rng.sample(_CONDITIONS, 2)
        calls = [("get_weather", {"city": a, "unit": "celsius"}, {"city": a, "temperature": ta, "unit": "celsius", "conditions": ca}),
                 ("get_weather", {"city": b, "unit": "celsius"}, {"city": b, "temperature": tb, "unit": "celsius", "conditions": cb})]
        user = f"Compare the weather in {a} and {b} right now. Give both temperatures and conditions."
        must = [str(ta), str(tb), ca, cb]
    msgs = [{"role": "user", "content": user}]
    tcs = []
    for j, (name, args, _res) in enumerate(calls):
        tcs.append({"id": f"call_{i}_{j}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}})
    msgs.append({"role": "assistant", "content": "", "tool_calls": tcs})
    for j, (_n, _a, res) in enumerate(calls):
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}_{j}", "content": json.dumps(res)})
    return {"id": f"q2-{i:03d}", "messages": msgs, "must_contain": must}


def q2_pool(n: int = 36) -> list[dict]:
    rng = random.Random(22)
    return [_q2_item(i, rng) for i in range(n)]
