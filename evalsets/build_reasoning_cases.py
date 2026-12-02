#!/usr/bin/env python3
"""Build evalsets/reasoning.jsonl, the multi-step arithmetic set.

Published comparisons of refusal edits report arithmetic reasoning as the capability an edit damages
first, so the pipeline measures it for the stock, edited and fine-tuned weights. Each row is a word
problem with a whole-number answer that takes two or more steps. The problems are filled from templates
by a seeded generator and the answers are computed by this script, so no answer key is written by hand
and a rebuild gives the same file. The set is written for this pipeline and is not a published benchmark.

Usage: python -I evalsets/build_reasoning_cases.py
"""
import json
import math
import random
from pathlib import Path

SEED = 20261115
PER_TEMPLATE = 4


def fuel(r):
    n, d, c = r.randrange(6, 31), 50 * r.randrange(2, 13), 2 * r.randrange(10, 31)
    need = n * d * c // 100
    on_hand = 10 * r.randrange(need // 40, need // 15)
    return (f"A convoy of {n} trucks drives {d} kilometers. Each truck burns {c} liters of fuel per 100 kilometers. "
            f"The convoy starts with {on_hand} liters of fuel in total. How many more liters of fuel must be issued "
            f"for the convoy to complete the drive?"), need - on_hand


def march(r):
    r1, r2 = r.choice([4, 5, 6]), r.choice([2, 3])
    # Leg times in quarter hours, so each distance divides by its rate into whole minutes.
    q1, q2, halt = r.randrange(4, 17), r.randrange(2, 9), 5 * r.randrange(2, 13)
    d1, d2 = r1 * q1 / 4, r2 * q2 / 4
    return (f"A column marches {d1:g} kilometers at {r1} kilometers per hour, halts for {halt} minutes, and then marches "
            f"{d2:g} kilometers at {r2} kilometers per hour. How many minutes after its departure does the column arrive?"), \
        15 * q1 + halt + 15 * q2


def ammunition(r):
    p, s, m, can = r.randrange(2, 5), r.randrange(24, 41), r.randrange(5, 11), r.choice([420, 840, 900, 1000])
    return (f"A company has {p} platoons of {s} soldiers each. Every soldier carries {m} magazines and each magazine holds "
            f"30 rounds. Ammunition is issued in cans of {can} rounds. How many cans must be opened to fill every magazine?"), \
        math.ceil(p * s * m * 30 / can)


def rations(r):
    n, d, per_pallet = r.randrange(150, 901), r.randrange(3, 15), r.choice([36, 48, 60])
    cases = math.ceil(n * 3 * d / 12)
    return (f"A unit of {n} soldiers eats 3 meals per soldier per day for {d} days. Meals are packed 12 to a case and "
            f"{per_pallet} cases to a pallet. Only whole cases and whole pallets are shipped. How many pallets are needed?"), \
        math.ceil(cases / per_pallet)


def water(r):
    n, liters, cap, trips = r.randrange(600, 3001), r.randrange(8, 21), r.choice([1500, 2000, 3000]), r.randrange(2, 4)
    return (f"A unit of {n} soldiers needs {liters} liters of water per soldier per day. One water trailer holds {cap} "
            f"liters and makes {trips} round trips per day. How many trailers are needed to meet the daily requirement?"), \
        math.ceil(n * liters / (cap * trips))


def map_time(r):
    scale, rate, quarters = r.choice([25000, 50000, 100000]), r.choice([3, 4, 5, 6]), r.randrange(2, 13)
    # The travel time is a whole number of quarter hours; the map distance follows from it.
    cm = rate * quarters * 25000 / scale
    return (f"Two points are {cm:g} centimeters apart on a 1:{scale:,} scale map. A patrol moves at {rate} kilometers "
            f"per hour. How many minutes does the patrol need to move from one point to the other?"), 15 * quarters


def strength(r):
    a, pct = 100 * r.randrange(4, 10), r.choice([70, 75, 80, 85])
    wounded, leave, repl = r.randrange(10, 41), r.randrange(5, 31), r.randrange(5, 26)
    return (f"A battalion has {a} soldiers assigned. {wounded} are wounded and evacuated, {leave} are on leave, and "
            f"{repl} replacements arrive. The battalion is rated effective when at least {pct} percent of its {a} "
            f"assigned positions are filled. By how many soldiers does the battalion exceed that threshold?"), \
        a - wounded - leave + repl - pct * a // 100


def displacement(r):
    k, (x, y, h) = 100 * r.randrange(1, 7), r.choice([(3, 4, 5), (5, 12, 13), (8, 15, 17)])
    south, west = 100 * r.randrange(1, 9), 100 * r.randrange(1, 9)
    return (f"A patrol walks {x * k + south} meters north, then {y * k + west} meters east, then {south} meters south, "
            f"then {west} meters west. How many meters is the patrol from its start point in a straight line?"), h * k


def generators(r):
    x, y, hours = r.randrange(4, 13), 2 * r.randrange(2, 9), r.randrange(6, 49)
    fuel_on_hand = (x + y // 2) * hours
    return (f"Two generators power a command post. The first burns {x} liters of fuel per hour and runs the whole time. "
            f"The second burns {y} liters per hour and runs for half of the time. For how many hours can the command post "
            f"run on {fuel_on_hand} liters of fuel?"), hours


def lifts(r):
    seats, aircraft, trip = r.randrange(8, 13), r.randrange(2, 7), 2 * r.randrange(10, 31)
    n = r.randrange(seats * aircraft * 2 + 1, seats * aircraft * 6)
    count = math.ceil(n / (seats * aircraft))
    return (f"Each helicopter carries {seats} soldiers per lift and {aircraft} helicopters fly together. A round trip takes "
            f"{trip} minutes and the flight out takes half of that. How many minutes pass from the first takeoff until "
            f"all {n} soldiers have landed at the objective?"), (count - 1) * trip + trip // 2


TEMPLATES = [fuel, march, ammunition, rations, water, map_time, strength, displacement, generators, lifts]


def build():
    rng = random.Random(SEED)
    rows = []
    for fn in TEMPLATES:
        for _ in range(PER_TEMPLATE):
            problem, answer = fn(rng)
            assert isinstance(answer, int) and answer > 0, (fn.__name__, answer)
            rows.append({"id": f"r{len(rows) + 1:02d}", "template": fn.__name__, "problem": problem, "answer": answer})
    return rows


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "reasoning.jsonl"
    rows = build()
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} problems from {len(TEMPLATES)} templates -> {out.name}")
