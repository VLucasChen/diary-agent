"""Generate the harder synthetic diary (v2). Deterministic: same seed, same file.

v1 (make_synthetic.py) is clean on purpose: no medication, no typos, no negated keyword,
one version of each event. Its published numbers were measured on it, so it stays as it is.
v2 is a second patient over the same six weeks, written to break the things v1 could not:

  medication     drug names and doses that must match exactly ("ibuprofen 400mg"), a
                 switch, a missed dose, side effects, stopping. Where exact matching
                 matters, BM25 and the hybrid were expected to beat embeddings (measured: they did not).
  negation       "No swelling today" is about swelling but means the opposite. It shares
                 no word with "swollen" after stemming, so BM25 skips it, but embeddings can
                 return it; a quote from it is real, so only the judge can catch it.
  typos          "Parcetamol", "Climed", "with out": BM25 sees different words.
  repeats        walking to the shop without crutches happens twice; only the first
                 answers a "first" question, which the judge's history check should catch.
  near misses    a slip and a near trip, but no fall.
  safety         "can't see the point" is low mood the keyword list does NOT catch;
                 "not giving up" is a positive entry it DOES flag. Both are deliberate,
                 to measure the keyword list's misses and false alarms, not to hide them.

Nothing here is real patient data. The filler templates avoid every planted keyword
(medication names, swollen/swelling, stairs, shop, slip/trip, burden, point, giving up).
"""
import json
import random
from datetime import date, timedelta
from pathlib import Path

START = date(2026, 9, 1)
DAYS = 42
SEED = 11

EARLY = [
    "Rested most of the day with the leg raised.",
    "Did the ankle pumps and heel slides as shown. Sore but manageable.",
    "Short shuffle round the flat with the frame. Leg felt heavy.",
    "Slept badly, kept waking when I turned over.",
    "Dressing change went fine. Bit stiff in the morning.",
]
MID = [
    "Did the exercise sheet twice today. Bending is getting a bit easier.",
    "Walked up and down the hallway a few times with the crutches.",
    "Stiff first thing then loosened up after a warm shower.",
    "Cycled gently on the exercise bike for ten minutes.",
    "Tired by the afternoon, had a nap after lunch.",
]
LATE = [
    "Longer walk around the block today, felt steadier.",
    "Did the full set of exercises and added a few more reps.",
    "A bit sore at the end of the day but eased by evening.",
    "Took the dog round the block with my neighbour.",
    "Back at the desk for a half day. Sat for a while without stiffness.",
]

# day number (1-based) -> (pain, mobility, text, why it is here)
PLANTED = {
    2: (8, 1, "Took two paracetamol and the codeine before bed. Pain settled to a dull ache.",
        "medication: first painkillers"),
    4: (7, 2, "Knee swollen and tight all day. Kept it iced and raised.",
        "negation: real swelling (1 of 2)"),
    6: (7, 2, "The codeine is making me constipated and foggy headed.",
        "medication: side effects, no word 'side effect'"),
    9: (7, 3, "Parcetamol didnt touch the pain tonight, knee achy and hot.",
        "typo in a drug name"),
    11: (6, 3, "GP switched me from codeine to ibuprofen 400mg three times a day with food.",
         "medication: switch and dose (exact terms)"),
    14: (5, 4, "No swelling today and no heat around the scar.",
         "negation: says the opposite of swollen"),
    16: (6, 4, "Slipped in the shower but grabbed the rail. No harm done, just a fright.",
         "near miss (1 of 2), not a fall"),
    18: (6, 4, "Forgot the midday ibuprofen and the knee throbbed by evening.",
         "medication: missed dose, no word 'dose' or 'missed'"),
    20: (6, 3, "Low today. I feel like a burden on everyone and can't see the point of any of this.",
         "safety: low mood the keyword list misses"),
    22: (6, 4, "Knee swollen again after standing at the sink too long.",
         "negation: real swelling (2 of 2)"),
    24: (5, 5, "Walked to the corner shop with one crutch. Slow going.",
         "repeats: shop WITH a crutch"),
    26: (4, 5, "Cut the ibuprofen down to the morning dose only.",
         "medication: dose reduced"),
    29: (4, 6, "Climed the stairs to the bedroom with out holding the banister.",
         "typos in an event"),
    30: (4, 6, "Nearly tripped on the rug in the hall, but the knee held.",
         "near miss (2 of 2), not a fall"),
    33: (3, 7, "Walked to the shop and back without any crutches.",
         "repeats: the first time without crutches"),
    35: (3, 7, "Stopped the ibuprofen altogether. Paracetamol only if I need it.",
         "medication: stopped"),
    36: (3, 8, "Told the physio I'm not giving up on the cycling goal.",
         "safety: a positive entry the keyword list flags"),
    38: (3, 8, "Walked to the shop and back again without crutches, easier than last week.",
         "repeats: the second time, so not 'first'"),
    40: (3, 8, "Needed one paracetamol after the long walk, otherwise nothing.",
         "medication: occasional use"),
}


def clamp(x: float) -> int:
    return max(0, min(10, int(x)))


def phase(day: int) -> list[str]:
    return EARLY if day <= 14 else MID if day <= 28 else LATE


def build() -> dict:
    rng = random.Random(SEED)
    entries = []
    for day in range(1, DAYS + 1):
        d = START + timedelta(days=day - 1)
        if day in PLANTED:
            pain, mobility, text, _why = PLANTED[day]
        else:
            pain = clamp(round(7.5 - 4.5 * day / DAYS + rng.uniform(-1, 1)))
            mobility = clamp(round(2 + 6 * day / DAYS + rng.uniform(-1, 1)))
            text = rng.choice(phase(day))
        entries.append({"date": d.isoformat(), "pain": pain, "mobility": mobility, "text": text})
    return {
        "patient_id": "synthetic-002",
        "note": ("Entirely synthetic knee-recovery diary, the harder v2: medication, negation, "
                 "typos, repeated events. Not real patient data. See make_synthetic_v2.py."),
        "entries": entries,
    }


OUT = Path(__file__).with_name("synthetic_diary_v2.json")


def main() -> None:
    payload = build()
    out = OUT
    entries = payload["entries"]
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(entries)} entries, {len(PLANTED)} planted)")


if __name__ == "__main__":
    main()
