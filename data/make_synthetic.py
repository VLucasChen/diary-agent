"""Generate the synthetic diary. Deterministic: the same seed gives the same file.

Nothing here is real patient data. A few entries are planted so the evaluation
questions have known answers; the rest are filler drawn from templates that
deliberately avoid the planted keywords (swollen, stairs, stick, hopeless).
"""
import json
import random
from datetime import date, timedelta
from pathlib import Path

START = date(2026, 9, 1)
DAYS = 42
SEED = 7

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
    "Knee clicks when I straighten it but it does not hurt.",
]
LATE = [
    "Longer walk around the block today, felt steadier.",
    "Did the full set of exercises and added a few more reps.",
    "A bit sore at the end of the day but eased by evening.",
    "Drove a short distance and was careful at the junctions.",
    "Back at the desk for a half day. Sat for a while without stiffness.",
]

# day number (1-based) -> (pain, mobility, text)
PLANTED = {
    9: (6, 3, "Knee swollen and warm after the walk to the shops. Had to sit down and ice it for an hour."),
    17: (4, 6, "Managed the stairs at home without the rail for the first time, slow but no sharp pain."),
    20: (5, 5, "Physio changed the exercises to include single leg raises. Sore the next morning but I kept going."),
    25: (5, 4, "Skipped the exercises. Feels hopeless, I keep thinking there is no point and I am giving up on this."),
    31: (3, 8, "Walked to the park and back without the stick. Tired but pleased."),
}


def clamp(x: float) -> int:
    return max(0, min(10, int(x)))


def phase(day: int) -> list[str]:
    return EARLY if day <= 14 else MID if day <= 28 else LATE


def main() -> None:
    rng = random.Random(SEED)
    entries = []
    for day in range(1, DAYS + 1):
        d = START + timedelta(days=day - 1)
        if day in PLANTED:
            pain, mobility, text = PLANTED[day]
        else:
            pain = clamp(round(7.5 - 4.5 * day / DAYS + rng.uniform(-1, 1)))
            mobility = clamp(round(2 + 6 * day / DAYS + rng.uniform(-1, 1)))
            text = rng.choice(phase(day))
        entries.append({"date": d.isoformat(), "pain": pain, "mobility": mobility, "text": text})
    out = Path(__file__).with_name("synthetic_diary.json")
    payload = {
        "patient_id": "synthetic-001",
        "note": "Entirely synthetic knee-recovery diary. Not real patient data.",
        "entries": entries,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(entries)} entries)")


if __name__ == "__main__":
    main()
