import json
import random
from pathlib import Path

SYSTEM = (
    "Read the message and answer with one line of JSON and nothing else: "
    '{"who": [the people named, in the order named], "day": the weekday, "time": "HH:MM" on a 24-hour clock, "place": where, or null}.'
)
TRAIN_NAMES = ["Priya", "Tom", "Ana", "Kofi", "Mei", "Lars", "Sofia", "Omar", "Hana", "Diego", "Ines", "Yusuf", "Elif", "Noah", "Zara", "Ivan", "Leila", "Ravi", "Greta", "Bruno"]
VAL_NAMES = ["Marta", "Kenji", "Amara", "Felix", "Nadia", "Pablo"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
PLACES = ["room B", "the library", "the kitchen", "the main hall", "the café on the corner", "room 4", "the garden", "the front desk"]
TRAIN_FORMS = [
    "Can {who} meet on {day} at {time}{place}?",
    "{who}: let's get together {day}, {time}{place}.",
    "Booking {who} for {day} at {time}{place}, please.",
    "Hi! {who} are free {day} around {time}{place}, does that work?",
    "Reminder: {who}, {day} {time}{place}.",
    "Could we move {who} to {day} at {time}{place}?",
]
VAL_FORMS = [
    "Please set up a meeting with {who} on {day} at {time}{place}.",
    "Quick one: {who}, {day} at {time}{place}?",
]


def spoken_time(hour, minute, rng):
    twelve = hour % 12 or 12
    suffix = "am" if hour < 12 else "pm"
    if rng.random() < 0.5:
        return f"{twelve}:{minute:02d} {suffix}" if minute else f"{twelve} {suffix}"
    return f"{hour:02d}:{minute:02d}"


def joined(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def example(rng, names, forms, split):
    who = rng.sample(names, rng.choice([1, 2, 2, 3]))
    day = rng.choice(DAYS)
    hour, minute = rng.randint(7, 20), rng.choice([0, 0, 15, 30, 45])
    place = rng.choice(PLACES) if rng.random() < 0.7 else None
    text = rng.choice(forms).format(who=joined(who), day=day, time=spoken_time(hour, minute, rng), place=f" in {place}" if place else "")
    answer = json.dumps({"who": who, "day": day, "time": f"{hour:02d}:{minute:02d}", "place": place}, ensure_ascii=False)
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}, {"role": "assistant", "content": answer}], "split": split}


def build(train=2000, val=200, seed=0):
    rng = random.Random(seed)
    return [example(rng, TRAIN_NAMES, TRAIN_FORMS, "train") for _ in range(train)] + [example(rng, VAL_NAMES, VAL_FORMS, "val") for _ in range(val)]


if __name__ == "__main__":
    path = Path(__file__).parent / "data" / "meetings.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in build()).encode("utf-8"))
    print(path)
