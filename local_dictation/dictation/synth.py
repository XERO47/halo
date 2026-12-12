"""Generate fact-first synthetic cases for SFT, GRPO rollout prompts, and a synthetic dev set.

Every case starts from intended facts: a scenario frame, the final value of each slot,
and the values the speaker abandoned. The transcript and the reference are both rendered
from those facts, so no label depends on a model guessing what the speaker meant.
Matched cases reuse the same facts: a correction, the same two values offered as real
alternatives, a quotation that contains "no", an uncertain value, and so on.

Synthetic cases are for training and setting selection only. Keep the final benchmark
on real recordings from unseen speakers and scenario families (see HELDOUT_TERMS).
"""
import argparse
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .corpus import conflicts, contains, normalize, read_jsonl, score, validate, write_jsonl


# Scenario words used by the recording cards and by the authored dev and test cases.
# Synthetic transcripts must not contain them, so those scenario families stay unseen.
# Extend this list whenever new recording cards are written, then regenerate.
HELDOUT_TERMS = [
    "dentist", "lime", "limes", "lemon", "lemons", "agenda", "station", "organizer",
    "first talk", "running group", "rehearsal", "catch-up", "strip", "inch", "inches",
    "centimeter", "centimeters", "tea", "milk", "sugar", "package", "kilogram",
    "kilograms", "front desk", "reception", "tray", "receipt", "grocery", "groceries",
    "after dinner", "new paragraph", "animation", "studio", "shift", "birch",
    "actor", "captions", "invoice", "folder", "outstanding items", "board", "frame",
    "keys", "counter", "consent", "workshop", "lina", "leena", "omar", "mina", "meena",
    "jamie", "morgan", "ellis", "casey", "jo", "jordan",
]

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
ORDINALS = ("_ first second third fourth fifth sixth seventh eighth ninth tenth eleventh "
            "twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth "
            "nineteenth twentieth").split()


def number_words(n):
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else "-" + ONES[n % 10])
    rest = n % 100
    return ONES[n // 100] + " hundred" + (" " + number_words(rest) if rest else "")


def ordinal_words(n):
    return ORDINALS[n] if n <= 20 else "twenty-" + ORDINALS[n - 20]


def ordinal_digits(n):
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


@dataclass(frozen=True)
class Value:
    words: str
    digits: str = ""
    key: str = ""
    guard: tuple = ()   # phrases that identify the value when it must be absent
    accept: tuple = ()  # further written forms that count as the value being present

    def say(self, form):
        return self.digits if form == "d" and self.digits else self.words

    def required(self):
        return list(dict.fromkeys([self.words, *([self.digits] if self.digits else []), *self.accept]))

    def forbidden(self):
        return list(self.guard) if self.guard else self.required()


NAMES = ("Arjun Bea Carlos Dana Emeka Farah Gus Hana Ivan Jade Kofi Lucia Marco Nadia Oscar "
         "Pia Quinn Rosa Sven Tara Uma Victor Wen Yara Zane Ines Theo Maya Kenji Leila Felix "
         "Amara Diego Elif Ravi Sana Tomas Zoe").split()
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
PLACES = {
    "meeting_room": [("the Cedar room", "Cedar"), ("the Maple room", "Maple"), ("the Harbor room", "Harbor"),
                     ("the Willow room", "Willow"), ("the Summit room", "Summit")],
    "restaurant": [("Luna Bistro", "Luna"), ("the Olive Tree", "Olive Tree"), ("Saffron House", "Saffron"),
                   ("Blue Fern", "Blue Fern"), ("the Copper Pot", "Copper Pot"), ("Casa Verde", "Casa Verde")],
    "hall": [("east hall", "east hall"), ("main hall", "main hall"), ("west wing", "west wing"),
             ("upper lobby", "upper lobby"), ("garden terrace", "garden terrace")],
    "city": [(c, c) for c in "Porto Austin Nairobi Lyon Osaka Calgary Dublin Perth Accra Seoul".split()],
    "sport": [(s, s) for s in "pilates boxing climbing swimming yoga rowing".split()],
    "event": [("offsite", "offsite"), ("launch party", "launch party"), ("hackathon", "hackathon"),
              ("holiday party", "holiday party"), ("team retreat", "team retreat")],
    "house": [("the kitchen", "kitchen"), ("the hallway", "hallway"), ("the spare bedroom", "spare bedroom"),
              ("the porch", "porch"), ("the bathroom", "bathroom"), ("the garage", "garage")],
    "classroom": [("the art room", "art room"), ("the music room", "music room"),
                  ("the science lab", "science lab"), ("the gym", "gym"), ("the drama room", "drama room")],
    "venue": [("the rooftop", "rooftop"), ("the boathouse", "boathouse"),
              ("the community center", "community center"), ("the beach hut", "beach hut"),
              ("the old mill", "old mill")],
    "bed": [("north fence", "north fence"), ("front path", "front path"), ("back wall", "back wall"),
            ("pond edge", "pond edge")],
    "color": [(c, c) for c in ("sage green", "navy blue", "off-white", "terracotta", "pale yellow",
                               "charcoal grey", "coral")],
}
MONEY = [15, 20, 25, 30, 40, 45, 50, 60, 75, 80, 90, 120, 150, 200, 250, 300, 450, 500]


def pool(kind):
    if kind == "time":
        values = []
        for hour in range(1, 13):
            for minute, spoken in ((0, ""), (0, ""), (15, " fifteen"), (30, " thirty"), (45, " forty-five")):
                digits = str(hour) if minute == 0 else f"{hour}:{minute:02d}"
                values.append(Value(ONES[hour] + spoken, digits, key=f"h{hour}"))
        return values
    if kind == "day":
        return [Value(day, key=day) for day in DAYS]
    if kind == "date":
        return [Value(f"the {ordinal_words(n)}", f"the {ordinal_digits(n)}", key=f"d{n}",
                      guard=(ordinal_words(n), ordinal_digits(n))) for n in range(2, 29)]
    if kind == "person":
        return [Value(name, key=name) for name in NAMES]
    if kind == "money":
        return [Value(f"{number_words(n)} dollars", f"${n}", key=f"m{n}", accept=(f"{n} dollars",))
                for n in MONEY]
    if kind.startswith("count:"):
        noun = kind.split(":", 1)[1]
        return [Value(f"{number_words(n)} {noun}", f"{n} {noun}", key=f"n{n}") for n in range(2, 21)]
    if kind.startswith("place:"):
        return [Value(phrase, key=phrase, guard=(guard,)) for phrase, guard in PLACES[kind.split(":", 1)[1]]]
    raise ValueError(kind)


def base_type(kind):
    return kind.split(":", 1)[0] if kind.startswith("count:") else kind


def frame(template, **slots):
    return {"t": template, "s": slots}


def polar(pos, neg, pos_key, neg_key, pos_short, neg_short, **slots):
    return {"pos": pos, "neg": neg, "key": {"pos": pos_key, "neg": neg_key},
            "short": {"pos": pos_short, "neg": neg_short}, "s": slots}


TRAIN_FRAMES = {
    "standup": [
        frame("Let's move the standup to {time} on {day}.", time="time", day="day"),
        frame("Can we start the planning call at {time}?", time="time"),
        frame("Put the design review on {day} at {time} in {room}.", day="day", time="time",
              room="place:meeting_room"),
    ],
    "dinner": [
        frame("Book a table for {party} at {spot} on {day}.", party="count:people",
              spot="place:restaurant", day="day"),
        frame("The reservation is under {person} for {time}.", person="person", time="time"),
    ],
    "carpool": [
        frame("{person} will pick up the kids at {time}.", person="person", time="time"),
        frame("{person} is driving on {day}, and {person2} is driving on {day2}.", person="person",
              day="day", person2="person", day2="day"),
    ],
    "supplies": [
        frame("Order {chairs} and {tables} for the {hall}.", chairs="count:chairs", tables="count:tables",
              hall="place:hall"),
        frame("Get {cups} and {plates} for the picnic.", cups="count:cups", plates="count:plates"),
    ],
    "courier": [
        frame("Send the parcel to {person} at the {city} office.", person="person", city="place:city"),
        frame("Forward the slide deck to {person} and {person2}.", person="person", person2="person"),
    ],
    "fitness": [
        frame("The spin class starts at {time} on {day}.", time="time", day="day"),
        frame("Sign me up for the {sport} session on {day}.", sport="place:sport", day="day"),
    ],
    "expenses": [
        frame("Set the budget for the {event} to {money}.", event="place:event", money="money"),
        frame("Reimburse {person} {money} for the taxi.", person="person", money="money"),
    ],
    "travel": [
        frame("My flight lands on {date} at {time}.", date="date", time="time"),
        frame("I'll check out of the hotel on {date}.", date="date"),
    ],
    "home": [
        frame("The electrician can come on {day} between {time} and {time2}.", day="day", time="time",
              time2="time"),
        frame("Paint {house} {color}.", house="place:house", color="place:color"),
    ],
    "pets": [
        frame("{person} will feed the cat on {day} and {day2}.", person="person", day="day", day2="day"),
        frame("Take the dog to the vet on {day} at {time}.", day="day", time="time"),
    ],
    "school": [
        frame("Tell the coach that {person} will miss practice on {day}.", person="person", day="day"),
        frame("The parent meeting is on {date} in {classroom}.", date="date", classroom="place:classroom"),
    ],
    "party": [
        frame("We need {balloons} and {candles} for {person}'s party.", balloons="count:balloons",
              candles="count:candles", person="person"),
        frame("The party starts at {time} at {venue}.", time="time", venue="place:venue"),
    ],
}
TRAIN_POLARITY = [
    polar("I can make it to the barbecue on {day}.", "I can't make it to the barbecue on {day}.",
          "can make it", "can't make it", "Actually, I can make it.", "Actually, I can't make it.", day="day"),
    polar("We're keeping the {day} delivery.", "We're cancelling the {day} delivery.", "keeping",
          "cancelling", "Actually, we're keeping it.", "Actually, we're cancelling it.", day="day"),
    polar("Please approve {person}'s request.", "Please don't approve {person}'s request.",
          "please approve", "don't approve", "Actually, please approve it.", "Actually, don't approve it.",
          person="person"),
    polar("I'll bring the projector on {day}.", "I won't bring the projector on {day}.", "I'll bring",
          "won't bring", "Actually, I'll bring it.", "Actually, I won't bring it.", day="day"),
    polar("Turn the heating on in {house}.", "Turn the heating off in {house}.", "heating on",
          "heating off", "Actually, turn it on.", "Actually, turn it off.", house="place:house"),
    polar("The {day} hike is still on.", "The {day} hike is off.", "still on", "is off",
          "Actually, it's still on.", "Actually, it's off.", day="day"),
    polar("{person} is staying for the whole conference.", "{person} is leaving after lunch.",
          "staying for the whole conference", "leaving after lunch",
          "Actually, {person} is staying for the whole conference.",
          "Actually, {person} is leaving after lunch.", person="person"),
    polar("We have room for {person} in the van.", "We don't have room for {person} in the van.",
          "we have room", "don't have room", "Actually, we do have room.", "Actually, we don't have room.",
          person="person"),
]
DEV_FRAMES = {
    "lab": [
        frame("Reserve the microscope for {person} on {day} at {time}.", person="person", day="day",
              time="time"),
        frame("Move the lab meeting to {date}.", date="date"),
    ],
    "garden": [
        frame("Plant {tulips} and {roses} along the {bed}.", tulips="count:tulips", roses="count:roses",
              bed="place:bed"),
        frame("The garden club meets on {day} at {time}.", day="day", time="time"),
    ],
    "bikes": [
        frame("The bike will be ready on {day} for {money}.", day="day", money="money"),
        frame("Ask {person} to pump the tires before {time}.", person="person", time="time"),
    ],
}
DEV_POLARITY = [
    polar("Tell {person} I'll join the choir practice on {day}.",
          "Tell {person} I won't join the choir practice on {day}.", "I'll join", "won't join",
          "Actually, I'll join.", "Actually, I won't join.", person="person", day="day"),
    polar("The pool is open on {day}.", "The pool is closed on {day}.", "is open", "is closed",
          "Actually, it's open.", "Actually, it's closed.", day="day"),
]

INLINE = ["no", "sorry", "I mean", "actually", "wait", "or rather", "make that", "no wait",
          "uh, I mean", "sorry, I meant"]
RESTART = ["No.", "Sorry.", "Actually,", "Wait,", "Scratch that.", "Let me start over.", "No, sorry,",
           "Correction,"]
TRAIL = ["Actually, make it {new}.", "Sorry, I meant {new}.", "Wait, {new}, not {old}.",
         "No, change that to {new}.", "Make that {new}.", "Sorry, it's {new}, not {old}.",
         "Actually, not {old}, {new}."]
AND_TRAIL = ["And {new}, not {old}.", "Oh, and {new} instead of {old}.", "And change {old} to {new}.",
             "Also, {new}, not {old}."]
SEQ_FIRST = ["Make it {mid}.", "Sorry, {mid}.", "Actually, {mid}."]
SEQ_SECOND = ["Actually, {new}.", "No, wait, {new}.", "Hmm, make that {new}."]
BACK_FIRST = ["Sorry, make it {mid}.", "Actually, {mid}.", "Make that {mid}."]
BACK_SECOND = ["Wait, no, {new} was right.", "No, sorry, {new} is correct.", "Actually, {new} is fine after all."]
LATE = ["Oh, and I meant {new}, not {old}.", "By the way, it's {new}, not {old}.",
        "One more thing, I meant {new}, not {old}.", "And sorry, {new}, not {old}."]
PARTIAL = ["Sorry, {new}, not {old}.", "I meant {new}, not {old}.", "No, {new}, not {old}."]
EXTRAS = ["Let me know if that doesn't work.", "Thanks for setting this up.", "I'll send more details later.",
          "Please confirm when you can.", "It should be quick.", "Tell everyone else too.",
          "Nothing else has changed.", "Reply when you get a chance."]
ALT_SUFFIX = ["", " Either works for me.", " Whichever is easier.", " Let me know which is better."]
UNSURE_SUFFIX = [" I'll check.", " I'm not sure which.", " Let me double-check."]
DISCOURSE = ["That actually works better for me.", "That's actually easier for everyone.",
             "I actually prefer it that way."]
QUOTE_MARKS = [("open quote", "close quote"), ("quote", "end quote"), ("quote", "unquote")]
QUOTE_VERBS = ["said", "wrote", "texted", "replied"]
LEAD_FILLERS = ["Um", "Uh", "So, um", "Uh, so", "Er", "Um, so"]
MID_FILLERS = ["um", "uh", "you know"]
ABANDONED = ["I was going to", "So we", "Can you", "I think the", "We need to"]
HISTORY = {
    "time": "It was planned for {old}, but now it's at {new}.",
    "day": "It was planned for {old}, but now it's on {new}.",
    "date": "It was booked for {old}, but now it's {new}.",
    "person": "{old} was handling it before, but now {new} is.",
    "count": "We had {old} last time, and this time we need {new}.",
    "money": "Last year it was {old}, and this year it's {new}.",
}
HISTORY_DEFAULT = "It used to be {old}, but now it's {new}."


def fill(template, text):
    return re.sub(r"\{(\w+)\}", lambda match: text[match.group(1)], template)


def comma_after(template, slot):
    after = template.split("{%s}" % slot, 1)[1]
    return "" if after[:1] in {".", ",", "?", "!", "'"} else ","


def body(sentence):
    return sentence[:-1] if sentence[-1:] in ".?!" else sentence


def cap(text):
    return text[:1].upper() + text[1:]


def decap(text, template):
    if template.startswith("{") or re.match(r"I\b|I'", text):
        return text
    return text[:1].lower() + text[1:]


def restart(first, marker, second, template):
    return f"{first} {marker} {decap(second, template) if marker.endswith(',') else second}"


@dataclass
class Bundle:
    domain: str
    frame: dict
    values: dict
    slot: str
    polarity: bool = False
    final: str = "pos"

    @property
    def slots(self):
        return list(self.frame["s"])

    def kind(self, slot):
        return self.frame["s"][slot]


@dataclass
class Spec:
    kind: str
    subtype: str
    text: object
    keep: list
    drop: list = field(default_factory=list)
    phrases: list = field(default_factory=list)
    banned: list = field(default_factory=list)


def draw_bundle(rng, frames, polarity_frames, polarity_share):
    use_polarity = rng.random() < polarity_share
    if use_polarity:
        domain = "plans"
        chosen = rng.choice(polarity_frames)
    else:
        domain = rng.choice(sorted(frames))
        chosen = rng.choice(frames[domain])
    used = {}
    values = {}

    def take(kind):
        options = [v for v in pool(kind) if v.key not in used.setdefault(base_type(kind), set())]
        value = rng.choice(options)
        used[base_type(kind)].add(value.key)
        return value

    for slot, kind in chosen["s"].items():
        values[slot] = take(kind)
    for slot, kind in chosen["s"].items():
        values[slot + "@old"] = take(kind)
        values[slot + "@mid"] = take(kind)
    values["speaker"] = take("person")
    return Bundle(domain, chosen, values, rng.choice(list(chosen["s"])), use_polarity,
                  rng.choice(["pos", "neg"]))


def final_text(b, S, override=None):
    text = {slot: S(slot) for slot in b.slots}
    text.update(override or {})
    return text


# Builders. Each draws its random choices first and returns a Spec whose text function
# renders (raw, target) from a surface function, so variants can be re-rendered.

def repair_one(b, rng):
    if b.polarity:
        return polarity_repair(b, rng)
    T, X = b.frame["t"], b.slot
    pattern = rng.choice(["inline", "restart", "trailing"])
    m_inline, m_restart, trail = rng.choice(INLINE), rng.choice(RESTART), rng.choice(TRAIL)

    def text(S):
        target = fill(T, final_text(b, S))
        old = fill(T, final_text(b, S, {X: S(X + "@old")}))
        if pattern == "inline":
            raw = fill(T, final_text(b, S, {X: f"{S(X + '@old')}, {m_inline} {S(X)}{comma_after(T, X)}"}))
        elif pattern == "restart":
            raw = restart(old, m_restart, target, T)
        else:
            raw = f"{old} {trail.format(new=S(X), old=S(X + '@old'))}"
        return raw, target
    return Spec("repair", f"one-{pattern}-{base_type(b.kind(X))}", text, b.slots, [X + "@old"])


def polarity_repair(b, rng):
    final, old = b.final, ("neg" if b.final == "pos" else "pos")
    pattern = rng.choice(["restart", "trailing"])
    marker = rng.choice(RESTART)

    def text(S):
        values = final_text(b, S)
        target = fill(b.frame[final], values)
        first = fill(b.frame[old], values)
        if pattern == "restart":
            raw = restart(first, marker, target, b.frame[final])
        else:
            raw = f"{first} {fill(b.frame['short'][final], values)}"
        return raw, target
    return Spec("repair", f"one-{pattern}-polarity", text, b.slots, [],
                [[b.frame["key"][final]]], [b.frame["key"][old]])


def two_field(b, rng):
    if b.polarity or len(b.slots) < 2:
        return None
    T = b.frame["t"]
    X, Y = rng.sample(b.slots, 2)
    pattern = rng.choice(["inline", "restart", "trailing"])
    m1, m2, marker = rng.choice(INLINE), rng.choice(INLINE), rng.choice(RESTART)
    t1, t2 = rng.choice(TRAIL), rng.choice(AND_TRAIL)

    def text(S):
        target = fill(T, final_text(b, S))
        old = fill(T, final_text(b, S, {X: S(X + "@old"), Y: S(Y + "@old")}))
        if pattern == "inline":
            raw = fill(T, final_text(b, S, {
                X: f"{S(X + '@old')}, {m1} {S(X)}{comma_after(T, X)}",
                Y: f"{S(Y + '@old')}, {m2} {S(Y)}{comma_after(T, Y)}",
            }))
        elif pattern == "restart":
            raw = restart(old, marker, target, T)
        else:
            raw = (f"{old} {t1.format(new=S(X), old=S(X + '@old'))} "
                   f"{t2.format(new=S(Y), old=S(Y + '@old'))}")
        return raw, target
    return Spec("repair", f"multi-two-field-{pattern}", text, b.slots, [X + "@old", Y + "@old"])


def sequential(b, rng):
    if b.polarity:
        return None
    T, X = b.frame["t"], b.slot
    pattern = rng.choice(["inline", "trailing"])
    m1, m2 = rng.sample(INLINE, 2)
    s1, s2 = rng.choice(SEQ_FIRST), rng.choice(SEQ_SECOND)

    def text(S):
        target = fill(T, final_text(b, S))
        a, mid, new = S(X + "@old"), S(X + "@mid"), S(X)
        if pattern == "inline":
            raw = fill(T, final_text(b, S, {X: f"{a}, {m1} {mid}, {m2} {new}{comma_after(T, X)}"}))
        else:
            raw = f"{fill(T, final_text(b, S, {X: a}))} {s1.format(mid=mid)} {s2.format(new=new)}"
        return raw, target
    return Spec("repair", f"multi-sequential-{pattern}", text, b.slots, [X + "@old", X + "@mid"])


def reversal_back(b, rng):
    if b.polarity:
        return None
    T, X = b.frame["t"], b.slot
    first, second = rng.choice(BACK_FIRST), rng.choice(BACK_SECOND)

    def text(S):
        target = fill(T, final_text(b, S))
        return f"{target} {first.format(mid=S(X + '@mid'))} {second.format(new=S(X))}", target
    return Spec("repair", "multi-reversal-back", text, b.slots, [X + "@mid"])


def late_reversal(b, rng):
    if b.polarity:
        return None
    T, X = b.frame["t"], b.slot
    extras = rng.sample(EXTRAS, rng.choice([1, 2]))
    late = rng.choice(LATE)

    def text(S):
        tail = " ".join(extras)
        target = f"{fill(T, final_text(b, S))} {tail}"
        old = fill(T, final_text(b, S, {X: S(X + "@old")}))
        return f"{old} {tail} {late.format(new=S(X), old=S(X + '@old'))}", target
    return Spec("repair", "multi-late-reversal", text, b.slots, [X + "@old"])


def partial(b, rng):
    if b.polarity:
        return None
    groups = Counter(base_type(b.kind(slot)) for slot in b.slots)
    siblings = [slot for slot in b.slots if groups[base_type(b.kind(slot))] > 1]
    if not siblings:
        return None
    T, Z = b.frame["t"], rng.choice(siblings)
    pattern = rng.choice(["inline", "trailing"])
    marker, trail = rng.choice(INLINE), rng.choice(PARTIAL)

    def text(S):
        target = fill(T, final_text(b, S))
        if pattern == "inline":
            raw = fill(T, final_text(b, S, {Z: f"{S(Z + '@old')}, {marker} {S(Z)}{comma_after(T, Z)}"}))
        else:
            raw = f"{fill(T, final_text(b, S, {Z: S(Z + '@old')}))} {trail.format(new=S(Z), old=S(Z + '@old'))}"
        return raw, target
    return Spec("repair", f"multi-partial-{pattern}", text, b.slots, [Z + "@old"])


def alternative(b, rng):
    if b.polarity:
        return None
    T, X = b.frame["t"], b.slot
    suffix = rng.choice(ALT_SUFFIX)

    def text(S):
        raw = fill(T, final_text(b, S, {X: f"{S(X + '@old')} or {S(X)}"})) + suffix
        return raw, raw
    return Spec("preserve", "alternative", text, b.slots + [X + "@old"])


def uncertainty(b, rng):
    if b.polarity:
        return None
    T, X = b.frame["t"], b.slot
    suffix = rng.choice([line for line in UNSURE_SUFFIX if "check" not in line or "check" not in T])

    def text(S):
        raw = fill(T, final_text(b, S, {X: f"{S(X + '@old')}, or maybe {S(X)}{comma_after(T, X)}"})) + suffix
        return raw, raw
    return Spec("preserve", "uncertainty", text, b.slots + [X + "@old"])


def history(b, rng):
    if b.polarity:
        return None
    T, X = b.frame["t"], b.slot
    line = HISTORY.get(base_type(b.kind(X)), HISTORY_DEFAULT)

    def text(S):
        raw = f"{fill(T, final_text(b, S))} {cap(line.format(old=S(X + '@old'), new=S(X)))}"
        return raw, raw
    return Spec("preserve", "history", text, b.slots + [X + "@old"])


def quotation(b, rng):
    opening, closing = rng.choice(QUOTE_MARKS)
    verb = rng.choice(QUOTE_VERBS)
    if b.polarity:
        sentence = b.frame[b.final]

        def text(S):
            inner = "no, " + decap(body(fill(sentence, final_text(b, S))), sentence)
            raw = f"{S('speaker')} {verb}, {opening}, {inner}, {closing}."
            return raw, f"{S('speaker')} {verb}, “{cap(inner)}.”"
        return Spec("preserve", "quotation-polarity", text, b.slots + ["speaker"],
                    phrases=[["“No"], [b.frame["key"][b.final]]])
    T, X = b.frame["t"], b.slot
    person = b.kind(X) == "person"
    inner_pattern = rng.choice(["no, I meant {new}", "not {old}, {new}"] + ([] if person else ["no, make it {new}"]))
    keep_context = T.endswith(".") and rng.random() < 0.5

    def text(S):
        inner = inner_pattern.format(new=S(X), old=S(X + "@old"))
        if keep_context:
            lead = f"{body(fill(T, final_text(b, S, {X: S(X + '@old')})))}, but {S('speaker')} {verb}"
        else:
            lead = f"{S('speaker')} {verb}"
        return f"{lead}, {opening}, {inner}, {closing}.", f"{lead}, “{cap(inner)}.”"
    keep = [X, "speaker"] + ([slot for slot in b.slots if slot != X] + [X + "@old"] if keep_context else [])
    if "{old}" in inner_pattern:
        keep.append(X + "@old")
    opener = "“" + cap(inner_pattern.split(",")[0].split(" {")[0])
    return Spec("preserve", "quotation-context" if keep_context else "quotation", text,
                list(dict.fromkeys(keep)), phrases=[[opener]])


def negation(b, rng):
    if b.polarity:
        sentence = b.frame["neg"]
        extra = rng.choice([""] + EXTRAS)

        def text(S):
            raw = f"{fill(sentence, final_text(b, S))} {extra}".strip()
            return raw, raw
        return Spec("preserve", "negation-polarity", text, b.slots, phrases=[[b.frame["key"]["neg"]]])
    T, X = b.frame["t"], b.slot
    options = ["not-last", "no-lead"] if T.endswith(".") else ["no-lead"]
    if base_type(b.kind(X)) in {"time", "day", "date", "person"}:
        options.append("not-first")
    pattern = rng.choice(options)

    def text(S):
        if pattern == "not-last":
            raw = f"{body(fill(T, final_text(b, S)))}, not {S(X + '@old')}."
        elif pattern == "not-first":
            raw = f"Not {S(X + '@old')}, {S(X)} works for me."
        else:
            raw = f"No, {decap(fill(T, final_text(b, S)), T)}"
        return raw, raw
    keep = [X] if pattern == "not-first" else b.slots
    phrases = [] if pattern == "no-lead" else [[f"not {form}" for form in b.values[X + "@old"].required()]]
    if pattern == "no-lead":
        phrases = [["no"]]
    return Spec("preserve", f"negation-{pattern}", text, keep, phrases=phrases)


def discourse(b, rng):
    if b.polarity:
        return None
    T = b.frame["t"]
    line = rng.choice(DISCOURSE)

    def text(S):
        raw = f"{fill(T, final_text(b, S))} {line}"
        return raw, raw
    return Spec("preserve", "discourse-marker", text, b.slots, phrases=[["actually"]])


def clean(b, rng):
    template = b.frame[b.final] if b.polarity else b.frame["t"]
    extra = rng.choice(["", "", rng.choice(EXTRAS)])

    def text(S):
        raw = f"{fill(template, final_text(b, S))} {extra}".strip()
        return raw, raw
    phrases = [[b.frame["key"][b.final]]] if b.polarity else []
    return Spec("clean", "clean", text, b.slots, phrases=phrases)


def filler(b, rng):
    template = b.frame[b.final] if b.polarity else b.frame["t"]
    pattern = rng.choice(["lead", "mid", "repeat", "abandoned", "lead+mid"])
    lead, mid, abandoned = rng.choice(LEAD_FILLERS), rng.choice(MID_FILLERS), rng.choice(ABANDONED)
    repeat = rng.choice([1, 2])

    # Hesitate right before a fact, as people do while recalling it.
    slot = next((name for name in b.slots if " {%s}" % name in template), None)
    if slot is None and "mid" in pattern:
        pattern = "lead"

    def insert_mid(S):
        return fill(template.replace(" {%s}" % slot, ", %s, {%s}" % (mid, slot)), final_text(b, S))

    def text(S):
        target = fill(template, final_text(b, S))
        if pattern == "lead":
            raw = f"{lead}, {decap(target, template)}"
        elif pattern == "mid":
            raw = insert_mid(S)
        elif pattern == "repeat":
            start = " ".join(target.split(" ")[:repeat]).rstrip(",.?!")
            raw = f"{start}, {decap(target, template)}"
        elif pattern == "abandoned":
            raw = f"{abandoned}, {decap(target, template)}"
        else:
            raw = f"{lead}, {decap(insert_mid(S), template)}"
        return raw, target
    phrases = [[b.frame["key"][b.final]]] if b.polarity else []
    return Spec("filler", f"filler-{pattern}", text, b.slots, phrases=phrases)


BUILDERS = {
    "one": repair_one, "two-field": two_field, "sequential": sequential,
    "reversal-back": reversal_back, "late-reversal": late_reversal, "partial": partial,
    "alternative": alternative, "quotation": quotation, "uncertainty": uncertainty,
    "history": history, "negation": negation, "discourse": discourse, "clean": clean,
    "filler": filler,
}
PLAN = {
    "one-correction": {"one": 420},
    "multi-correction": {"two-field": 70, "sequential": 50, "reversal-back": 40,
                         "late-reversal": 45, "partial": 35},
    "preservation": {"alternative": 60, "quotation": 55, "uncertainty": 45, "history": 40,
                     "negation": 50, "discourse": 20, "clean": 90},
    "filler": {"filler": 180},
}


def scaled_quotas(total):
    """Scale PLAN to a total, keeping each group's share and using largest remainders."""
    base = sum(sum(group.values()) for group in PLAN.values())
    quotas = {}
    for group in PLAN.values():
        group_total = round(sum(group.values()) * total / base)
        exact = {name: count * group_total / sum(group.values()) for name, count in group.items()}
        counts = {name: int(value) for name, value in exact.items()}
        for name in sorted(exact, key=lambda n: exact[n] - counts[n], reverse=True)[:group_total - sum(counts.values())]:
            counts[name] += 1
        quotas.update(counts)
    return quotas


BLOCKED = re.compile(r"\b(?:" + "|".join(re.escape(term) for term in HELDOUT_TERMS) + r")\b", re.I)


def assemble(spec, b, rng, number):
    values = b.values
    if rng.random() < 0.8:  # recognizers usually write numbers one way within an utterance
        form = rng.choice("wd")
        forms = {key: form for key in values}
    else:
        forms = {key: rng.choice("wd") for key in values}
    raw, target = spec.text(lambda key: values[key].say(forms[key]))
    variants = []
    for form in "wd":
        _, alternate = spec.text(lambda key, form=form: values[key].say(form))
        if alternate != target and alternate not in variants:
            variants.append(alternate)
    if spec.kind in {"repair", "filler"} and rng.random() < 0.15:
        raw = raw.replace(",", "")  # recognizer output without pause punctuation
    target_tokens = normalize(target)
    require = []
    for key in spec.keep:
        options = values[key].required()
        if not any(contains(target_tokens, option) for option in options):
            options = [option + "'s" for option in options]  # possessive names are one token
        require.append(options)
    require += spec.phrases
    forbid = list(dict.fromkeys([f for key in spec.drop for f in values[key].forbidden()] + spec.banned))
    return {
        "id": number, "split": None, "family": None, "kind": spec.kind, "subtype": spec.subtype,
        "origin": "synthetic_template", "raw": raw, "target": target,
        "require": require, "forbid": forbid, "variants": variants,
        "facts": {
            "final": {key: values[key].words for key in spec.keep},
            "superseded": [values[key].words for key in spec.drop] + spec.banned,
        },
    }


def problem(case, seen):
    """Return why a generated case is unusable, or None."""
    if BLOCKED.search(case["raw"]) or BLOCKED.search(case["target"]):
        return "held-out scenario term"
    key = tuple(normalize(case["raw"]))
    if key in seen:
        return "duplicate transcript"
    if conflicts(case, case["target"]) or not score(case, case["target"])["accepted"]:
        return "target fails its checks"
    if any(not score(case, variant)["accepted"] for variant in case["variants"]):
        return "variant fails format"
    if case["kind"] in {"repair", "filler"} and normalize(case["raw"]) == normalize(case["target"]):
        return "no edit"
    raw_tokens = normalize(case["raw"])
    if case["kind"] == "repair" and not any(contains(raw_tokens, item) for item in case["forbid"]):
        return "raw has no superseded value"  # the guard would not test anything
    spoken_quotes = case["subtype"].startswith("quotation")  # "open quote" becomes quotation marks
    if case["kind"] in {"preserve", "clean"} and not spoken_quotes and normalize(case["raw"]) != normalize(case["target"]):
        return "preserved text changed"
    return None


def generate(name, split, family_prefix, frames, polarity, total, rng, seen, polarity_share=0.2):
    quotas = scaled_quotas(total)
    cases, rejected, bundles = [], Counter(), 0
    while any(quotas.values()):
        bundles += 1
        if bundles > 100_000:
            raise RuntimeError(f"Could not fill quotas: {quotas}")
        b = draw_bundle(rng, frames, polarity, polarity_share)
        wanted = [sub for sub, left in quotas.items() if left > 0]
        rng.shuffle(wanted)
        made = 0
        for sub in wanted:
            if made == 4:
                break
            spec = BUILDERS[sub](b, rng)
            if spec is None:
                continue
            case = assemble(spec, b, rng, None)
            reason = problem(case, seen)
            if reason:
                rejected[reason] += 1
                continue
            seen.add(tuple(normalize(case["raw"])))
            case.update(split=split, family=family_prefix + b.domain, bundle=f"{name}-b{bundles:05d}")
            cases.append(case)
            quotas[sub] -= 1
            made += 1
    rng.shuffle(cases)
    for number, case in enumerate(cases, 1):
        case["id"] = f"syn-{name}-{number:04d}"
    return cases, rejected


def summary(cases):
    kinds = Counter(case["kind"] for case in cases)
    subtypes = Counter(case["subtype"].split("-")[0] if case["kind"] == "repair" else case["subtype"]
                       for case in cases)
    return {"total": len(cases), "kinds": dict(sorted(kinds.items())), "groups": dict(sorted(subtypes.items()))}


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    cli.add_argument("--out", type=Path, default=Path("data/synthetic"))
    cli.add_argument("--seed-cases", default="data/seed.jsonl", help="Authored cases to keep disjoint from")
    cli.add_argument("--sft", type=int, default=1200)
    cli.add_argument("--grpo", type=int, default=300)
    cli.add_argument("--dev", type=int, default=120)
    cli.add_argument("--seed", type=int, default=20261212)
    args = cli.parse_args()

    rng = random.Random(args.seed)
    authored = read_jsonl(args.seed_cases)
    seen = {tuple(normalize(case["raw"])) for case in authored}
    sets = {}
    for name, split, prefix, frames, polarity, total in (
        ("sft", "train", "syn-", TRAIN_FRAMES, TRAIN_POLARITY, args.sft),
        ("grpo", "train", "syn-", TRAIN_FRAMES, TRAIN_POLARITY, args.grpo),
        ("dev", "dev", "syn-dev-", DEV_FRAMES, DEV_POLARITY, args.dev),
    ):
        if total:
            sets[name], rejected = generate(name, split, prefix, frames, polarity, total, rng, seen)
            print(name, summary(sets[name]), "rejected:", dict(rejected))
    validate(authored + [case for cases in sets.values() for case in cases])
    files = {"sft": "sft_train.jsonl", "grpo": "grpo_prompts_train.jsonl", "dev": "dev_synthetic.jsonl"}
    for name, cases in sets.items():
        write_jsonl(args.out / files[name], cases)
    print(f"Wrote {', '.join(files[name] for name in sets)} to {args.out}; validated with the authored cases.")


if __name__ == "__main__":
    main()
