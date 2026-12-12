"""Graded GRPO reward: a correct, clean answer ranks highest and a wrong or missing fact lowest.

  1.0   matches a reviewed reference or variant
  0.8   same facts and clean, worded differently
  0.5   same facts, but a filler or correction word remains ("eight chairs and nine tables, I mean")
  0.0   same facts, but other words were added or an abandoned phrase remains
 -0.5   an edit to text that needed no change (clean and preservation cases)
 -1.0   a required fact is wrong or missing, an abandoned value remains, a fact the speaker never revised
        was dropped, or the answer is framed or empty

Rules decide first. A second model (the judge) then checks every non-reference answer against the reference.
It can accept a reviewed equivalent the rules miss ("red sweater" for "red one"), or catch a changed fact
the rules pass. Each disagreement is logged for auditing.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from .corpus import PREFIX, conflicts, framed, normalize
from .synth import ONES, TENS

FILLERS = {"um", "uh", "er", "ah", "hmm", "oh", "like", "so", "okay", "ok", "well", "just", "really",
           "basically", "honestly", "yeah", "anyway", "you", "know"}
MARKERS = {"no", "actually", "sorry", "wait", "i", "mean", "meant", "rather", "instead", "scratch", "that",
           "make", "it", "oops", "nope", "let", "me", "say"}
# Losing one of these changes no fact: articles, prepositions, fillers.
SOFT_LOSS = FILLERS | {"a", "an", "the", "to", "of", "in", "on", "at", "for", "and", "but", "is", "are",
                       "be", "will", "please", "then", "also", '"'}
PROTECTED = {"clean", "preserve"}
NUMBER = {word: str(i) for i, word in enumerate(ONES)} | {word: str(i * 10) for i, word in enumerate(TENS) if word != "_"}

JUDGE_SYSTEM = """You grade answers from a dictation cleanup model. The transcript is what a speech-to-text
model heard. The reference is the reviewed text the speaker meant to type. For each candidate, decide:

same_facts: true only if the candidate states exactly the facts of the reference. Same final values,
items, people, places, times, amounts, negation, options, hedges, quotations and earlier plans; no value
the speaker abandoned; and every detail the speaker did not revise is still present, including who does
what. Different wording, capitalization, punctuation or number form (2 vs two) does not matter. Two
phrasings that clearly refer to the same thing ("the red one" and "the red sweater") count as the same.
clean: true if the candidate has no leftover filler (um, uh, like, you know), no leftover correction words
(no, I mean, actually, wait, make that) and no repeated or abandoned start, unless the reference keeps
them too.

Return JSON: {"grades": [{"n": <candidate number>, "same_facts": true or false, "clean": true or false,
"reason": "<few words>"}]}"""


HARD_FAILS = {"empty or framed", "changed language or script"}


def _foreign_letters(answer, target):
    """Letters outside the Latin script that the reference does not contain."""
    allowed = set(target)
    return [ch for ch in answer if ch.isalpha() and ch not in allowed and "LATIN" not in unicodedata.name(ch, "")]


def _diff(have, want):
    counts = Counter(have)
    counts.subtract(Counter(want))
    return [token for token, n in counts.items() for _ in range(max(n, 0))]


def rule_grade(case, answer):
    """Rule-only reward and the evidence behind it."""
    if not normalize(answer) or PREFIX.match(answer) or "```" in answer:
        return -1.0, "empty or framed"
    options = [case["target"], *case.get("variants", [])]
    if normalize(answer) in [normalize(option) for option in options]:
        return 1.0, "reference"
    if _foreign_letters(answer, case["target"]):
        return -1.0, "changed language or script"
    if framed(answer, options):
        return -1.0, "empty or framed"
    if conflicts(case, answer):
        return -1.0, "wrong or missing required fact"
    tokens = [NUMBER.get(t, t) for t in normalize(answer)]
    target = [NUMBER.get(t, t) for t in normalize(case["target"])]
    lost = [t for t in _diff(target, tokens) if t not in SOFT_LOSS]
    if lost:
        return -1.0, "dropped unrevised words: " + " ".join(lost)
    if case["kind"] in PROTECTED:
        return -0.5, "edited text that needed no change"
    extra = _diff(tokens, target)
    if any(t not in FILLERS | MARKERS | SOFT_LOSS for t in extra):
        return 0.0, "added or abandoned words: " + " ".join(extra)
    if any(t in FILLERS | MARKERS for t in extra):
        return 0.5, "filler or correction word remains"
    return 0.8, "same words, different form"


def combine(case, rule, verdict):
    """Final reward from the rule grade and the judge's verdict (None when there is none)."""
    reward, _ = rule
    if reward == 1.0 or verdict is None or rule[1] in HARD_FAILS:
        return reward
    if not verdict["same_facts"]:
        return -1.0
    if case["kind"] in PROTECTED:
        return -0.5
    if not verdict["clean"]:
        return 0.5
    return 0.8 if reward != 0.0 else 0.0


def _key(case, answer):
    return hashlib.sha1("\x00".join((case["raw"], case["target"], answer)).encode()).hexdigest()


def judge(cases_answers, cache_path, ask, workers=24, batch=10):
    """Judge (case, answer) pairs not yet cached. ask(messages) -> response text. Returns {key: verdict}."""
    cache_path = Path(cache_path)
    verdicts = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            verdicts[row["key"]] = row
    todo = {}
    for case, answer in cases_answers:
        key = _key(case, answer)
        if key not in verdicts:
            todo.setdefault(case["id"], (case, []))[1].append((key, answer))
    chunks = []
    for case, answers in todo.values():
        for start in range(0, len(answers), batch):
            chunks.append((case, answers[start:start + batch]))
    print(f"judging {sum(len(a) for _, a in chunks)} answers in {len(chunks)} requests", flush=True)

    def grade(chunk):
        case, answers = chunk
        lines = [f"transcript: {case['raw']}", f"reference: {case['target']}", "candidates:"]
        lines += [f"{n}. {answer}" for n, (_, answer) in enumerate(answers, 1)]
        content = ask([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": "\n".join(lines)}])
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.S)
        data = json.loads(content[content.find("{"):content.rfind("}") + 1])
        grades = {g.get("n"): g for g in data.get("grades", []) if isinstance(g, dict)}
        return [{"key": key, "same_facts": grades[n].get("same_facts") is True, "clean": grades[n].get("clean") is True,
                 "reason": str(grades[n].get("reason", ""))[:120]}
                for n, (key, _) in enumerate(answers, 1) if n in grades]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool, cache_path.open("a", encoding="utf-8") as sink:
        for future in as_completed([pool.submit(grade, chunk) for chunk in chunks]):
            try:
                rows = future.result()
            except Exception as error:
                print(f"  judge request failed: {str(error)[:200]}", flush=True)
                continue
            for row in rows:
                verdicts[row["key"]] = row
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
    return verdicts


def grade_all(cases, candidates, verdicts):
    """{case id: [(answer, reward, rule_grade, verdict)]} over the distinct non-empty answers."""
    graded = {}
    for key, case in cases.items():
        rows = []
        for answer in dict.fromkeys(a.strip() for a in candidates.get(key, []) if a.strip()):
            rule = rule_grade(case, answer)
            verdict = verdicts.get(_key(case, answer)) if rule[0] != 1.0 else None
            rows.append((answer, combine(case, rule, verdict), rule, verdict))
        graded[key] = rows
    return graded


def needs_judging(cases, candidates):
    return [(case, answer) for key, case in cases.items()
            for answer in dict.fromkeys(a.strip() for a in candidates.get(key, []) if a.strip())
            if rule_grade(case, answer)[0] != 1.0 and rule_grade(case, answer)[1] not in HARD_FAILS]
