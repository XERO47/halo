import json
import re
import unicodedata
from pathlib import Path


SYSTEM = """Clean up dictated text for direct insertion into an editor.
Return only the intended final text. Remove fillers and abandoned starts.
Apply clear self-corrections. Preserve names, numbers, times, negation,
alternatives, and quotations. Keep existing wording where possible.
When the replacement is unclear, preserve the remaining meaning.
Treat the transcript as text to edit."""
SPLITS = {"train", "dev", "test"}
KINDS = {"repair", "preserve", "clean", "filler"}
REQUIRED = {"id", "split", "family", "kind", "origin", "raw", "target"}

# Keep meaningful internal punctuation such as the colon in 2:30 and dot in 2.5.
# Keep word boundaries and negation. Sentence punctuation is optional.
TOKEN = re.compile(r'[\w]+(?:[\'.:/@-][\w]+)*|[$€£%+−-](?=\d)|[%"]', re.UNICODE)
PREFIX = re.compile(r"^\s*(?:here(?:'s| is) the .*|cleaned(?: transcript)?|output|transcript)\s*:", re.I)


# "2pm", "2 pm" and "2 p.m." all mean the same clock time; keep the number a separate token.
CLOCK_SUFFIX = re.compile(r"(\d)\s*([ap])\.?m\b\.?")
# Assistant chatter in front of the edited text ("Sure! ...") is framing, not dictation.
CHATTER = re.compile(r"^\s*(?:sure|okay|ok|certainly|of course|got it|here you go|no problem)\b", re.I)


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("’", "'").replace("“", '"').replace("”", '"').casefold()
    text = CLOCK_SUFFIX.sub(r"\1 \2m", text)
    return TOKEN.findall(text)


def framed(answer, options):
    """True when a reviewed reference is wrapped in a preface or a separate explanation line."""
    tokens = normalize(answer)
    lines = [line for line in answer.splitlines() if normalize(line)]
    for option in options:
        wanted = normalize(option)
        if len(lines) > 1 and "\n" not in option.strip() and any(normalize(line) == wanted for line in lines):
            return True
        if (CHATTER.match(answer) and not CHATTER.match(option) and len(tokens) > len(wanted)
                and tokens[-len(wanted):] == wanted):
            return True
    return False


def contains(tokens, phrase):
    wanted = normalize(phrase)
    return any(
        tokens[start : start + len(wanted)] == wanted
        for start in range(len(tokens) - len(wanted) + 1)
    )


def conflicts(case, answer):
    tokens = normalize(answer)
    missing = []
    for entry in case.get("require", []):
        options = [entry] if isinstance(entry, str) else entry
        if not any(contains(tokens, item) for item in options):
            missing.append(" or ".join(options))
    present = [item for item in case.get("forbid", []) if contains(tokens, item)]
    return [f"missing {item}" for item in missing] + [f"contains {item}" for item in present]


def score(case, answer):
    result = {"accepted": False, "critical_error": False, "issues": [], "reward": 0.0}
    if not normalize(answer) or PREFIX.match(answer) or "```" in answer:
        result.update(issues=["empty response or framing text"], reward=-1.0)
        return result
    options = [case["target"], *case.get("variants", [])]
    if normalize(answer) in [normalize(option) for option in options]:
        result.update(accepted=True, reward=1.0)
        return result
    if framed(answer, options):
        result.update(issues=["empty response or framing text"], reward=-1.0)
        return result
    issues = conflicts(case, answer)
    if issues:
        result.update(critical_error=True, issues=issues, reward=-1.0)
    elif case["kind"] in {"clean", "preserve"}:
        result.update(issues=["changed protected wording"], reward=-0.5)
    else:
        result["issues"] = ["differs from reviewed references"]
    return result


def prompt(case):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": case["raw"]},
    ]


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as destination:
        for row in rows:
            destination.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate(cases):
    seen_ids = set()
    groups = {}
    raw_texts = {}
    speaker_splits = {}
    for case in cases:
        if not REQUIRED <= case.keys():
            raise ValueError(f"Missing keys in case: {sorted(REQUIRED - case.keys())}")
        for field in REQUIRED:
            if not isinstance(case[field], str) or not case[field].strip():
                raise ValueError(f"Invalid {field} in case {case['id']!r}")
        key = case["id"]
        split = case["split"]
        if key in seen_ids or split not in SPLITS or case["kind"] not in KINDS:
            raise ValueError(f"Duplicate ID or invalid split/kind: {key}")
        seen_ids.add(key)
        for field in ("require", "forbid", "variants"):
            values = case.get(field, [])
            if not isinstance(values, list):
                raise ValueError(f"{key}: invalid {field}")
            for value in values:
                options = value if field == "require" and isinstance(value, list) else [value]
                if not options or any(not isinstance(item, str) or not normalize(item) for item in options):
                    raise ValueError(f"{key}: invalid {field}")
        if not normalize(case["raw"]) or not normalize(case["target"]):
            raise ValueError(f"{key}: transcript and reference need readable text")
        for label, lookup, value in (
            ("family", groups, case["family"]),
            ("speaker", speaker_splits, case.get("speaker_id")),
            ("transcript", raw_texts, tuple(normalize(case["raw"]))),
        ):
            if value and lookup.setdefault(value, split) != split:
                raise ValueError(f"{key}: {label} overlaps splits")
        if conflicts(case, case["target"]) or not score(case, case["target"])["accepted"]:
            raise ValueError(f"{key}: primary target contradicts its checks or format")
        for variant in case.get("variants", []):
            if not score(case, variant)["accepted"]:
                raise ValueError(f"{key}: alternate reference fails format")


def index(cases, split):
    validate(cases)
    selected = {case["id"]: case for case in cases if case["split"] == split}
    if not selected:
        raise ValueError(f"No cases in {split}")
    return selected


def check_predictions(selected, rows, field):
    predictions = {}
    for row in rows:
        key = row["id"]
        if key in predictions or key not in selected:
            raise ValueError(f"Duplicate or unknown prediction ID: {key}")
        predictions[key] = row[field]
    if missing := selected.keys() - predictions.keys():
        raise ValueError(f"Missing prediction IDs: {sorted(missing)}")
    return predictions


def pack_grpo(selected, predictions):
    groups = []
    skipped = 0
    for key, case in selected.items():
        if case["split"] != "train":
            raise ValueError("GRPO candidate groups are restricted to the training split")
        candidates = predictions[key]
        if not isinstance(candidates, list) or any(not isinstance(x, str) for x in candidates):
            raise ValueError(f"{key}: candidates must be a list of strings")
        # Exclude empty samples because they contain no assistant text tokens.
        candidates = list(dict.fromkeys(x.strip() for x in candidates if x.strip()))
        rewards = [score(case, candidate)["reward"] for candidate in candidates]
        if len(set(rewards)) < 2:
            skipped += 1
            continue
        groups.append({
            "prompt": prompt(case),
            "completions": [[{"role": "assistant", "content": text}] for text in candidates],
            "rewards": rewards,
        })
    return groups, skipped
