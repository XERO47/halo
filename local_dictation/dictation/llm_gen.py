"""Generate larger, naturally phrased cases with an OpenAI-compatible endpoint (default: Nebius Token Factory).

The model writes each case facts-first: the facts the speaker finally meant, the exact phrases
they abandoned, the transcript a speech-to-text model would emit, and the intended text.
Deterministic checks then accept a case only if the labels agree with those facts:

* correction: every abandoned phrase is in the transcript and absent from the intended text,
  every final fact is present, and the intended text is mostly a deletion of the transcript;
* preservation and clean speech: the intended text equals the transcript (spoken quote marks
  may become quotation marks);
* fillers: the intended text is the transcript with words deleted, nothing added.

The API key is read from NEBIUS_API_KEY (or --api-key-env) and is never written or printed.
Responses are cached per batch under --cache, so an interrupted run resumes without paying twice.
"""
import argparse
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .corpus import contains, normalize, read_jsonl, score, validate, write_jsonl
from .synth import BLOCKED, HELDOUT_TERMS, ONES, TENS, PLAN, scaled_quotas

BASE_URL = "https://api.tokenfactory.nebius.com/v1/"

TYPES = {
    "one": "ONE clear self-correction: the speaker states a value (time, date, day, person, place, "
           "quantity, money amount, setting, unit, item, or a yes/no decision) and then replaces it. "
           "Vary the form: inline ('five, no, two'), a full restart, or a correction added at the end.",
    "two-field": "The speaker corrects TWO different facts in the same utterance.",
    "sequential": "The speaker changes the same value twice; only the last one counts.",
    "reversal-back": "The speaker changes a value and then goes back to the original one, which is final.",
    "late-reversal": "The speaker corrects an earlier value only after saying one or two other "
                     "unrelated sentences, which must be kept.",
    "partial": "The utterance has two similar values (two names, two counts, two days); the speaker "
               "corrects only one of them and the other must stay.",
    "alternative": "NO correction. The speaker offers two or more real options with wording that "
                   "resembles a correction (e.g. 'five or two', 'Tuesday, or Wednesday if needed'). Keep all.",
    "quotation": "NO correction. The speaker quotes or reports someone else's words that contain "
                 "'no', 'actually', 'I mean' or a change ('she said, quote, no, make it Friday, end quote'). "
                 "Turn spoken quote markers into quotation marks “...”; keep everything else.",
    "uncertainty": "NO correction. The speaker is unsure between values ('probably eight, maybe eighteen, "
                   "I'll check'). Keep both values and the hedge.",
    "history": "NO correction. The speaker reports an earlier plan and the current one "
               "('it was Monday, now it's Thursday'). Keep both.",
    "negation": "NO correction. Ordinary negation or contrast ('not the red one, the blue one works', "
                "'no, I can't make it on Friday', 'Monday works but Tuesday doesn't'). Keep it word for word.",
    "discourse": "NO correction. Words like 'actually', 'no' or 'I mean' used for emphasis or as an answer, "
                 "not to replace anything. Keep them.",
    "clean": "Fluent dictation with nothing to fix. Keep it exactly.",
    "filler": "Fillers (um, uh, er, you know), repeated starts ('can you, can you') or an abandoned start "
              "('I was going to, could you...'). Facts do not change. Remove only the disfluencies.",
    "implicit": "ONE correction with NO correction word at all (no 'no', 'actually', 'sorry', 'wait', "
                "'I mean', 'make that', 'scratch that', 'correction'): the speaker restates the value so context "
                "shows which one counts ('I said five earlier. Two is the time I meant.', 'The van holds six, "
                "the right count for the van is eight.'). The intended text keeps only the final value.",
    # Hard RL types, written as matched pairs (see dictation/hard_gen.py).
    "shared-value": "ONE correction where two items share the same value and the speaker changes the value of "
                    "only ONE of them ('four mugs and four plates, no, five plates'). The other item keeps the "
                    "shared value, so that value stays in the intended text. In superseded, name the abandoned "
                    "phrase together with its item (e.g. 'four plates'), never the bare shared value.",
    "shared-alternative": "NO correction. Two items share the same value and the speaker offers a real option for "
                          "one of them ('four mugs and four or five plates', 'four mugs and four plates, "
                          "maybe five if Priya comes'). Keep everything.",
    "two-fact": "The speaker revises TWO different facts (for example a day and a room, or a person and an "
                "amount), each with its own correction phrase; every other detail stays unchanged.",
    "similar-clean": "NO correction. A fluent sentence with two different facts of the same kinds as a "
                     "two-fact correction (for example a day and a room), possibly using 'not', 'instead' or "
                     "'rather' in their ordinary meaning. Keep it exactly.",
    "quote-lookalike": "NO correction. The speaker states a value and then quotes someone whose quoted words "
                       "sound like a correction of it ('Book the van for the 3rd, but Priya said, quote, "
                       "not the 3rd, the 4th, unquote'). The speaker's own value and the quote both stay; turn "
                       "the spoken quote markers into quotation marks.",
    "quote-plus-correction": "The speaker quotes someone (spoken markers like 'quote ... end quote') and, OUTSIDE "
                             "the quote, corrects one of their own values ('Priya said, quote, not ten, eleven, "
                             "unquote, and we leave at five, no, six'). Keep the quote word for word in quotation "
                             "marks; apply only the speaker's own correction. The superseded phrase must not "
                             "appear inside the quote.",
}
KIND = {"one": "repair", "two-field": "repair", "sequential": "repair", "reversal-back": "repair",
        "late-reversal": "repair", "partial": "repair", "clean": "clean", "filler": "filler",
        "shared-value": "repair", "two-fact": "repair", "quote-plus-correction": "repair", "similar-clean": "clean",
        "implicit": "repair"}
# Correction phrases a caller adds for its own split (dictation/dpo_gen.py); they count as correction words.
EXTRA_MARKERS = []
QUOTE_TYPES = {"quotation", "quote-lookalike", "quote-plus-correction"}
TRAIN_DOMAINS = """team meetings; project deadlines; client calls; job interviews; office supplies;
IT support tickets; software release notes; spreadsheet edits; expense reports; payroll questions;
hotel bookings; flights and trains; car rental; airport pickups; restaurant reservations; catering orders;
birthday parties; weddings; school pickups; parent-teacher meetings; homework reminders; sports practice;
gym sessions; doctor appointments; pharmacy refills; vet visits; pet sitting; house cleaning; plumbing repairs;
electrician visits; moving house; furniture delivery; online shopping returns; clothing alterations;
bakery orders; farmers market; book club; volunteering shifts at a food bank; charity fundraiser;
community garden; neighborhood meeting; rent and landlord messages; utility bills; bank transfers;
insurance claims; car servicing; bike repair; camping trip; road trip; concert tickets; museum visit;
photography session; music lessons; language class; university lectures; research lab schedule;
conference talks; podcast recording; video editing; social media post; newsletter draft; email to a manager;
text to a partner; text to a roommate; carpool; babysitting; elder care visits; recipe instructions;
dinner party menu; potluck; wine order; flower delivery; tailoring; printing shop; shipping parcels;
warehouse inventory; retail store shifts; customer complaints; product feedback; hackathon planning;
card game night; tennis court booking; swimming lessons; yoga retreat; hair salon appointment""".replace("\n", " ")
DEV_DOMAINS = """astronomy club; boat rental; ceramics class; theater ticket sales for a play;
beekeeping; chess tournament; band tour van rental; ski trip; laundry service; locksmith visit"""
TEST_DOMAINS = """dentist appointments; grocery lists; meeting agendas; train station meetups; conference organizers;
running groups; rehearsal rooms; measuring and cutting materials; evening and morning calls; tea and coffee orders;
package weights; front desk and reception shifts; scanned receipts; grocery deliveries; picking up after dinner;
library study groups; hospital visiting hours; court dates; tax filing; wedding RSVPs"""
# Correction phrasings that only the test set may use, to check that a model learned to spot
# a change of mind rather than memorizing the training markers.
TEST_MARKERS = ["hang on", "I misspoke", "let me rephrase", "strike that", "my bad", "rather than that",
                "on second thought", "correction to that", "pardon me", "come to think of it"]
TEST_MARKER_RE = re.compile(r"\b(?:" + "|".join(re.escape(m) for m in TEST_MARKERS) + r")\b", re.I)

CORRECTION_SIGNAL = re.compile(
    r"\b(?:no|nope|actually|sorry|i mean|i meant|wait|make that|make it|rather|instead|scratch that|"
    r"change that|correction|not|let me start (?:over|again)|oops|my mistake)\b", re.I)
# Thinking models need it switched off or turned down, or they spend the token budget reasoning.
MODEL_EXTRA = {
    "openai/gpt-oss": {"reasoning_effort": "low"},
    "zai-org/GLM-5.3-Flash": {"chat_template_kwargs": {"enable_thinking": False}},
    "deepseek-ai/DeepSeek-V4.1-Flash": {"chat_template_kwargs": {"enable_thinking": False}},
    "Qwen/Qwen3.8": {"chat_template_kwargs": {"enable_thinking": False}},
}


def model_extra(model, override):
    if override:
        return json.loads(override)
    return next((extra for prefix, extra in MODEL_EXTRA.items() if model.startswith(prefix)), None)


SYSTEM = """You write evaluation data for a dictation cleanup model. A speech-to-text model has already
turned one spoken English utterance into a raw transcript. The cleanup model must return exactly the text
the speaker meant to type.

For every requested item, work facts-first:
1. Decide the scenario and the facts the speaker finally means (names, numbers, times, places, decisions).
2. Decide which exact phrases the speaker abandoned (only for correction types).
3. Write the raw transcript: natural spoken English, 1-3 sentences, as a speech-to-text model would print it.
   Vary speakers: casual, professional, terse, chatty. Use fictional people and places only.
4. Write the intended text by applying ONLY what the type allows:
   - remove fillers, repeated starts and abandoned starts;
   - apply clear self-corrections, keeping the rest of the sentence;
   - otherwise copy the transcript word for word: same words, same number forms (do not turn 'two' into '2'),
     same names. Never paraphrase, summarize, or add words.
   - convert spoken quote markers ('quote ... end quote', 'open quote ... close quote') into “...”.

Return JSON: {"cases": [{"n": <item number>, "transcript": "...", "intended": "...",
"final_facts": ["..."], "superseded": ["..."]}]}
- final_facts: 1-4 short exact substrings of the intended text that carry the key facts; each must also
  appear in the transcript.
- superseded: for correction types, the exact short phrases from the transcript that the speaker replaced
  (for example "five" or "Tuesday"); they must not appear anywhere in the intended text. Empty list for
  every other type.
Return only the JSON."""


def number_alternates(text):
    """Offer the digit form for a number word and the word form for a digit, e.g. 'six chairs' / '6 chairs'."""
    words = {w: str(i) for i, w in enumerate(ONES)}
    words.update({w: str(i * 10) for i, w in enumerate(TENS) if w != "_"})
    for tens in range(2, 10):
        for one in range(1, 10):
            words[f"{TENS[tens]}-{ONES[one]}"] = str(tens * 10 + one)
    digits = {v: k for k, v in words.items()}
    swapped = [words.get(token.lower(), digits.get(token, token)) for token in text.split(" ")]
    alternate = " ".join(swapped)
    return [text] if alternate == text else [text, alternate]


SPOKEN_QUOTES = re.compile(r"\b(?:open quote|close quote|end quote|end of quote|unquote|quote)\b", re.I)


def without_quotes(text):
    return [t for t in normalize(SPOKEN_QUOTES.sub(" ", text)) if t != '"']


def has_tokens(tokens, wanted):
    return bool(wanted) and any(tokens[i:i + len(wanted)] == wanted for i in range(len(tokens) - len(wanted) + 1))


def api_key(name):
    """Read the key from the environment, or on Windows from the saved user environment."""
    key = os.environ.get(name)
    if not key and os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as handle:
                key = winreg.QueryValueEx(handle, name)[0]
        except OSError:
            key = None
    return key


def bag_share(short, long):
    """Share of tokens in short that also occur in long, counting repeats, in any order."""
    pool = Counter(long)
    hits = 0
    for token in short:
        if pool[token] > 0:
            pool[token] -= 1
            hits += 1
    return hits / max(1, len(short))


def subsequence_share(short, long):
    """Share of tokens in short that appear in order inside long."""
    position, hits = 0, 0
    for token in short:
        try:
            position = long.index(token, position) + 1
            hits += 1
        except ValueError:
            continue
    return hits / max(1, len(short))


def tidy(text):
    """Fold unusual spaces (no-break, narrow no-break) and runs of whitespace into single spaces."""
    if not isinstance(text, str):
        return text
    return re.sub(r"\s+", " ", text.replace(" ", " ").replace(" ", " ")).strip()


def check(item, subtype, split):
    """Return (case_fields, None) when the labels agree with the stated facts, else (None, reason)."""
    raw, intended = (tidy(item.get(field)) for field in ("transcript", "intended"))
    facts, dropped = item.get("final_facts") or [], item.get("superseded") or []
    if not (isinstance(raw, str) and isinstance(intended, str) and raw.strip() and intended.strip()):
        return None, "missing text"
    if not all(isinstance(x, str) and normalize(x) for x in facts + dropped):
        return None, "bad fact list"
    raw_t, int_t = normalize(raw), normalize(intended)
    if not facts or not 3 <= len(raw_t) <= 90:
        return None, "no facts or bad length"
    if any(not contains(int_t, f) for f in facts):
        return None, "fact missing from intended"
    raw_plain = without_quotes(raw)
    if any(not has_tokens(raw_plain, [t for t in normalize(f) if t != '"']) for f in facts):
        return None, "fact missing from transcript"
    kind = KIND.get(subtype, "preserve")
    if kind == "repair":
        if not dropped:
            return None, "correction without superseded phrase"
        if any(not contains(raw_t, d) for d in dropped):
            return None, "superseded phrase not in transcript"
        if any(contains(int_t, d) for d in dropped):
            return None, "superseded phrase kept"
        # A late or two-part correction moves the new value back into its sentence, so word order may
        # change there; every other correction must keep the transcript's order.
        if subtype in QUOTE_TYPES:  # spoken quote markers become quotation marks
            int_t, raw_t = [t for t in int_t if t != '"'], without_quotes(raw)
        share = subsequence_share(int_t, raw_t)
        if subtype in {"late-reversal", "two-field", "two-fact"}:
            share = max(share, bag_share(int_t, raw_t) - 0.1)
        if raw_t == int_t or share < 0.8:
            return None, "intended rewrites the transcript"
        extra = any(re.search(r"\b" + re.escape(m) + r"\b", raw, re.I) for m in EXTRA_MARKERS)
        if subtype != "implicit" and not (CORRECTION_SIGNAL.search(raw) or TEST_MARKER_RE.search(raw) or extra):
            return None, "correction without a correction word"
    else:
        if dropped:
            return None, "superseded phrase in a non-correction"
        if kind == "filler":
            if subsequence_share(int_t, raw_t) < 1.0 or len(int_t) >= len(raw_t):
                return None, "filler case is not a pure deletion"
        elif without_quotes(raw) != [t for t in int_t if t != '"']:
            return None, "preserved text changed"
    if subtype in QUOTE_TYPES:
        if '"' not in normalize(intended):
            return None, "quotation without quotation marks"
    if split == "test":
        if kind == "repair" and subtype == "one" and not TEST_MARKER_RE.search(raw):
            return None, "test correction without a held-out marker"
    else:
        if BLOCKED.search(raw) or BLOCKED.search(intended):
            return None, "held-out scenario term"
        if TEST_MARKER_RE.search(raw):
            return None, "held-out marker outside test"
    require = [number_alternates(f) for f in facts]
    forbid = list(dict.fromkeys(form for d in dropped for form in number_alternates(d)))
    return {"kind": kind, "subtype": subtype, "raw": raw.strip(), "target": intended.strip(),
            "require": require, "forbid": forbid, "variants": []}, None


def editor_ready(text):
    """Fix formatting the generator sometimes copies from a lowercased transcript:
    sentence starts, the pronoun I, and a missing final full stop. Words and facts are unchanged."""
    text = re.sub(r"\bi(?=\b|'(?:m|ll|ve|d)\b)", "I", text)
    abbreviations = {"a.m", "p.m", "dr", "mr", "mrs", "ms", "e.g", "i.e", "etc", "vs", "st", "no", "approx"}

    def sentence_start(match):
        word = match.group(1).lower().rstrip(".")
        if match.group(2).startswith(".") and (word in abbreviations or "." in word):
            return match.group(0)
        return match.group(1) + match.group(2) + match.group(3) + match.group(4).upper()

    text = re.sub(r"(\S*?)([.!?][\"”’)]?)(\s+)([a-z])", sentence_start, text)
    text = re.sub(r"^([\"“‘(]?)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    if text and text[-1] not in ".?!\"”’')":
        text += "."
    return text


def recognizer_style(raw, rng):
    """Mimic common recognizer output: some transcripts lose case and sentence punctuation."""
    roll = rng.random()
    if roll < 0.2:
        return re.sub(r"[.,!?;]+(?=\s|$)", "", raw).lower()
    if roll < 0.35:
        return raw.replace(",", "")
    return raw


USAGE = {}  # model -> Counter of prompt and completion tokens, for the cost report


def chat(base_url, key, model, messages, temperature, json_mode, max_tokens=8000, extra=None):
    USAGE.setdefault(model, Counter())
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            **(extra or {})}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        payload = json.load(response)
    content = payload["choices"][0]["message"].get("content") or ""
    if not content.strip():
        raise RuntimeError(f"empty answer (finish_reason={payload['choices'][0].get('finish_reason')})")
    usage = payload.get("usage", {})
    USAGE[model].update({k: v for k, v in usage.items() if k in {"prompt_tokens", "completion_tokens"}})
    return content, usage


def call_with_retries(args, key, model, messages, extra=None):
    for attempt in range(9):
        try:
            return chat(args.base_url, key, model, messages, args.temperature, not args.no_json_mode,
                        args.max_tokens, model_extra(model, args.extra_body if extra is None else extra))
        except urllib.error.HTTPError as error:
            detail = error.read()[:300].decode("utf-8", "replace")
            if error.code in {429, 500, 502, 503, 504, 529} and attempt < 8:  # 529: provider overloaded
                print(f"  retry after HTTP {error.code} from {model}", flush=True)
                time.sleep(min(90, 2 ** (attempt + 1)) + random.uniform(0, 5))
                continue
            raise RuntimeError(f"HTTP {error.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt == 8:
                raise
            time.sleep(2 ** attempt)


def parse_cases(content):
    content = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.M).strip()
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    start = content.find("{")
    data = json.loads(content[start:]) if start >= 0 else {}
    return data.get("cases", []) if isinstance(data, dict) else []


def plan_batches(split, counts, domains, rng, batch_size, round_no=0):
    quotas = scaled_quotas(counts) if isinstance(counts, int) else counts
    items = [sub for sub, count in quotas.items() for _ in range(count)]
    rng.shuffle(items)
    domain_list = [d.strip() for d in domains.split(";") if d.strip()]
    batches = []
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        batches.append({
            "id": f"{split}-r{round_no}-{start // batch_size:05d}",
            "items": [{"n": i + 1, "type": sub, "scenario": rng.choice(domain_list),
                       "style": rng.choice(STYLES), "length": rng.choice(LENGTHS),
                       "names": rng.sample(NAME_POOL, 2)} for i, sub in enumerate(chunk)],
        })
    return batches


STYLES = ["casual and quick", "polite and professional", "terse, few words", "chatty and rambling",
          "tired at the end of the day", "in a hurry while walking", "a non-native English speaker using simple words",
          "a teenager texting a friend", "a manager dictating to the team", "an older speaker, formal wording"]
LENGTHS = ["one short sentence", "one long sentence", "two sentences", "three sentences"]
NAME_POOL = ("Aiko Bongani Chiara Dmitri Esperanza Fatima Gaurav Hyun Ingrid Javier Kalani Lars Mei Nkechi Olu "
             "Paulo Qiu Rania Siddharth Tamsin Ugo Valentina Wanjiru Xavier Yusuf Zara Anouk Bilal Catalina Dev "
             "Emre Freya Gideon Hoang Isla Joaquin Keziah Lior Malia Nikhil Oksana Pedro Rhiannon Soren Tavita "
             "Ulla Vikram Wiremu Ximena Yasmin Zeynep Adebayo Beatriz Cormac Dalia Eitan Folake Gwen Haruto").split()


def user_message(batch, split):
    lines = ["Write these items. Each item's type description says what may change."]
    for item in batch["items"]:
        hint = ""
        if "style" in item:
            hint = (f' Speaker: {item["style"]}; length: {item["length"]}; if people are named, '
                    f'prefer {item["names"][0]} or {item["names"][1]}.')
        lines.append(f'{item["n"]}. type={item["type"]}; scenario: {item["scenario"]}. {TYPES[item["type"]]}{hint}')
    if split == "test":
        lines.append("For every correction, signal it with one of these phrases: " + ", ".join(TEST_MARKERS) + ".")
    else:
        lines.append("Never use these phrases: " + ", ".join(TEST_MARKERS) + ".")
        lines.append("Never use these words: " + ", ".join(HELDOUT_TERMS) + ".")
    return "\n".join(lines)


def fetch_batch(args, key, model, messages):
    """Request one batch; ask again when the answer is not parseable JSON with cases."""
    for attempt in range(3):
        content, used = call_with_retries(args, key, model, messages)
        try:
            if parse_cases(content):
                return content, used
        except (json.JSONDecodeError, ValueError):
            pass
    raise RuntimeError("no parseable cases after 3 attempts")


def run_split(args, key, split, counts, domains, model, rng, round_no=0):
    cache = args.cache / f"{split}.responses.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["id"]] = row
    batches = plan_batches(split, counts, domains, rng, args.batch_size, round_no)
    todo = [b for b in batches if b["id"] not in done]
    print(f"{split} round {round_no}: {len(batches)} batches, {len(todo)} to request with {model}", flush=True)
    usage = Counter()
    with ThreadPoolExecutor(args.workers) as pool, cache.open("a", encoding="utf-8") as sink:
        futures = {
            pool.submit(fetch_batch, args, key, model, [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_message(b, split)},
            ]): b for b in todo
        }
        for count, future in enumerate(as_completed(futures), 1):
            batch = futures[future]
            try:
                content, used = future.result()
            except Exception as error:  # keep going; a rerun retries missing batches
                print(f"  {batch['id']} failed: {str(error)[:200]}", flush=True)
                continue
            usage.update({k: v for k, v in used.items() if isinstance(v, int)})
            row = {"id": batch["id"], "model": model, "items": batch["items"], "content": content}
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            done[batch["id"]] = row
            if count % 25 == 0:
                print(f"  {count}/{len(todo)} batches, tokens so far {dict(usage)}", flush=True)
    return [done[b["id"]] for b in batches if b["id"] in done], usage


SPLIT_OF = {"sft": "train", "grpo": "train", "rl": "train", "hdev": "dev", "dpo": "train", "test2": "test"}
FAMILY_PREFIX = {"dev": "dev-", "test": "test-", "rl": "rl-", "hdev": "hdev-", "dpo": "dpo-", "test2": "test2-"}


def build_cases(split, rows, seen, rng):
    cases, rejected = [], Counter()
    for row in rows:
        types = {item["n"]: item for item in row["items"]}
        try:
            generated = parse_cases(row["content"])
        except (json.JSONDecodeError, ValueError):
            rejected["unparseable batch"] += len(types)
            continue
        for item in generated:
            spec = types.get(item.get("n")) if isinstance(item, dict) else None
            if not spec:
                rejected["unknown item"] += 1
                continue
            case, reason = check(item, spec["type"], split)
            if reason:
                rejected[reason] += 1
                continue
            case["raw"] = recognizer_style(case["raw"], rng)
            case["target"] = editor_ready(case["target"])
            key = tuple(normalize(case["raw"]))
            if key in seen:
                rejected["duplicate transcript"] += 1
                continue
            if score(case, case["target"])["accepted"] is not True:
                rejected["target fails scorer format"] += 1
                continue
            seen.add(key)
            scenario = spec["scenario"]
            case.update({
                "id": f"llm-{split}-{len(cases) + 1:05d}", "split": SPLIT_OF.get(split, split),
                "family": "llm-" + FAMILY_PREFIX.get(split, "") + re.sub(r"\W+", "-", scenario.lower()).strip("-"),
                "origin": f"llm_{row['model']}", "scenario": scenario,
                "facts": {"final": item.get("final_facts"), "superseded": item.get("superseded")},
            })
            if spec.get("pair"):
                case["bundle"] = spec["pair"]
            if spec.get("marker"):
                case["marker"] = spec["marker"]
            if isinstance(item.get("wrong"), str) and item["wrong"].strip():
                case["wrong"] = tidy(item["wrong"]).strip()
            cases.append(case)
    return cases, rejected


VERIFY_SYSTEM = """You audit labels for a dictation cleanup dataset. A speech-to-text model produced the
transcript; the proposed text is what the speaker supposedly meant to type. Answer ok=true only if ALL hold:
1. The transcript is plausible spoken English for one dictated message.
2. If the type is a correction: the speaker clearly and explicitly corrects themselves (not narrated history,
   not a list of options, not a quote), and the proposed text applies exactly that correction.
3. If the type is not a correction: the speaker does not correct themselves, and the proposed text keeps every
   option, quotation, hedge, negation and earlier plan.
4. The proposed text only removes fillers, repeated or abandoned starts, and abandoned values. It does not
   paraphrase, add words, or drop other content. Capitalization and punctuation may differ; spoken quote
   markers may become quotation marks.
Return JSON: {"verdicts": [{"n": <item number>, "ok": true or false, "reason": "<few words>"}]}"""
VERIFY_TYPE = {"repair": "correction", "filler": "filler removal only", "clean": "clean speech, no change"}


def verify_cases(args, key, model, split, cases):
    """Keep only cases an independent model agrees are labelled correctly. Verdicts are cached."""
    import hashlib
    cache = args.cache / f"{split}.verdicts.{model.replace('/', '_')}.jsonl"
    verdicts = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            verdicts[row["hash"]] = row
    digest = lambda case: hashlib.sha1((case["raw"] + "\x00" + case["target"]).encode()).hexdigest()
    todo = [case for case in cases if digest(case) not in verdicts]
    batches = [todo[i:i + 12] for i in range(0, len(todo), 12)]
    print(f"{split}: verifying {len(todo)} cases with {model} in {len(batches)} batches", flush=True)

    def ask(batch):
        lines = []
        for n, case in enumerate(batch, 1):
            kind = VERIFY_TYPE.get(case["kind"], f"no correction ({case['subtype']})")
            lines.append(f"{n}. type: {kind}\n   transcript: {case['raw']}\n   proposed: {case['target']}")
        content, _ = call_with_retries(args, key, model, [
            {"role": "system", "content": VERIFY_SYSTEM}, {"role": "user", "content": "\n".join(lines)}],
            args.verify_extra_body)
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.S)
        data = json.loads(content[content.find("{"):])
        return batch, {v.get("n"): v for v in data.get("verdicts", []) if isinstance(v, dict)}

    with ThreadPoolExecutor(args.verify_workers) as pool, cache.open("a", encoding="utf-8") as sink:
        for future in as_completed([pool.submit(ask, b) for b in batches]):
            try:
                batch, answers = future.result()
            except Exception as error:
                print(f"  verification batch failed: {str(error)[:200]}", flush=True)
                continue
            for n, case in enumerate(batch, 1):
                answer = answers.get(n)
                if answer is None:
                    continue
                row = {"hash": digest(case), "ok": answer.get("ok") is True, "reason": str(answer.get("reason", ""))[:120]}
                verdicts[row["hash"]] = row
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
    kept, reasons = [], Counter()
    for case in cases:
        verdict = verdicts.get(digest(case))
        if verdict and verdict["ok"]:
            case["verified_by"] = case.get("verified_by", []) + [model]
            kept.append(case)
        else:
            reasons["no verdict" if verdict is None else "verifier rejected"] += 1
    return kept, reasons


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    cli.add_argument("--base-url", default=BASE_URL)
    cli.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    cli.add_argument("--model", default="deepseek-ai/DeepSeek-V4-Pro-0813")
    cli.add_argument("--test-model", default="moonshotai/Kimi-K3.1-Pro",
                     help="A different model for the test split, so test phrasing is not the training model's")
    cli.add_argument("--no-verify", action="store_true", help="Skip the independent second-model check")
    cli.add_argument("--verifier", default="zai-org/GLM-5.4", help="Checks every train and dev case")
    cli.add_argument("--overgen", type=float, default=1.15, help="Request this many items per missing case")
    cli.add_argument("--rounds", type=int, default=6, help="Top-up rounds per split")
    cli.add_argument("--test-verifiers", default="deepseek-ai/DeepSeek-V4-Pro-0813,zai-org/GLM-5.4",
                     help="Comma-separated models that must all accept each test case")
    cli.add_argument("--sft", type=int, default=6000)
    cli.add_argument("--grpo", type=int, default=1500)
    cli.add_argument("--dev", type=int, default=300)
    cli.add_argument("--test", type=int, default=400)
    cli.add_argument("--batch-size", type=int, default=8)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--temperature", type=float, default=0.9)
    cli.add_argument("--no-json-mode", action="store_true")
    cli.add_argument("--max-tokens", type=int, default=16000)
    cli.add_argument("--extra-body", help="JSON merged into each request, e.g. to turn off thinking: "
                     '{"chat_template_kwargs": {"enable_thinking": false}}')
    cli.add_argument("--verify-extra-body", help="Like --extra-body, for the verifier models")
    cli.add_argument("--verify-workers", type=int, default=16, help="Parallel verifier requests")
    cli.add_argument("--seed", type=int, default=20261212)
    cli.add_argument("--cache", type=Path, default=Path("runs/llm-cache-v2"))
    cli.add_argument("--out", type=Path, default=Path("data/llm"))
    cli.add_argument("--list-models", action="store_true")
    cli.add_argument("--dry-run", action="store_true", help="Print one request and exit without calling the API")
    args = cli.parse_args()

    rng = random.Random(args.seed)
    if args.dry_run:
        batch = plan_batches("sft", 16, TRAIN_DOMAINS, rng, args.batch_size)[0]
        print(SYSTEM, "\n---\n", user_message(batch, "sft"))
        return
    key = api_key(args.api_key_env)
    if not key:
        raise SystemExit(f"Set {args.api_key_env} in your environment first (the key is never stored or printed).")
    if args.list_models:
        request = urllib.request.Request(args.base_url.rstrip("/") + "/models",
                                         headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(request, timeout=60) as response:
            print("\n".join(sorted(m["id"] for m in json.load(response)["data"])))
        return

    authored = read_jsonl("data/seed.jsonl")
    seen = {tuple(normalize(case["raw"])) for case in authored}
    outputs, total_usage = {}, Counter()
    for split, total, domains, model in (
        ("sft", args.sft, TRAIN_DOMAINS, args.model), ("grpo", args.grpo, TRAIN_DOMAINS, args.model),
        ("dev", args.dev, DEV_DOMAINS, args.model), ("test", args.test, TEST_DOMAINS, args.test_model),
    ):
        if not total:
            continue
        quotas = scaled_quotas(total)
        cases, rejected = [], Counter()
        for round_no in range(args.rounds):
            have = Counter(case["subtype"] for case in cases)
            missing = {sub: quota - have[sub] for sub, quota in quotas.items() if quota > have[sub]}
            if not missing:
                break
            request = {sub: math.ceil(gap * args.overgen) for sub, gap in missing.items()}
            rows, usage = run_split(args, key, split, request, domains, model,
                                    random.Random(f"{args.seed}-{split}-{round_no}"), round_no)
            total_usage.update(usage)
            fresh, why = build_cases(split, rows, seen, random.Random(f"{args.seed}-{split}-style-{round_no}"))
            rejected.update(why)
            if not args.no_verify:
                # Another model family checks every case; the test split needs two to agree.
                verifiers = args.test_verifiers.split(",") if split == "test" else [args.verifier]
                for verifier in verifiers:
                    fresh, unverified = verify_cases(args, key, verifier, split, fresh)
                    rejected.update({f"{k} ({verifier.split('/')[-1]})": v for k, v in unverified.items()})
            cases += fresh
        kept, have = [], Counter()
        for case in cases:  # trim surplus so each type keeps its planned share
            if have[case["subtype"]] < quotas[case["subtype"]]:
                have[case["subtype"]] += 1
                kept.append(case)
        cases = kept
        for number, case in enumerate(cases, 1):
            case["id"] = f"llm-{split}-{number:05d}"
        outputs[split] = cases
        print(f"{split}: kept {len(cases)} of {total} requested; rejected {dict(rejected)}; "
              f"kinds {dict(Counter(c['kind'] for c in cases))}", flush=True)
    validate(authored + [case for cases in outputs.values() for case in cases])
    names = {"sft": "sft_train.jsonl", "grpo": "grpo_prompts_train.jsonl", "dev": "dev.jsonl", "test": "test.jsonl"}
    for split, cases in outputs.items():
        write_jsonl(args.out / names[split], cases)
    print(f"Wrote {args.out}; validated together with the authored cases.")
    report_cost(args, key)


def report_cost(args, key):
    """Print tokens and the dollar cost per model, using the endpoint's own price list."""
    prices = {}
    try:
        request = urllib.request.Request(args.base_url.rstrip("/") + "/models?verbose=true",
                                         headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(request, timeout=60) as response:
            prices = {m["id"]: m.get("pricing", {}) for m in json.load(response)["data"]}
    except Exception:
        pass
    total = 0.0
    for model, used in USAGE.items():
        price = prices.get(model, {})
        cost = used["prompt_tokens"] * float(price.get("prompt", 0)) + used["completion_tokens"] * float(price.get("completion", 0))
        total += cost
        print(f"  {model}: {used['prompt_tokens']:,} in, {used['completion_tokens']:,} out, ${cost:.2f}")
    print(f"  total this run: ${total:.2f} (cached batches cost nothing)")


if __name__ == "__main__":
    main()
