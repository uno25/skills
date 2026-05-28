#!/usr/bin/env python3
"""
analyze_transcript.py — quantitative layer for interview analysis.

Gives the report hard numbers instead of guesses: per-speaker talk share, turn
lengths, question counts, timing (when timestamps exist), frequency of pronoun /
modality / hedging / discourse-marker categories, the most frequent content
words, and counts of any custom terms you pass in.

This script does NOT judge. It feeds Claude accurate stats; Claude interprets.

USAGE
    python analyze_transcript.py TRANSCRIPT.txt [--lang ru|en|auto]
        [--json OUT.json] [--terms "фраза1,все так делают,на самом деле"] [--top 15]

--terms  Comma-separated words/phrases to count per speaker. Use it to put a
         number on specific оборотов и приёмы ("на самом деле", "честно говоря",
         "все так делают", a person's pet word). Phrases match as whole units.
--top    How many top content words to show per speaker (default 12).

INPUT FORMATS (auto-detected)
    1. Speaker-labeled lines (BEST):    Guest: It's complicated.
    2. Timestamped + speaker:           [00:12:34] Guest: It's complicated.
    3. WebVTT / SRT caption blocks (timing yes, speakers usually no).
    4. Plain prose, no labels (global stats only).
Minutes may exceed 99 (e.g. [237:23]) — long videos parse correctly.
"""

import argparse
import json
import re
import sys
from collections import OrderedDict, defaultdict, Counter

# --------------------------------------------------------------------------- #
# Lexicons. Single tokens match as whole words; multiword entries as phrases.  #
# Extend per language as needed (see references/lexicons.md).                  #
# --------------------------------------------------------------------------- #

LEXICONS = {
    "ru": {
        "first_singular": ["я", "меня", "мне", "мной", "мною", "мой", "моя", "моё",
                            "мое", "мои", "моего", "моей", "моих", "моим", "моими", "моём", "моем"],
        "first_plural": ["мы", "нас", "нам", "нами", "наш", "наша", "наше", "наши",
                         "нашего", "нашей", "наших", "нашим", "нашими", "нашем"],
        "third_person": ["они", "их", "им", "ими", "он", "она", "оно", "его", "её",
                         "ее", "ему", "ей"],
        "obligation": ["надо", "нужно", "должен", "должна", "должно", "должны",
                       "обязан", "обязана", "обязаны", "необходимо", "следует",
                       "нельзя", "требуется", "запретить", "отменить", "упразднить"],
        "hedging": ["возможно", "наверное", "наверно", "кажется", "вроде",
                    "скорее", "по-моему", "мне кажется", "может быть"],
        "discourse": ["ну", "вот", "типа", "короче", "смотри", "смотрите",
                      "знаешь", "знаете", "то есть", "как бы", "на самом деле",
                      "честно говоря", "в общем", "в принципе", "как-то",
                      "значит", "слушай", "понимаешь", "так сказать", "ну вот"],
        "negation": ["не", "нет", "ни", "никогда", "никто", "ничего", "никак"],
        "intensifier": ["очень", "абсолютно", "совершенно", "полностью",
                        "тотально", "крайне", "максимально", "реально", "прям", "прямо"],
        "question_words": ["почему", "зачем", "как", "что", "кто", "когда", "где",
                           "куда", "какой", "какая", "какие", "сколько", "разве", "неужели"],
    },
    "en": {
        "first_singular": ["i", "me", "my", "mine", "myself"],
        "first_plural": ["we", "us", "our", "ours", "ourselves"],
        "third_person": ["they", "them", "their", "theirs", "he", "she", "him",
                         "her", "his", "hers", "it", "its"],
        "obligation": ["must", "should", "ought", "need", "needs", "needed",
                       "have to", "has to", "had to", "supposed to", "required",
                       "ban", "abolish", "forbid"],
        "hedging": ["maybe", "perhaps", "probably", "i guess", "i think",
                    "seems", "somewhat", "more or less", "i suppose"],
        "discourse": ["like", "you know", "i mean", "basically", "sort of",
                      "kind of", "right", "actually", "literally", "honestly",
                      "well", "okay", "so"],
        "negation": ["not", "no", "never", "nothing", "nobody", "none", "n't"],
        "intensifier": ["very", "absolutely", "completely", "totally", "utterly",
                        "extremely", "really"],
        "question_words": ["why", "how", "what", "who", "when", "where", "which",
                           "whose", "whom"],
    },
}

# Stopwords for the "top content words" list — function words that would
# otherwise dominate. Pronouns/discourse are reported separately above.
STOPWORDS = {
    "ru": set("""и в во не на я что он с а как это по но они мы из у за от о то же бы
        к так вот ну да нет ты вы мне меня мой мы вас вам нам нас его её ее их там тут
        тогда уже ещё еще только если когда потому чтобы кто чей весь все всё этот эта
        эти тот та те был была было были есть быть будет будто или ли бы же ведь даже
        тоже также при про над под без через между для до или чем чём чтобы который
        которая которые я мы ты вы он она оно они себя свой своя своё свои там где
        очень просто типа короче смотри знаешь значит вообще конечно может можно надо
        нужно сейчас потом сам сама само сами этого этом этой этих том тем тех""".split()),
    "en": set("""the a an and or but if then so to of in on at for with from by as
        is are was were be been being have has had do does did i you he she it we they
        me him her us them my your his its our their this that these those there here
        what who when where which how not no yes just very really like you know i mean
        well okay so up out about into over than too can could would should will shall
        get got go going one also even still much many lot""".split()),
}

CYRILLIC = re.compile(r"[а-яёА-ЯЁ]")
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)  # word = letters only
# Speaker line: optional [m:ss] / [mmm:ss] / [h:mm:ss] prefix, then "Name:" text.
TS_RE = r"(?:\[?(?P<ts>\d{1,3}:\d{2}(?::\d{2})?(?:[.,]\d+)?)\]?\s*)?"
SPEAKER_RE = re.compile(rf"^\s*{TS_RE}(?P<spk>[^:\n]{{1,40}}?):\s+(?P<text>.+)$")
VTT_TS_RE = re.compile(r"(\d{2}:\d{2}:\d{2})[.,]\d+\s*-->\s*(\d{2}:\d{2}:\d{2})")


def detect_lang(text):
    return "ru" if len(CYRILLIC.findall(text)) > len(text) * 0.15 else "en"


def to_seconds(ts):
    if not ts:
        return None
    ts = ts.replace(",", ".")
    parts = ts.split(":")
    try:
        parts = [float(p) for p in parts]
    except ValueError:
        return None
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0]


def parse_transcript(raw):
    """Return (turns, has_speakers, has_time, total_duration)."""
    lines = raw.splitlines()

    if "-->" in raw:  # WebVTT / SRT
        turns = []
        cur_text, cur_start, cur_end = [], None, None
        for ln in lines:
            m = VTT_TS_RE.search(ln)
            if m:
                if cur_text:
                    turns.append({"speaker": None, "text": " ".join(cur_text),
                                  "start": cur_start, "end": cur_end})
                    cur_text = []
                cur_start, cur_end = to_seconds(m.group(1)), to_seconds(m.group(2))
            elif ln.strip() and not ln.strip().isdigit() and "WEBVTT" not in ln:
                cur_text.append(ln.strip())
        if cur_text:
            turns.append({"speaker": None, "text": " ".join(cur_text),
                          "start": cur_start, "end": cur_end})
        for t in turns:
            m = re.match(r"^([^:]{1,40}?):\s+(.+)$", t["text"])
            if m:
                t["speaker"], t["text"] = m.group(1).strip(), m.group(2).strip()
        has_speakers = any(t["speaker"] for t in turns)
        times = [t["end"] for t in turns if t["end"] is not None]
        starts = [t["start"] for t in turns if t["start"] is not None]
        dur = (max(times) - min(starts)) if times and starts else None
        return turns, has_speakers, True, dur

    turns = []
    for ln in lines:
        if not ln.strip():
            continue
        m = SPEAKER_RE.match(ln)
        if m:
            turns.append({"speaker": m.group("spk").strip(),
                          "text": m.group("text").strip(),
                          "start": to_seconds(m.group("ts")), "end": None})
        elif turns:
            turns[-1]["text"] += " " + ln.strip()
        else:
            turns.append({"speaker": None, "text": ln.strip(),
                          "start": None, "end": None})

    has_speakers = len({t["speaker"] for t in turns if t["speaker"]}) >= 2
    starts = [t["start"] for t in turns if t["start"] is not None]
    has_time = len(starts) > 0
    dur = (max(starts) - min(starts)) if len(starts) > 1 else None
    return turns, has_speakers, has_time, dur


def count_words(text):
    return len(WORD_RE.findall(text.lower()))


def count_questions(text, qwords):
    q = text.count("?")
    for seg in re.split(r"[.!\n]", text):
        seg = seg.strip().lower()
        if not seg or "?" in seg:
            continue
        first = WORD_RE.findall(seg)
        if first and first[0] in qwords:
            q += 1
    return q


def _phrase_count(low, phrase):
    return len(re.findall(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", low))


def category_counts(text, lex):
    tokens = Counter(WORD_RE.findall(text.lower()))
    low = " " + text.lower() + " "
    result = {}
    for cat, words in lex.items():
        if cat == "question_words":
            continue
        total = 0
        for w in words:
            if " " in w:
                total += _phrase_count(low, w)
            elif w == "n't":
                total += low.count("n't")
            else:
                total += tokens.get(w, 0)
        result[cat] = total
    return result


def top_words(text, stop, n):
    c = Counter(t for t in WORD_RE.findall(text.lower())
                if t not in stop and len(t) > 2)
    return c.most_common(n)


def count_terms(text, terms):
    """Count each term per speaker. A trailing '*' means prefix match, which
    catches Russian inflections: 'хайп*' -> хайп, хайпанула, хайпом, ..."""
    low = " " + text.lower() + " "
    out = {}
    for term in terms:
        t = term.lower().strip()
        if t.endswith("*"):
            stem = re.escape(t[:-1])
            out[term] = len(re.findall(r"(?<!\w)" + stem + r"[\w-]*", low))
        else:
            out[term] = _phrase_count(low, t)
    return out


def analyze(raw, lang, top_n=12, terms=None):
    if lang == "auto":
        lang = detect_lang(raw)
    lex = LEXICONS.get(lang, LEXICONS["en"])
    stop = STOPWORDS.get(lang, STOPWORDS["en"]) | set(
        w for w in lex["first_singular"] + lex["first_plural"]
        + lex["third_person"] + lex["discourse"] if " " not in w)
    qwords = set(lex["question_words"])
    terms = [t.strip() for t in (terms or []) if t.strip()]
    turns, has_speakers, has_time, duration = parse_transcript(raw)

    speakers = OrderedDict()
    texts = defaultdict(list)

    def bucket(name):
        if name not in speakers:
            speakers[name] = {"turns": 0, "words": 0, "questions": 0,
                              "longest_turn_words": 0, "time_seconds": 0.0,
                              "categories": defaultdict(int)}
        return speakers[name]

    for i, t in enumerate(turns):
        name = t["speaker"] or "UNLABELED"
        b = bucket(name)
        texts[name].append(t["text"])
        w = count_words(t["text"])
        b["turns"] += 1
        b["words"] += w
        b["longest_turn_words"] = max(b["longest_turn_words"], w)
        b["questions"] += count_questions(t["text"], qwords)
        for cat, c in category_counts(t["text"], lex).items():
            b["categories"][cat] += c
        if t.get("end") is not None and t.get("start") is not None:
            b["time_seconds"] += max(0.0, t["end"] - t["start"])
        elif t.get("start") is not None and i + 1 < len(turns) \
                and turns[i + 1].get("start") is not None:
            b["time_seconds"] += max(0.0, turns[i + 1]["start"] - t["start"])

    total_words = sum(s["words"] for s in speakers.values()) or 1
    total_time = sum(s["time_seconds"] for s in speakers.values())

    out = {"language": lang, "has_speaker_labels": has_speakers,
           "has_timestamps": has_time,
           "duration_seconds": round(duration, 1) if duration else None,
           "total_words": total_words, "total_turns": len(turns), "speakers": {}}

    for name, s in speakers.items():
        cats = dict(s["categories"])
        joined = " ".join(texts[name])
        per_1000 = {k: round(v / s["words"] * 1000, 1) if s["words"] else 0
                    for k, v in cats.items()}
        out["speakers"][name] = {
            "turns": s["turns"],
            "words": s["words"],
            "word_share_pct": round(s["words"] / total_words * 100, 1),
            "avg_words_per_turn": round(s["words"] / s["turns"], 1) if s["turns"] else 0,
            "longest_turn_words": s["longest_turn_words"],
            "questions_asked": s["questions"],
            "time_seconds": round(s["time_seconds"], 1) if s["time_seconds"] else None,
            "time_share_pct": round(s["time_seconds"] / total_time * 100, 1) if total_time else None,
            "category_counts": cats,
            "category_per_1000_words": per_1000,
            "top_words": top_words(joined, stop, top_n),
            "custom_terms": count_terms(joined, terms) if terms else {},
        }
    return out


def fmt_time(sec):
    if not sec:
        return "n/a"
    sec = int(sec)
    return f"{sec // 60}m{sec % 60:02d}s"


def human_summary(d):
    L = ["=" * 64,
         "QUANTITATIVE SUMMARY  (put these numbers into the report)",
         "=" * 64,
         f"Language: {d['language']}   "
         f"Speakers: {'yes' if d['has_speaker_labels'] else 'NO (no per-speaker split)'}   "
         f"Timestamps: {'yes' if d['has_timestamps'] else 'no'}"]
    if d["duration_seconds"]:
        L.append(f"Duration: {fmt_time(d['duration_seconds'])}   "
                 f"Total words: {d['total_words']}   Turns: {d['total_turns']}")
    else:
        L.append(f"Total words: {d['total_words']}   Turns: {d['total_turns']}")
    L.append("")
    for name, s in d["speakers"].items():
        L.append(f"--- {name} ---")
        share = f"{s['word_share_pct']}% words"
        if s["time_share_pct"] is not None:
            share += f", {s['time_share_pct']}% time ({fmt_time(s['time_seconds'])})"
        L.append(f"  Talk share : {share}")
        L.append(f"  Turns      : {s['turns']}, avg {s['avg_words_per_turn']} w/turn, "
                 f"longest {s['longest_turn_words']} w")
        L.append(f"  Questions  : {s['questions_asked']}")
        c, r = s["category_counts"], s["category_per_1000_words"]
        L.append("  Word categories (count | per-1000-words):")
        for cat in ["first_singular", "first_plural", "third_person", "obligation",
                    "hedging", "discourse", "negation", "intensifier"]:
            if cat in c:
                L.append(f"    {cat:<15} {c[cat]:>5}  |  {r[cat]}")
        tw = ", ".join(f"{w}×{n}" for w, n in s["top_words"])
        L.append(f"  Top content words: {tw}")
        if s["custom_terms"]:
            ct = ", ".join(f'"{t}"×{n}' for t, n in s["custom_terms"].items())
            L.append(f"  Custom terms     : {ct}")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="Quantitative interview transcript analysis")
    ap.add_argument("transcript")
    ap.add_argument("--lang", default="auto", choices=["auto", "ru", "en"])
    ap.add_argument("--json")
    ap.add_argument("--terms", default="", help="comma-separated words/phrases to count")
    ap.add_argument("--top", type=int, default=12, help="top content words per speaker")
    args = ap.parse_args()

    try:
        raw = open(args.transcript, encoding="utf-8").read()
    except FileNotFoundError:
        print(f"File not found: {args.transcript}", file=sys.stderr)
        sys.exit(1)
    if not raw.strip():
        print("Transcript is empty.", file=sys.stderr)
        sys.exit(1)

    terms = args.terms.split(",") if args.terms else []
    result = analyze(raw, args.lang, top_n=args.top, terms=terms)
    print(human_summary(result))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\nFull JSON written to: {args.json}")


if __name__ == "__main__":
    main()
