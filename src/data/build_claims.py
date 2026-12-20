"""Stage A: propose draft claims (sentences with numbers/dates) for annotators to review.

Annotators then keep/edit them in claims_draft.csv. Selection is deterministic and favours
sentences that contain a number AND an event-related keyword (killed, army, began, ...).
"""
import argparse
import csv
import re
from collections import defaultdict

import json
from pathlib import Path

from src.data.normalize_ar import normalize, normalize_arabic

PER_EVENT_LANG = 7
_NUMBER = re.compile(r"\b\d{3,4}\b|\b\d{1,3}(?:,\d{3})+\b|\b\d+(?:\.\d+)?\s*(?:million|thousand|billion|مليون|الف|مليار)")
_YEAR = re.compile(r"\b(?:1[0-9]{3}|20[0-2][0-9]|[3-9][0-9]{2})\b")
_SENT = re.compile(r"(?<=[.!?؟])\s+")
_ABBR_END = re.compile(r"(?:\b(?:[A-Z]\.){1,}|\b(?:St|Mr|Mrs|Dr|Gen|Col|Lt|Capt|Sgt|Maj|Adm|Gov|Prof|vs|No|Vol|ca|approx|Jr|Sr|Ft|Mt)\.)$")
_POP_CULTURE = re.compile(
    r"\b(?:film|movie|series|novel|documentary|video game|album|song|tv|television)\b|"
    + "|".join(normalize_arabic(w) for w in ["مسلسل", "فيلم", "رواية", "وثائقي", "لعبة", "أغنية", "برنامج"]),
    re.I)
_JUNK = re.compile(r"isbn|retrieved|pp\.|p\.\s*\d|doi:|ص\.\s*\d|استرجع", re.I)
KEYWORDS = {
    "en": ["killed", "died", "death", "casualt", "dead", "wounded", "soldiers", "troops", "army", "men ",
           "captured", "began", "started", "ended", "lasted", "built", "opened", "completed", "sentenced",
           "executed", "surrender", "besieg", "siege", "victory", "defeat", "displaced", "workers"],
    "ar": [normalize_arabic(k) for k in ["قتل", "مقتل", "ضحايا", "قتلى", "جرح", "جندي", "جنود", "مقاتل", "جيش",
           "بدأ", "بدأت", "انتهى", "انتهت", "استمر", "أعدم", "حكم", "افتتح", "بني", "حصار", "هزيمة",
           "انتصار", "استسلم", "أسر", "عامل", "عمال", "تهجير", "مهجر"]],
}


def split_sentences(text: str):
    """Sentence split that does not break after abbreviations such as 'U.S.' or 'St.'."""
    parts, out = _SENT.split(text), []
    for part in parts:
        if out and _ABBR_END.search(out[-1]):
            out[-1] += " " + part
        else:
            out.append(part)
    return [p.strip() for p in out if p.strip()]


def score_sentence(sentence: str, lang: str):
    """Return a score (higher = better draft claim) or None if the sentence is unusable."""
    n_words = len(sentence.split())
    if not 10 <= n_words <= 35 or _JUNK.search(sentence) or _ABBR_END.search(sentence):
        return None
    norm = normalize(sentence, lang)
    if _POP_CULTURE.search(norm):                       # films, series, novels: not about the event itself
        return None
    numbers = _NUMBER.findall(norm)
    if not numbers or len(numbers) > 6:
        return None
    kw = any(k in norm for k in KEYWORDS[lang])
    return min(len(numbers), 2) + (1.5 if kw else 0) + (0.5 if _YEAR.search(norm) else 0)


def draft_claims(corpus_rows, per_group=PER_EVENT_LANG):
    groups = defaultdict(list)
    for r in corpus_rows:
        if not r["has_number"]:
            continue
        for sent in split_sentences(r["text"]):
            sc = score_sentence(sent.strip(), r["lang"])
            if sc is not None:
                groups[(r["event_id"], r["lang"])].append((-sc, r["chunk_id"], r["section"], sent.strip()))
    out = []
    for (eid, lang), cands in sorted(groups.items()):
        cands.sort()
        used_chunks, sections, picked = set(), defaultdict(int), []
        for _, chunk, section, sent in cands:
            if chunk in used_chunks or sections[section] >= 2:
                continue
            used_chunks.add(chunk)
            sections[section] += 1
            picked.append((chunk, sent))
            if len(picked) == per_group:
                break
        for i, (chunk, sent) in enumerate(picked):
            out.append({"claim_id": f"{eid}_{lang}_{i:02d}", "event_id": eid, "claim_lang": lang,
                        "source_chunk_id": chunk, "claim_draft": sent, "claim": sent, "keep": "", "notes": ""})
    return out


def main(corpus_path, events_path, out_path, per_group):
    rows = [json.loads(l) for l in open(corpus_path, encoding="utf-8")]
    split = {r["event_id"]: r["split"] for r in csv.DictReader(open(events_path, encoding="utf-8"))}
    claims = draft_claims(rows, per_group)
    for c in claims:
        c["split"] = split.get(c["event_id"], "train")
    cols = ["claim_id", "event_id", "split", "claim_lang", "source_chunk_id", "claim_draft", "claim", "keep", "notes"]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(claims)
    print(f"{len(claims)} draft claims -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="data/processed/corpus.jsonl")
    p.add_argument("--events", default="data/events.csv")
    p.add_argument("--out", default="data/annotated/claims_draft.csv")
    p.add_argument("--per-group", type=int, default=PER_EVENT_LANG)
    a = p.parse_args()
    main(a.corpus, a.events, a.out, a.per_group)
