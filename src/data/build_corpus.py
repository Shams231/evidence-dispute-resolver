"""Turn raw Wikipedia JSON files into a passage-level corpus (data/processed/corpus.jsonl).

Steps per article:
  1. split the plain text into lines; short lines without final punctuation are section headings,
  2. drop non-content sections (References, See also, المراجع ...),
  3. split paragraphs into sentences and pack them into passages of ~MIN_WORDS..MAX_WORDS words,
  4. attach metadata (event, language, url, last edit, section) + normalized text.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from src.data.normalize_ar import clean_whitespace, normalize

MIN_WORDS, MAX_WORDS = 40, 150
SKIP_SECTIONS = {
    "references", "see also", "external links", "further reading", "notes", "footnotes",
    "sources", "bibliography", "citations", "explanatory notes",
    "المراجع", "مراجع", "انظر أيضا", "انظر أيضاً", "وصلات خارجية", "روابط خارجية", "هوامش",
    "ملاحظات", "مصادر", "قراءة إضافية", "المصادر", "الهوامش", "ملحوظات",
}
_SENT_SPLIT = re.compile(r"(?<=[.!?؟])\s+")
_END_PUNCT = (".", "!", "?", "؟", ":", "؛", ";", "،", ",", ")")
_NUMBER = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]")


def is_heading(line: str) -> bool:
    return 0 < len(line) <= 80 and not line.endswith(_END_PUNCT)


def split_sections(text: str):
    """Yield (section_title, paragraph) pairs, skipping non-content sections."""
    section, skip = "Introduction", False
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if is_heading(line):
            section = line
            skip = line.lower().strip() in SKIP_SECTIONS
            continue
        if not skip:
            yield section, line


def pack_sentences(paragraph: str):
    """Group sentences of one paragraph into passages of MIN_WORDS..MAX_WORDS words."""
    sentences = [s for s in _SENT_SPLIT.split(paragraph) if s.strip()]
    passages, current, count = [], [], 0
    for s in sentences:
        w = len(s.split())
        if current and count + w > MAX_WORDS:
            passages.append(" ".join(current))
            current, count = [], 0
        current.append(s)
        count += w
    if current:
        passages.append(" ".join(current))
    return passages


def chunk_article(article: dict):
    chunks, buffer, buffer_section = [], [], None

    def flush():
        nonlocal buffer, buffer_section
        if buffer:
            chunks.append((buffer_section, " ".join(buffer)))
        buffer, buffer_section = [], None

    for section, paragraph in split_sections(article["text"]):
        if buffer and section != buffer_section:
            flush()                                  # never mix two sections in one passage
        for passage in pack_sentences(paragraph):
            words = len(passage.split())
            if buffer and len(" ".join(buffer).split()) + words > MAX_WORDS:
                flush()
            buffer.append(passage)
            buffer_section = section
            if len(" ".join(buffer).split()) >= MIN_WORDS:
                flush()
    flush()

    rows = []
    for i, (section, text) in enumerate(chunks):
        text = clean_whitespace(text)
        if len(text.split()) < 15:                   # too short to be useful evidence
            continue
        rows.append({
            "chunk_id": f"{article['event_id']}_{article['lang']}_{i:04d}",
            "event_id": article["event_id"],
            "lang": article["lang"],
            "title": article["title"],
            "url": article["url"],
            "last_edit": article["last_edit"],
            "section": section,
            "text": text,
            "text_norm": normalize(text, article["lang"]),
            "n_words": len(text.split()),
            "has_number": bool(_NUMBER.search(text)),
        })
    return rows


def main(raw_dir, out_path):
    stats = defaultdict(lambda: [0, 0])
    rows = []
    for f in sorted(Path(raw_dir).glob("*.json")):
        article = json.loads(f.read_text(encoding="utf-8"))
        chunks = chunk_article(article)
        rows.extend(chunks)
        key = (article["event_id"], article["lang"])
        stats[key] = [len(chunks), sum(c["has_number"] for c in chunks)]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{'event':<6}{'lang':<5}{'passages':>9}{'with numbers':>14}")
    for (eid, lang), (n, nn) in sorted(stats.items()):
        print(f"{eid:<6}{lang:<5}{n:>9}{nn:>14}")
    print(f"\nTotal passages: {len(rows)}  ->  {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data/processed/corpus.jsonl")
    a = p.parse_args()
    main(a.raw, a.out)
