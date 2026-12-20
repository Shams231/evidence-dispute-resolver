import json

from src.data.build_corpus import chunk_article, is_heading, main, split_sections
from src.data.normalize_ar import normalize_arabic


def test_digits_and_tashkeel():
    assert normalize_arabic("عَدَدُ الجنود ٣٠٠٠٠٠ جندي") == "عدد الجنود 300000 جندي"
    assert normalize_arabic("٣٫٥ مليون") == "3.5 مليون"


def test_alef_and_ya_normalized():
    assert normalize_arabic("أمريكا إلى آخر") == "امريكا الي اخر"
    assert normalize_arabic("مصطفى") == "مصطفي"


def test_negation_and_numbers_preserved():
    out = normalize_arabic("لم يشارك الجيش ولا الأسطول، وليس هناك 12 قتيلاً")
    for w in ["لم", "ولا", "وليس", "12"]:
        assert w in out


def test_headings_and_skip_sections():
    text = "Background\nThe battle began in 636. It ended soon after the siege.\nReferences\nSmith, J. 1999. A book\nAftermath\nThe empire fell."
    pairs = list(split_sections(text))
    sections = [s for s, _ in pairs]
    assert "References" not in sections and "Aftermath" in sections
    assert is_heading("References") and not is_heading("This is a sentence.")


def _article(text, lang="en"):
    return {"event_id": "E99", "lang": lang, "title": "T", "url": "u", "last_edit": "2026-01-01", "text": text}


def test_chunk_sizes_and_metadata():
    sentence = "The army of 40000 men marched to the city in 1187 and fought a long battle there. "
    text = "Intro\n" + sentence * 30
    rows = chunk_article(_article(text))
    assert rows and all(15 <= r["n_words"] <= 200 for r in rows)
    assert rows[0]["chunk_id"].startswith("E99_en_") and rows[0]["has_number"]


def test_arabic_article_has_normalized_text():
    s = "بلغ عدد الجنود ٤٠٠٠٠ مقاتل وخاضوا معركة طويلة عند المدينة في سنة ١١٨٧ ميلادية بعد حصار شديد. "
    rows = chunk_article(_article("مقدمة\n" + s * 6, "ar"))
    assert rows and "40000" in rows[0]["text_norm"] and "٤٠٠٠٠" in rows[0]["text"]


def test_main_writes_jsonl(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "E99_en.json").write_text(json.dumps(_article("Intro\n" + "Many soldiers fought there in 1187 and lost badly. " * 20)))
    main(str(raw), str(tmp_path / "out" / "corpus.jsonl"))
    lines = (tmp_path / "out" / "corpus.jsonl").read_text().splitlines()
    assert lines and json.loads(lines[0])["event_id"] == "E99"
