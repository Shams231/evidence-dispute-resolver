import csv
import hashlib

import numpy as np

from src.data.build_claims import draft_claims, score_sentence
from src.data.build_pairs import build


def chunk(cid, event, lang, text, section="S"):
    return {"chunk_id": cid, "event_id": event, "lang": lang, "section": section, "text": text,
            "text_norm": text.lower(), "has_number": any(c.isdigit() for c in text), "url": "u", "title": "T", "last_edit": "x"}


def test_score_prefers_numbers_and_keywords():
    good = "The Muslim army of about 40000 soldiers besieged the city for six months in 1187 before it surrendered."
    bad = "The city is located near the river and has a long and complicated history of trade."
    assert score_sentence(good, "en") > 2
    assert score_sentence(bad, "en") is None
    assert score_sentence("See ISBN 978-3-16 retrieved 2010 and 1999 pp. 33 for the long list of sources here.", "en") is None


def test_arabic_sentence_with_indic_digits_scores():
    s = "بلغ عدد جنود الجيش المسلم نحو ٤٠٠٠٠ جندي وحاصروا المدينة ستة أشهر في سنة ١١٨٧ للميلاد."
    assert score_sentence(s, "ar") is not None


def test_draft_claims_one_per_passage_and_deterministic():
    s = "The army of 40000 soldiers besieged the city in 1187 and the defenders finally surrendered after a long siege."
    rows = [chunk(f"E01_en_{i:04d}", "E01", "en", s, section=f"S{i}") for i in range(10)]
    a, b = draft_claims(rows, per_group=4), draft_claims(rows, per_group=4)
    assert a == b and len(a) == 4 and len({c["source_chunk_id"] for c in a}) == 4


def fake_encode(texts, kind):
    out = []
    for t in texts:
        v = np.zeros(32)
        for w in t.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 32] += 1
        out.append(v / (np.linalg.norm(v) or 1))
    return np.array(out)


def test_build_pairs_excludes_source_assigns_and_hides_retriever():
    corpus = []
    for i in range(6):
        corpus.append(chunk(f"E01_en_{i:04d}", "E01", "en", f"Battle {i} soldiers killed in {1180 + i} near the lake"))
        corpus.append(chunk(f"E01_ar_{i:04d}", "E01", "ar", f"معركة {i} قتل جنود في {1180 + i} قرب البحيرة"))
    claims = [{"claim_id": f"E01_en_{i:02d}", "event_id": "E01", "split": "train", "claim_lang": "en",
               "source_chunk_id": f"E01_en_{i:04d}", "claim_draft": corpus[2 * i]["text"], "claim": "", "keep": "y", "notes": ""}
              for i in range(4)]
    claims.append({**claims[0], "claim_id": "E01_en_09", "keep": ""})          # not kept -> ignored
    pairs, meta = build(corpus, claims, fake_encode, n_shared=5)
    assert pairs and len(pairs) == len(meta)
    assert not any(p["passage_chunk_id"] == "E01_en_0000" and p["claim"] == corpus[0]["text"] for p in pairs)
    assert {p["assigned_to"] for p in pairs} <= {"A", "B", "both"} and any(p["assigned_to"] == "both" for p in pairs)
    assert all("retrieved_by" not in p for p in pairs) and all(m["retrieved_by"] for m in meta)
    assert any(p["passage_lang"] == "ar" for p in pairs)                        # cross-lingual candidates present


def test_split_sentences_keeps_us_abbreviation():
    from src.data.build_claims import split_sentences
    text = "The battalion estimated that 200 Iraqi soldiers were killed without a single U.S. Casualty was reported. Next sentence here."
    parts = split_sentences(text)
    assert len(parts) == 2 and parts[0].endswith("reported.")


def test_pop_culture_and_truncated_sentences_rejected():
    assert score_sentence("In 1995 an Egyptian television series told the story of the commander and the long battle there.", "en") is None
    assert score_sentence("الفرسان عام 1995 مسلسل مصري يحكي قصة حياة قطز وما دار من أحداث في معركة عين جالوت بطولة ممثلين.", "ar") is None
    assert score_sentence("The battalion estimated that 200 to 300 Iraqi soldiers were killed in 2003 without a single U.S.", "en") is None
