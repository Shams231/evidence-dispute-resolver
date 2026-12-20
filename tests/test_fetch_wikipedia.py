import json
from unittest.mock import patch

from src.data import fetch_wikipedia as fw


def fake_response(title, text, ar_title=None):
    page = {"title": title, "fullurl": f"https://x/{title}", "extract": text,
            "revisions": [{"revid": 1, "timestamp": "2025-01-01T00:00:00Z"}]}
    if ar_title:
        page["langlinks"] = [{"lang": "ar", "title": ar_title}]
    return {"query": {"pages": [page]}}


def test_fetch_article_parses_fields():
    with patch.object(fw, "api_get", return_value=fake_response("Battle of Hattin", "text", "معركة حطين")):
        a = fw.fetch_article("en", "Battle of Hattin")
    assert a["ar_title"] == "معركة حطين"
    assert a["last_edit"] == "2025-01-01T00:00:00Z"
    assert a["text"] == "text"


def test_missing_page_returns_none():
    with patch.object(fw, "api_get", return_value={"query": {"pages": [{"title": "X", "missing": True}]}}):
        assert fw.fetch_article("en", "X") is None


def test_main_writes_pair(tmp_path):
    csv_path = tmp_path / "e.csv"
    csv_path.write_text("event_id,title_en,category,expected_dispute\nE04,Battle of Hattin,medieval,real_conflict\n", encoding="utf-8")
    responses = [fake_response("Battle of Hattin", "en text", "معركة حطين"), fake_response("معركة حطين", "نص عربي")]
    with patch.object(fw, "api_get", side_effect=responses), patch.object(fw.time, "sleep"):
        fw.main(str(csv_path), str(tmp_path / "raw"))
    ar = json.loads((tmp_path / "raw" / "E04_ar.json").read_text(encoding="utf-8"))
    assert ar["text"] == "نص عربي" and ar["event_id"] == "E04"
