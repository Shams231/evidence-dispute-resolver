"""Fetch matching Arabic/English Wikipedia articles for each event.

For every row in data/events.csv we:
  1. fetch the English article (plain text, redirects resolved),
  2. read its inter-language link to find the Arabic article of the SAME topic,
  3. fetch the Arabic article,
  4. save both as JSON in data/raw/ with metadata (url, revision id, last edit time).

The last-edit timestamp is kept because the temporal-reasoning component needs it.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import requests

HEADERS = {"User-Agent": "EvidenceDisputeResolver/0.1 (university NLP project; contact: github.com/Shams231)"}
API = "https://{lang}.wikipedia.org/w/api.php"


def api_get(lang, params, retries=6):
    """GET with retry. On HTTP 429 (rate limit) wait as long as Wikipedia asks, then try again."""
    params = {**params, "format": "json", "formatversion": "2"}
    for attempt in range(retries):
        r = requests.get(API.format(lang=lang), params=params, headers=HEADERS, timeout=30)
        if r.status_code == 200:
            return r.json()
        retry_after = r.headers.get("Retry-After", "")
        wait = int(retry_after) if retry_after.isdigit() else 0
        wait = max(wait, 10 * (attempt + 1))  # 10s, 20s, 30s ...
        print(f"   (HTTP {r.status_code}, waiting {wait}s before retry {attempt + 1}/{retries - 1})")
        time.sleep(wait)
    r.raise_for_status()


def parse_page(resp):
    """Pull the single page out of an API response. Returns None if the page is missing."""
    pages = resp.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        return None
    return pages[0]


def fetch_article(lang, title):
    resp = api_get(lang, {
        "action": "query", "titles": title, "redirects": 1,
        "prop": "extracts|langlinks|revisions|info",
        "explaintext": 1, "exsectionformat": "plain",
        "lllang": "ar", "lllimit": 1,
        "rvprop": "ids|timestamp", "inprop": "url",
    })
    page = parse_page(resp)
    if page is None:
        return None
    rev = (page.get("revisions") or [{}])[0]
    langlinks = page.get("langlinks") or []
    return {
        "lang": lang,
        "title": page["title"],
        "url": page.get("fullurl"),
        "revid": rev.get("revid"),
        "last_edit": rev.get("timestamp"),
        "text": page.get("extract", ""),
        "ar_title": langlinks[0]["title"] if langlinks else None,
    }


def main(events_csv, out_dir, force=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    with open(events_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            eid = row["event_id"]
            if not force and (out / f"{eid}_en.json").exists() and (out / f"{eid}_ar.json").exists():
                print(f"[HAVE] {eid} already downloaded, skipping")
                report.append((eid, "ok", 0, 0))
                continue
            try:
                en = fetch_article("en", row["title_en"])
            except Exception as e:  # network error, bad JSON... don't stop the whole run
                print(f"[ERROR] {eid} {row['title_en']}: {type(e).__name__}: {e}")
                report.append((eid, "error", 0, 0))
                continue
            if en is None or not en["ar_title"]:
                print(f"[SKIP] {eid} {row['title_en']}: English page or Arabic link missing")
                report.append((eid, "missing", 0, 0))
                continue
            try:
                ar = fetch_article("ar", en["ar_title"])
            except Exception as e:
                print(f"[ERROR] {eid} (ar '{en['ar_title']}'): {type(e).__name__}: {e}")
                report.append((eid, "error", len(en["text"]), 0))
                continue
            if ar is None:
                print(f"[SKIP] {eid}: Arabic page '{en['ar_title']}' not found")
                report.append((eid, "missing_ar", len(en["text"]), 0))
                continue
            for art in (en, ar):
                art["event_id"] = eid
                art["event_title_en"] = row["title_en"]
                path = out / f"{eid}_{art['lang']}.json"
                path.write_text(json.dumps(art, ensure_ascii=False, indent=2), encoding="utf-8")
            report.append((eid, "ok", len(en["text"]), len(ar["text"])))
            print(f"[OK]   {eid} en={len(en['text']):>7} chars | ar={len(ar['text']):>7} chars | ar_title={ar['title']}")
            time.sleep(2)
    ok = sum(1 for r in report if r[1] == "ok")
    print(f"\nDone: {ok}/{len(report)} events fetched into {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--events", default="data/events.csv")
    p.add_argument("--out", default="data/raw")
    p.add_argument("--force", action="store_true", help="re-download events that already exist")
    a = p.parse_args()
    main(a.events, a.out, a.force)
