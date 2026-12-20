"""Stage B: for every kept claim, pool candidate passages and write the annotation sheet.

Pooling (like TREC): candidates come from several different retrievers so no single system's
bias decides what gets labelled:
  * BM25 over normalized text, all passages of the event (catches shared numbers/names),
  * dense multilingual search, OTHER language (cross-lingual evidence),
  * dense multilingual search, SAME language,
  * 1 random passage of the event (guarantees some clear negatives).
The passage the claim was taken from is always excluded. Row order is shuffled and the
retriever name is stored in a separate meta file so annotators are not influenced by it.
"""
import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from src.data.normalize_ar import normalize

KEEP = {"y", "yes", "1", "نعم", "ن"}


def tokens(text):
    return re.findall(r"\w+", text.lower())


def make_encoder(model_name="intfloat/multilingual-e5-small"):
    """Real encoder (lazy import so tests and the claims step don't need torch)."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)

    def encode(texts, kind):
        prefix = "query: " if kind == "query" else "passage: "
        return model.encode([prefix + t for t in texts], normalize_embeddings=True, batch_size=64, show_progress_bar=True)
    return encode


def pool_candidates(claim, claim_norm, event_rows, emb, q_vec, rng, k_bm25=3, k_cross=3, k_same=2):
    """Return {chunk_id: [retriever names]} for one claim. emb: chunk_id -> vector (or None)."""
    src = claim["source_chunk_id"]
    pool = [r for r in event_rows if r["chunk_id"] != src]
    if not pool:
        return {}
    found = defaultdict(list)
    bm25 = BM25Okapi([tokens(r["text_norm"]) for r in pool])
    scores = bm25.get_scores(tokens(claim_norm))
    for i in np.argsort(-scores)[:k_bm25]:
        if scores[i] > 0:
            found[pool[i]["chunk_id"]].append("bm25")
    if q_vec is not None:
        sims = np.array([float(np.dot(q_vec, emb[r["chunk_id"]])) for r in pool])
        for name, want_same, k in (("dense_cross", False, k_cross), ("dense_same", True, k_same)):
            idx = [i for i, r in enumerate(pool) if (r["lang"] == claim["claim_lang"]) == want_same]
            for i in sorted(idx, key=lambda i: -sims[i])[:k]:
                found[pool[i]["chunk_id"]].append(name)
    rest = [r["chunk_id"] for r in pool if r["chunk_id"] not in found]
    if rest:
        found[rng.choice(rest)].append("random")
    return found


def build(corpus_rows, claims, encode=None, seed=13, n_shared=30):
    rng = random.Random(seed)
    by_event = defaultdict(list)
    for r in corpus_rows:
        by_event[r["event_id"]].append(r)
    by_id = {r["chunk_id"]: r for r in corpus_rows}

    emb = {}
    if encode is not None:
        vecs = encode([r["text"] for r in corpus_rows], "passage")
        emb = {r["chunk_id"]: v for r, v in zip(corpus_rows, vecs)}

    kept = [c for c in claims if c["keep"].strip().lower() in KEEP]
    q_vecs = {}
    if encode is not None and kept:
        texts = [(c["claim"] or c["claim_draft"]).strip() for c in kept]
        q_vecs = {c["claim_id"]: v for c, v in zip(kept, encode(texts, "query"))}

    # assign annotators: shared claims (train events only) first, then alternate A/B
    train_claims = [c for c in kept if c["split"] == "train"]
    rng.shuffle(train_claims)
    assigned, shared_pairs = {}, 0
    pairs_per_claim = {}
    pair_rows, meta_rows = [], []
    for c in kept:
        text = (c["claim"] or c["claim_draft"]).strip()
        found = pool_candidates(c, normalize(text, c["claim_lang"]), by_event[c["event_id"]], emb,
                                q_vecs.get(c["claim_id"]), rng)
        ids = list(found)
        rng.shuffle(ids)                                   # hide retriever ranking
        pairs_per_claim[c["claim_id"]] = ids
        for j, cid in enumerate(ids):
            p = by_id[cid]
            pair_rows.append({"pair_id": f"{c['claim_id']}_{j:02d}", "event_id": c["event_id"], "split": c["split"],
                              "assigned_to": "", "claim": text, "claim_lang": c["claim_lang"],
                              "passage_chunk_id": cid, "passage_lang": p["lang"], "passage_section": p["section"],
                              "passage_url": p["url"], "passage_text": p["text"], "stance": "", "dispute_reason": "", "notes": ""})
            meta_rows.append({"pair_id": f"{c['claim_id']}_{j:02d}", "retrieved_by": "+".join(found[cid])})
    for c in train_claims:
        if shared_pairs >= n_shared:
            break
        assigned[c["claim_id"]] = "both"
        shared_pairs += len(pairs_per_claim[c["claim_id"]])
    for i, c in enumerate(kept):
        assigned.setdefault(c["claim_id"], "A" if i % 2 == 0 else "B")
    for r in pair_rows:
        r["assigned_to"] = assigned[r["pair_id"].rsplit("_", 1)[0]]
    return pair_rows, meta_rows


def main(corpus_path, claims_path, out_dir, use_dense, n_shared):
    corpus = [json.loads(l) for l in open(corpus_path, encoding="utf-8")]
    claims = list(csv.DictReader(open(claims_path, encoding="utf-8-sig")))
    encode = make_encoder() if use_dense else None
    pairs, meta = build(corpus, claims, encode, n_shared=n_shared)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("pairs.csv", pairs), ("pairs_meta.csv", meta)):
        with open(out / name, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    who = defaultdict(int)
    for r in pairs:
        who[r["assigned_to"]] += 1
    print(f"{len(pairs)} pairs from {len({r['claim'] for r in pairs})} claims -> {out}/pairs.csv   per annotator: {dict(who)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="data/processed/corpus.jsonl")
    p.add_argument("--claims", default="data/annotated/claims_draft.csv")
    p.add_argument("--out", default="data/annotated")
    p.add_argument("--no-dense", action="store_true", help="skip the multilingual encoder (BM25 + random only)")
    p.add_argument("--shared", type=int, default=30, help="approx. number of pairs both annotators label")
    a = p.parse_args()
    main(a.corpus, a.claims, a.out, not a.no_dense, a.shared)
