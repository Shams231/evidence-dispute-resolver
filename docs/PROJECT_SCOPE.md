# PROJECT_SCOPE — Multilingual Evidence Dispute Resolver

## 1. Research Question

> Can we automatically distinguish a **real conflict** between two sources from an **apparent conflict** caused by translation, time, or differing scope/context?

Every component (retrieval, stance model, number/translation checker, temporal reasoning) exists to serve this question. If a component does not serve it, we do not build it.

## 2. What the system does

Input: a **claim** (Arabic or English) about a historical event (date, count, place, duration).

Output:
1. Retrieved evidence passages from Arabic and English sources (with source, language, date, URL).
2. A **stance** per passage: `supports` / `refutes` / `not_enough_info`.
3. A **dispute reason** when sources disagree: `translation` / `temporal` / `scope` / `real_conflict` / `none`.
4. A final summary that **abstains** ("not enough evidence") when evidence is weak.

The system reports **what each source says**. It never claims to establish absolute truth.

## 3. In scope / Out of scope

| In scope | Out of scope |
|---|---|
| Numeric and date claims about **historical events** (dates, casualty/participant counts, durations, locations) | Opinions, political stances, value judgments |
| Modern Standard Arabic + English | Dialects, third languages |
| 15–20 specific events/topics | "Any topic in the world" |
| 3-way stance + dispute-reason label | Judging absolute truth |
| Wikipedia (ar/en) + Wikidata as main sources | Paywalled or non-permitted sources |

## 4. Data plan

- **Sources:** Arabic and English Wikipedia articles for the same events; Wikidata for entity alignment.
- **Unit:** passage (paragraph-level chunk) with metadata: `source`, `lang`, `date`, `title`, `url`, `event_id`.
- **Evaluation set (hand-annotated):** (claim, passage, stance, dispute_reason) tuples.
- **Splits:** train / dev / test, split **by event** (not randomly) to avoid leakage. Test set is touched once, at the end.

## 5. Components

1. Corpus builder + Arabic normalization (keep numbers and negation intact).
2. Retrieval: BM25 vs multilingual dense (e5 / BGE-M3) vs hybrid + re-ranker.
3. Stance model: zero-shot NLI baseline vs fine-tuned multilingual transformer.
4. Number / date / translation checker (rule-based extraction and comparison).
5. Temporal reasoning (prefer or flag older vs newer sources).
6. Abstention via calibrated thresholds.
7. Demo UI with evidence graph, quotes, timeline, human-review screen.

## 6. Metrics (fixed now, not changed after seeing results)

- Retrieval: Recall@k, MRR, nDCG; cross-lingual vs same-language.
- Stance: Macro-F1, per-class F1, confusion matrix, calibration (ECE).
- Dispute reason: Macro-F1.
- System: citation precision, unsupported-claim rate, abstention quality, latency.
- Baseline: LLM alone (no retrieval) vs our system on the same test set.

## 7. Responsible use

- Research assistant only. Output is evidence comparison, **not** a statement of truth.
- Every claim shown with its source and date.
- Low-confidence cases are routed to human review, not auto-decided.
- Respect Wikipedia/Wikidata licenses (CC BY-SA) and cite sources.

## 8. Definition of done

- [ ] Corpus + annotated evaluation set + annotation guideline
- [ ] Retrieval comparison table
- [ ] Stance model beats zero-shot baseline (measured on test)
- [ ] Number/translation checker with measured effect (ablation)
- [ ] Working demo
- [ ] Ablations + error analysis
- [ ] Report, slides, demo video
