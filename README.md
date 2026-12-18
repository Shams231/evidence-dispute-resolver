# Multilingual Evidence Dispute Resolver

Given a claim about a historical event (Arabic or English), the system retrieves evidence from Arabic and English sources, labels each passage as **supports / refutes / not enough info**, and explains **why** sources disagree: translation, time, scope, or a real conflict.

> Research assistant only. It shows what sources say; it does not decide what is true.

## Research question
Can we automatically separate real conflicts from apparent ones caused by translation, time, or scope? See `docs/PROJECT_SCOPE.md`.

## Structure
```
data/          raw / processed / annotated data
src/           data, retrieval, stance, checker, pipeline
notebooks/     Colab notebooks (experiments and training)
app/           demo interface
docs/          scope, annotation guideline, report
experiments/   saved results
```

## Running on Google Colab
```python
!git clone https://github.com/<your-username>/evidence-dispute-resolver.git
%cd evidence-dispute-resolver
!pip install -r requirements.txt
```
Store large data and model checkpoints on Google Drive, not inside the Colab session.

## Status
- [x] Phase 0: scope and repo setup
- [ ] Phase 1: data and annotation
- [ ] Phase 2: retrieval
- [ ] Phase 3: stance model
- [ ] Phase 4: checker, temporal reasoning
- [ ] Phase 5: demo app
- [ ] Phase 6: evaluation and ablations
- [ ] Phase 7: report and slides
