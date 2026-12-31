# Validation report

The project was executed with Python 3.12 and pinned application dependencies.

## Automated tests

```text
19 passed
```

Tests cover PDF validation, page-number preservation with blank pages, sliding window bounds, bcrypt, signed/expired/tampered JWTs, actual persistent Chroma owner/document filters, source-ID and exact quote validation, bilingual citation formatting, registration/login, upload, cross-user query/read/delete attempts, no-answer and deletion, the frontend route and OpenAPI schema.

## Real-service integration

A separate live PostgreSQL 16.2 server and ChromaDB 1.0.20 HTTP service were started and connected to the actual FastAPI application. Startup applied Alembic revision 0001_initial; `alembic check` reported no new upgrade operations. The included `eval/smoke_test.py` passed account registration/login, four-page PDF ingestion with the real multilingual model, English and Hindi Page 2 citations, unrelated-question abstention, owner isolation, and deletion. The Hindi machine translation gave the correct 30-day detail but mistranslated a qualifier; always inspect its original citation snippet. This is a known translation limitation.

## Evaluation (real local models)

See `eval/results.json` for all nine runs and failed cases. Six answerable and four unrelated questions were evaluated. Every tested configuration returned 100% Page Recall@k, 83.3% Citation Accuracy, and 100% No-Answer Accuracy. A Hindi support-hours question was rejected by the sentence similarity threshold despite correct page retrieval.

These metrics are on a tiny synthetic fixture only, and do not measure semantic entailment or translation fidelity. They should not be generalized.

## Container validation

Compose YAML parsed successfully; internal service URLs and port mappings were checked. Python files compiled and JavaScript passed syntax checking. Docker Engine was unavailable in the execution environment, so the actual image build and Compose startup could not be executed. The live integration exercise validated the corresponding application/database/vector components outside Docker. Optional cloud providers were not tested with real credentials.

See README for the single-instance deployment assumptions, model-download requirements, and public-deployment hardening steps.
