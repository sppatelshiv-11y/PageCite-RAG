# PDF Q&A Assistant: Page-Cited RAG

A complete native-Python RAG reference application for selectable-text PDFs. Upload a PDF, ask questions in English or Hindi, retrieve page-aware semantic matches, and return evidence with exact page citations. No LangChain or LlamaIndex.

The default pipeline is offline after the initial image build: multilingual MiniLM embeddings, extractive sentence selection, and local M2M100 machine translation for cross-language evidence. Optional OpenAI/Gemini providers generate grounded prose from retrieved passages and return verified source excerpts.

## Project structure

```text
pdf-qa-assistant/
├── app/
│   ├── main.py                 # FastAPI and middleware
│   ├── startup.py              # Startup readiness/migrations
│   ├── schemas.py
│   ├── api/                    # auth.py, documents.py, chat.py
│   ├── core/                   # config.py, security.py
│   ├── db/                     # models.py, database.py
│   ├── services/               # PDF processor, embeddings, vectors, RAG, translation
│   └── static/                 # index.html, styles.css, app.js
├── alembic/
│   ├── env.py
│   ├── script.py.mako
│   └── versions/0001_initial.py
├── eval/
│   ├── evaluate.py
│   ├── sample_questions.json
│   ├── sample.pdf
│   ├── results.json
│   └── smoke_test.py
├── tests/                      # API, PDF, JWT, RAG and isolation tests
├── alembic.ini
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

## Start with Docker

Prerequisites: Docker Desktop / Docker Engine with Compose v2, internet access for the first image and model downloads, and preferably 8 GB of available RAM and 8–12 GB of free disk. CPU-only Linux x86-64 containers are the tested dependency target; other architectures may need a different Torch wheel.

1. Extract the ZIP and open a terminal in the `pdf-qa-assistant` directory.
2. Optional: copy the sample environment file. No modifications or paid API keys are necessary for a local demo.

   macOS/Linux:
   ```sh
   cp .env.example .env
   ```

   Windows PowerShell:
   ```powershell
   Copy-Item .env.example .env
   ```

3. Build and start all three services:
   ```sh
   docker compose up --build -d
   docker compose ps
   docker compose logs -f api
   ```

   The old hyphenated equivalent is `docker-compose up --build` if legacy Compose is installed. Prefer modern `docker compose`.

   The first build downloads the CPU PyTorch wheel, ~470 MB embedding weights and a ~1.9 GB translation model; it may take several minutes or more depending on your connection. Subsequent starts reuse the image. Wait until the API starts and `docker compose ps` reports healthy. You can stop following logs with Ctrl+C without stopping the containers.

4. Open:
   - **Frontend:** http://localhost:8000
   - **Swagger:** http://localhost:8000/docs
   - **Health:** http://localhost:8000/health

PostgreSQL and ChromaDB are reachable only on the internal Compose network. The API listens on host loopback. PostgreSQL metadata, Chroma vectors, and the auto-generated JWT signing key persist in named volumes. Alembic migrations run automatically at startup.

## Two-minute demo (after services are healthy)

1. Open the frontend and register any valid demo email and a password of at least eight characters.
2. Upload `eval/sample.pdf` (the included fictional four-page handbook).
3. Ask: **How long do customers have to request a refund?**
4. Ask: **रिफंड का अनुरोध कितने दिनों में किया जा सकता है?**
5. Expected: evidence about 30 days, with Page 2 / पृष्ठ 2 and the original exact source snippet.
6. Ask: **What is the capital of Brazil?** Expected: explicit no-answer, empty citations.

For a live automated smoke test (creates two demo accounts and deletes the uploaded test PDF afterwards):

```sh
docker compose exec api python eval/smoke_test.py
```

The first inference can take a few seconds, depending on CPU. The first Hindi translation loads its cached model into RAM.

## API

| Method | Path | Authentication | Purpose |
|---|---|---|---|
| POST | /auth/register | None | Register account, return JWT + user fields |
| POST | /auth/login | None | JSON email/password -> JWT |
| POST | /auth/token | None | OAuth2 form login used by Swagger |
| GET | /auth/me | Bearer | Current user |
| POST | /documents/upload | Bearer | multipart PDF in field `file`; returns doc_id and ready status |
| GET | /documents | Bearer | List only your documents |
| GET | /documents/{doc_id} | Bearer | Get metadata for your document |
| DELETE | /documents/{doc_id} | Bearer | Delete vectors and SQL record |
| POST | /chat/ask | Bearer | Ask one PDF or all your ready PDFs |
| GET | /health | None | Database and vector-store readiness |

Swagger: select **Authorize**, enter your registered email in the username field and your password, then call /documents/upload and /chat/ask. All protected endpoints use the same OAuth2 bearer token dependency.

### cURL examples (Bash)

```sh
curl -X POST http://localhost:8000/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"email":"demo@example.com","password":"StrongPass123!"}'

# Login, save token (requires Python on host):
TOKEN=$(curl -s http://localhost:8000/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"email":"demo@example.com","password":"StrongPass123!"}' \
  | python -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')

curl -X POST http://localhost:8000/documents/upload \
  -H "Authorization: Bearer $TOKEN" -F 'file=@eval/sample.pdf'

curl -X POST http://localhost:8000/chat/ask \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"question":"How long do customers have to request a refund?","top_k":5}'
```

Use `curl.exe` instead of `curl` in Windows PowerShell, or use the frontend / Swagger (recommended). To query one document, add its returned `doc_id` string to the JSON request.

Example response shape (IDs and similarity are illustrative):

```json
{
  "answer":"Evidence from the document:\n\n“Customers can request a refund within 30 days of delivery for unopened products.” [Page 2]",
  "language":"en",
  "found_evidence":true,
  "citations":[
    {
      "doc_id":"6ac748c6-819c-4d19-8f25-1ae34706b244",
      "filename":"sample.pdf",
      "page_number":2,
      "snippet":"Customers can request a refund within 30 days of delivery for unopened products.",
      "score":0.72
    }
  ]
}
```

Scores are cosine similarity (1 - Chroma cosine distance), not calibrated probabilities. An explicit no-answer returns `found_evidence:false`, `citations:[]`, and a language-appropriate explanation.

## Architecture

```text
Browser / Swagger
    |
    v
FastAPI -> bcrypt + JWT -> PostgreSQL users
    |
    +-- upload -> reserve document row (processing)
    |              -> PyMuPDF page extraction
    |              -> per-page character sliding window
    |              -> embedding batches (MiniLM / OpenAI / Gemini)
    |              -> Chroma upserts
    |              -> SQL status ready
    |
    +-- ask -> SQL owned ready document IDs (active embedding space)
               -> embed query
               -> Chroma cosine search, user_id AND approved doc_id set
               -> validate returned metadata
               -> chunk threshold & context budget
               -> extractive sentence score / optional LLM JSON claims
               -> exact quote + source ID validation, page marker
               -> answer and citations
```

Blocking CPU and synchronous SDK / SQL operations run in FastAPI's worker-thread pool. The ASGI request middleware is asynchronous. Indexing is intentionally synchronous from the client's perspective: upload finishes when searchable. A bounded per-process semaphore, file-size / page / chunk budgets, document quota, bounded inference batches, question length and context limits contain resource use.

Each vector carries `user_id`, `doc_id`, `filename`, `page_number`, `chunk_index`, and page-relative character offsets. Windows never cross page boundaries, and blank pages keep their physical one-based PDF numbers. PDF printed page labels may differ. The original PDF is not saved; extracted chunks are persisted in Chroma.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| EMBEDDING_PROVIDER | local | local, openai, gemini |
| LOCAL_EMBEDDING_MODEL | sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | Local 384-dimensional model |
| ANSWER_PROVIDER | extractive | extractive, openai, gemini |
| CHUNK_SIZE / CHUNK_OVERLAP | 400 / 80 | Characters, not tokens |
| TOP_K | 5 | Number of nearest chunks, override per ask (1–20) |
| MIN_SIMILARITY | 0.42 | Minimum chunk cosine score |
| MIN_SENTENCE_SIMILARITY | 0.47 | Minimum sentence score in extractive mode |
| MAX_UPLOAD_MB / MAX_PAGES | 20 / 300 | PDF ingestion limits |
| ACCESS_TOKEN_MINUTES | 60 | JWT expiry |

See .env.example for all options. Local model and translation snapshots are pinned by revision, cached inside the Docker image, and used offline by default. For lengthy chunks, the embedder pools normalized sub-window vectors instead of silently truncating the source text.

For OpenAI embeddings and generative answers:
```dotenv
EMBEDDING_PROVIDER=openai
ANSWER_PROVIDER=openai
OPENAI_API_KEY=your-api-key
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4o-mini
```

Or for Gemini:
```dotenv
EMBEDDING_PROVIDER=gemini
ANSWER_PROVIDER=gemini
GEMINI_API_KEY=your-api-key
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_CHAT_MODEL=gemini-2.5-flash
```

Providers are independently configurable. Keep local embeddings and use only a generative provider if desired. Cloud modes send relevant text/questions to your configured provider and may cost money; verify its access, privacy terms and model availability. Configure real API keys only in your private .env file; never commit it. Apply changes with `docker compose up -d`.

Switching embedding provider, local revision, model name or OpenAI endpoint creates a distinct collection fingerprint. Vectors from incompatible spaces are never mixed: re-upload old PDFs to index them under the new model. In all-documents mode only ready documents using the active embedding configuration participate. Old documents can still be listed/deleted. Changing chunk size affects **new uploads only**; delete/re-upload old ones to compare chunking.

For a lean cloud build, set `PRELOAD_MODELS=0` and `HF_HUB_OFFLINE=0`, select both cloud providers, and rebuild. With omitted preload and local mode, model files download at first use into the container; use the default preloaded image for reliable offline demos.

## Evaluation

Run the real embedding/retrieval/answer pipeline on an isolated temporary Chroma database. The sample pages are rendered as a PDF and extracted via PyMuPDF, not passed directly into the chunker.

```sh
docker compose exec api python eval/evaluate.py
docker compose exec api python eval/evaluate.py --chunk-sizes 240 400 600 --top-k 1 3 5 --overlap 60
```

For a local run, `python eval/evaluate.py --json-output eval/results.json` saves detailed metrics and failed cases.

Metrics:
- **Page Recall@k:** fraction of answerable questions with at least one expected page among the raw top-k hits, before thresholding.
- **Citation Accuracy:** fraction of answerable questions with a nonempty found answer, all returned pages in the expected set, and exact snippets on those pages. An abstention on an answerable question counts as incorrect.
- **No-Answer Accuracy:** fraction of out-of-scope questions correctly abstained with no citations.

See VALIDATION.md for the executed checks and container-test limitation. The shipped run in `eval/results.json` uses 6 answerable and 4 unrelated questions. All 9 configurations scored 100% recall, 83.3% citation accuracy, and 100% no-answer accuracy. The one failed answer was a Hindi support-hours query despite retrieval of the correct page. This demonstrates that retrieval and answering are distinct. These tiny synthetic results are not a production benchmark; use a larger held-out dataset including semantically related unanswerable questions when calibrating thresholds.

## Tests (local development)

Python 3.11 or 3.12 recommended; use a clean environment. CPU PyTorch example for Linux x86-64 (Windows can use the corresponding CPU wheel):
```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.7.1+cpu"
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

PowerShell activation: `.\.venv\Scripts\Activate.ps1`. Unit/API tests use SQLite for the SQL session and real temporary persistent Chroma for vector operations, with deterministic embeddings for repeatability. The evaluation uses the real local models. Password, JWT, invalid PDF, page chunking, exact citations, threshold abstention, owner scoping, deletion, frontend and schema behavior are tested.

If running FastAPI outside Docker, start PostgreSQL/Chroma reachable from your host, set DATABASE_URL and CHROMA_HOST/PORT accordingly, then:
```sh
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```
Do not use Docker service hostnames from a host process. To allow local model downloads, leave HF_HUB_OFFLINE unset or set it to 0.

### Migrations / persistence

```sh
docker compose exec api alembic current
docker compose exec api alembic check
docker compose down
docker compose up -d
```

`docker compose down` preserves documents; `docker compose down -v` irreversibly deletes all local metadata, vectors, and the automatically generated JWT secret. Use it only to intentionally reset a demo.

## Security, limitations, and deployment

- JWTs are HS256 with validated issuer, audience, expiry, nbf, token type and a random persistent signing key by default. Passwords use bcrypt with explicit UTF-8 byte limits. Access tokens are kept in frontend memory (page reload requires login).
- All document operations use authenticated SQL ownership. Chroma retrieval filters user_id AND owned ready document IDs; hits are checked again. Foreign or nonexistent IDs both return 404. Databases are not exposed on host ports. Chroma itself is not a public/authenticated API; only the trusted application should reach it.
- Failed ingestions leave a failed SQL record, with best-effort vector cleanup; non-ready records cannot be retrieved. Single-replica startup marks interrupted processing rows failed. Deletion first hides SQL status, then removes matching vectors; retry DELETE if a vector-store error occurs. Cross-store writes are not a distributed transaction.
- Default offline answer mode is **extractive**, selecting a relevant sentence and returning an exact snippet. For cross-language queries it uses machine translation and identifies the rendered text as translated evidence; the citation always remains verbatim. Machine translation can mistranslate conditions or qualifiers (observed in the smoke test), and semantic ranking can make mistakes. Review the verbatim citation before relying on a translated claim. Hindi detection uses Devanagari script (Romanized Hinglish is not reliably identified).
- Optional LLM mode includes a system prompt treating questions and PDFs as untrusted content. It rejects invalid JSON, unknown source IDs, invented source quotes and mismatched output language and appends server-generated page markers. Quote validation proves the snippet exists, **not** that a generated claim is logically entailed. Similarity thresholds cannot prove a question is answerable, and prompt injection can still degrade output; neither mode is a guarantee against hallucinations or false abstention.
- Text extraction supports selectable text; image-only/scanned PDFs need OCR before ingestion. Multi-column PDF reading order and mixed-script/ligature text may be imperfect.
- This is a production-oriented **single-instance reference implementation**, not a fully hardened public SaaS. Before public exposure configure TLS/reverse proxy, strong PostgreSQL credentials and managed secrets, rate limits (especially login/registration), malware screening/sandboxing for untrusted PDF parsing, retention/backups, metrics, request timeouts and durable background ingestion workers. Migrations and recovery must be coordinated separately before deploying multiple replicas. Cloud LLM/embedding providers see the text you choose to transmit.
- Model licenses: verify the pinned Hugging Face model cards and dependency licenses for your deployment and any redistribution. Weights are downloaded during build, not redistributed in the source archive.

## Free public demo deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for the lightweight Render + Neon + Gemini configuration. The offline Docker Compose setup above remains unchanged.
