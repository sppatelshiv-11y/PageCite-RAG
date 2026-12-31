# PageCite — overview update (1.1)

This is a source-only patch for the already downloaded and running PDF Q&A Assistant project. It uses the existing PostgreSQL and ChromaDB data and the already built API image. No new model downloads or schema migrations are required.

## Install on your Windows PC

Download the update archive to your Downloads folder. In PowerShell run each line separately:

```powershell
cd "$HOME\Downloads\pdf-qa-assistant"
Expand-Archive -Path "$HOME\Downloads\PDF_QA_Assistant_Update.zip" -DestinationPath . -Force
docker build --pull=false -f Dockerfile.update -t pdf-qa-assistant-api:latest .
$env:APP_PORT = "8765"
docker compose up -d --no-build --no-deps --force-recreate api
docker compose ps
```

Use **Dockerfile.update**, not the original Dockerfile or docker compose up --build. The original build downloads model files; this update copies source code on top of the existing image with no package installation or model fetch. The update restarts only the API container; persistent data and embeddings are preserved. Changing code may log you out of the browser workspace; sign in again (do not register again). If your browser has cached the old UI use Ctrl+Shift+R.

## Test the previous failure

Open http://localhost:8765, sign in, select the Python notes PDF that was already uploaded, then send:

- whats content here
- What is this PDF about?
- summarize this document

Or click **Document overview**. The free offline mode shows sampled excerpts from the already indexed pages with page citations. It does not require a semantic query match for whole-document overview queries. For English overview of English PDFs, it also does not load the translation model or perform another embedding calculation.

Specific questions such as "What is Python?" remain semantic RAG queries with unchanged chunk and sentence thresholds. Questions unrelated to the documents still abstain. Do not use overview as proof that an unrelated question has an answer.

## Overview API

POST /chat/ask accepts an optional mode field: auto (default), question, or overview. Auto recognizes conservative full-question variants of broad PDF summary requests. Explicit overview browses sampled excerpts; explicit question forces similarity-based retrieval. Overview returns answer_mode=overview and null citation scores because there is no cosine similarity ranking. User ownership is verified in PostgreSQL and ChromaDB. Every citation remains a verbatim substring of a retrieved page chunk.

A single overview samples up to six excerpts across selected indexed pages (up to six documents with the default limit). Long PDFs and multi-document overviews are bounded samples rather than exhaustive summaries. Cross-language local extracts use the existing machine translation model and remain labelled as translated; original excerpts are preserved in citations.

## Optional natural-language answers

The app still defaults to local extractive responses, which are free and private to your computer. For more natural synthesized answers or summaries, configure the already-supported OpenAI/Gemini answer provider. For example, in the original .env set ANSWER_PROVIDER=gemini and GEMINI_API_KEY to your private valid key while keeping EMBEDDING_PROVIDER=local. Then recreate the API with docker compose up -d --no-build --no-deps --force-recreate api. Cloud providers receive retrieved PDF excerpts and questions and may incur charges. Do not commit the key or enable this setting for private documents without understanding that data transfer. Source-ID and exact quote validation remain in effect; no generated claim is guaranteed to be logically entailed.

## Validation

The update was tested locally using real ChromaDB 1.0.20, deterministic embeddings and HTTP API test clients. Tests include the exact reported query, broad vs specific intent classification, multiple sampled pages, no embedding invocation for overview, missing documents, explicit overview mode, citation score null, and cross-user isolation. The Docker Engine on the development machine was unavailable, so Dockerfile.update itself was not built there. The base Docker image was successfully built and used by you on Windows; the update only uses that existing image and copies source files. Optional external LLM providers were not tested using real API keys.

Final automated regression run: **39 passed**. This does not mean that 39 real PDF questions were answered correctly; these are software behavior and isolation tests.
