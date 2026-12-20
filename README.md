# Document Q&A API

Upload a PDF, then ask questions. Answers come only from the document, with the source passages and scores returned so they can be checked.

**Live API (free tier, may take about a minute to wake up):** https://document-qa-api-5km8.onrender.com/docs

## Endpoints
| Method | Path | What it does |
|---|---|---|
| POST | /upload | Upload a PDF (max 5 MB, 30 pages). Returns a doc_id and the document's top terms |
| POST | /ask | Ask a question about an uploaded document |
| GET | /health | Status check |
| GET | /docs | Interactive documentation |

## How it works (RAG)
1. The PDF is cut into overlapping chunks of about 800 characters, split at word boundaries
2. TF-IDF turns each chunk into weighted word counts (rare words count for more than common ones)
3. The question is scored against every chunk with cosine similarity
4. Chunks below a minimum score are dropped. If none remain, the LLM is not called
5. The best chunks go to an LLM (Groq, llama-3.1-8b-instant) with the instruction to answer ONLY from them
6. The response includes the answer, the sources and their scores

## Design decisions
- **TF-IDF instead of neural embeddings.** My first version used sentence embeddings (as in my Day 8 and 9 projects), but that needs PyTorch, which is too heavy for a free host with a small memory limit. TF-IDF needs only scikit-learn.
- **The trade-off:** TF-IDF matches words, not meaning. "I want my money back" will not find "refund policy". Broad questions ("what is this about?") and typos return nothing, so the upload response includes the document's top terms as hints.
- **Two layers against off-topic questions:** a score threshold (0.10), then a grounding prompt. In a small test, "Who won the cricket world cup?" scored 0.083 only because of one shared word ("world"), and the threshold blocked it. At the earlier 0.08 setting, the LLM answered "I could not find this in the document", so the second layer worked.
- **Threshold calibration:** questions about the document scored 0.112 to 0.156, unrelated ones scored 0.0 to 0.083. The test used a tiny document, so 0.10 is a starting value and not a proven one.

## Safety limits
- PDF only, 5 MB, 30 pages, 100,000 characters, 300 characters per question
- 100 LLM questions per hour for the whole service (a global cap that protects the free API quota)
- At most 20 documents held in memory; the oldest is discarded first
- Clear HTTP errors: 404 unknown document, 413 too big, 415 wrong file type, 422 unreadable or invalid input, 429 rate limited
- The API key is an environment variable, never in the code or the image

## Docker
The Dockerfile uses python:3.10-slim, runs as a non-root user, copies requirements.txt before the code so dependency installs are cached, and reads the port from the PORT environment variable.

## Limitations
- Documents are kept in memory only: they disappear when the free instance sleeps or restarts, and you must upload again
- The free instance sleeps when idle, so the first request can be slow
- No authentication, and no per-user rate limit
- Scanned PDFs (pictures of text) cannot be read, and tables may be extracted badly
- A small LLM can still make mistakes, so check the returned sources
- Passages are sent to a free third-party LLM service, so do not upload private documents

## Run locally
```
pip install -r requirements.txt
set GROQ_API_KEY=your_key
uvicorn main:app --reload
```

## Tools
Python, FastAPI, Pydantic, scikit-learn (TF-IDF), pypdf, Groq API, Docker, Render
