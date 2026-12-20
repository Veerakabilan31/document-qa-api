import os
import time
import uuid
from io import BytesIO
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from openai import AuthenticationError, OpenAI, RateLimitError
from pydantic import BaseModel, Field, StringConstraints
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

app = FastAPI(
    title="Document Q&A API (lightweight)",
    version="1.0",
    description="Upload a PDF, then ask questions. Retrieval uses TF-IDF (word matching), and answers come only from the document, with source passages and scores.",
)

MAX_UPLOAD_MB = 5
MAX_PAGES = 30
MAX_CHARS = 100_000
MAX_DOCS = 20
MAX_ASKS_PER_HOUR = 100
MIN_SCORE = 0.10
LLM_MODEL = "openai/gpt-oss-120b"

api_key = os.environ.get("GROQ_API_KEY")
client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1") if api_key else None

DOCS = {}
ASK_TIMES = []

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class AskRequest(BaseModel):
    doc_id: str
    question: Question
    top_k: int = Field(default=3, ge=1, le=5)


def make_chunks(text, size=800, overlap=150):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size - 100, end)
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if len(piece) > 50:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        while start < end and not text[start - 1].isspace():
            start += 1
    return chunks


def check_rate_limit():
    now = time.time()
    ASK_TIMES[:] = [t for t in ASK_TIMES if now - t < 3600]
    if len(ASK_TIMES) >= MAX_ASKS_PER_HOUR:
        raise HTTPException(status_code=429, detail="Hourly question limit reached. Please try again later.")
    ASK_TIMES.append(now)


@app.get("/")
def home():
    return {"status": "ok", "message": "Document Q&A API is running. See /docs"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "retrieval": "tf-idf",
        "llm_configured": client is not None,
        "documents_in_memory": len(DOCS),
    }


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files are accepted.")
    data = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File is larger than {MAX_UPLOAD_MB} MB.")
    try:
        reader = PdfReader(BytesIO(data))
        pages = [p.extract_text() or "" for p in reader.pages[:MAX_PAGES]]
    except Exception:
        raise HTTPException(status_code=422, detail="Could not read this PDF.")
    text = "\n".join(pages)[:MAX_CHARS]
    if len(text.strip()) < 100:
        raise HTTPException(status_code=422, detail="This PDF has almost no readable text. It may be a scan.")

    chunks = make_chunks(text)
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2))
    try:
        matrix = vectorizer.fit_transform(chunks)
    except ValueError:
        raise HTTPException(status_code=422, detail="Could not find enough meaningful words in this PDF.")

    while len(DOCS) >= MAX_DOCS:
        oldest = min(DOCS, key=lambda k: DOCS[k]["created"])
        del DOCS[oldest]

    doc_id = uuid.uuid4().hex[:12]
    DOCS[doc_id] = {"chunks": chunks, "vectorizer": vectorizer, "matrix": matrix, "created": time.time()}
    
    terms = vectorizer.get_feature_names_out()
    weights = matrix.sum(axis=0).A1
    top_terms = [str(terms[i]) for i in weights.argsort()[::-1][:12]]

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "pages_read": min(len(reader.pages), MAX_PAGES),
        "chunks": len(chunks),
        "top_terms": top_terms,
    }

@app.post("/ask")
def ask(req: AskRequest):
    doc = DOCS.get(req.doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Unknown doc_id. Upload the PDF again (documents are kept in memory only).")
    if client is None:
        raise HTTPException(status_code=503, detail="The LLM key is not configured on the server.")

    q_vec = doc["vectorizer"].transform([req.question])
    scores = (doc["matrix"] @ q_vec.T).toarray().ravel()
    order = scores.argsort()[::-1][:req.top_k]
    hits = [(float(scores[int(i)]), doc["chunks"][int(i)]) for i in order]
    used = [h for h in hits if h[0] >= MIN_SCORE]

    if not used:
        return {
            "answer": "I could not find anything relevant to this question in the document.",
            "used_llm": False,
            "best_score": round(hits[0][0], 3),
            "sources": [],
        }

    check_rate_limit()

    context = "\n\n".join(f"[Passage {n + 1}] {text}" for n, (score, text) in enumerate(used))
    system = (
        "You answer questions using ONLY the passages provided. "
        "If the answer is not in the passages, reply exactly: 'I could not find this in the document.' "
        "Mention which passage number you used. Keep the answer under 100 words."
    )
    user = f"Passages:\n{context}\n\nQuestion: {req.question}"
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL, max_tokens=300, temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
    except RateLimitError:
        raise HTTPException(status_code=429, detail="The free LLM service is rate-limited. Try again in a minute.")
    except AuthenticationError:
        raise HTTPException(status_code=502, detail="The server's LLM key was rejected.")
    except Exception:
        raise HTTPException(status_code=502, detail="The LLM service failed. Try again.")

    return {
        "answer": response.choices[0].message.content,
        "used_llm": True,
        "best_score": round(used[0][0], 3),
        "sources": [{"passage": n + 1, "score": round(s, 3), "text": t} for n, (s, t) in enumerate(used)],
    }