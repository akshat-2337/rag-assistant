"""Browser interface for the RAG assistant.

Run:  python -m uvicorn app:app --port 8000
Then open http://localhost:8000
"""

import os
import threading

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from pydantic import BaseModel

from main import (
    CHROMA_PATH,
    DATA_PATH,
    answer_question,
    embedding_function,
    load_documents,
    split_documents,
)

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

app = FastAPI(title="RAG Assistant")
db_lock = threading.Lock()

os.makedirs(DATA_PATH, exist_ok=True)
db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

# Index whatever is already in data/ if the database is empty (same as the CLI).
if not db.get(limit=1)["ids"]:
    docs = load_documents(DATA_PATH)
    if docs:
        db.add_documents(split_documents(docs))


def list_pdfs():
    return sorted(f for f in os.listdir(DATA_PATH) if f.lower().endswith(".pdf"))


def delete_chunks_for(filename):
    """Remove existing chunks of a file so re-uploading it doesn't duplicate them."""
    data = db.get(include=["metadatas"])
    ids = [
        id_
        for id_, meta in zip(data["ids"], data["metadatas"])
        if os.path.basename((meta or {}).get("source", "")) == filename
    ]
    if ids:
        db.delete(ids=ids)


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/files")
def files():
    return {"files": list_pdfs()}


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    filename = os.path.basename(file.filename or "")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")

    path = os.path.join(DATA_PATH, filename)
    with open(path, "wb") as out:
        out.write(file.file.read())

    try:
        chunks = split_documents(PyPDFLoader(path).load())
    except Exception as exc:
        os.remove(path)
        raise HTTPException(400, f"Could not read PDF: {exc}")

    if not chunks:
        os.remove(path)
        raise HTTPException(400, "No extractable text found in this PDF.")

    with db_lock:
        delete_chunks_for(filename)
        db.add_documents(chunks)

    return {"file": filename, "chunks": len(chunks), "files": list_pdfs()}


@app.delete("/api/files/{filename}")
def delete_file(filename: str):
    filename = os.path.basename(filename)
    path = os.path.join(DATA_PATH, filename)
    if not os.path.isfile(path):
        raise HTTPException(404, "File not found.")
    with db_lock:
        delete_chunks_for(filename)
    os.remove(path)
    return {"files": list_pdfs()}


@app.post("/api/chat")
def chat(req: ChatRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(400, "Question is empty.")
    return answer_question(question, db)
