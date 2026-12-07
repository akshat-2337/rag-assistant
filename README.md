# RAG Assistant

A fully local, privacy-friendly **PDF chat assistant** built with Retrieval-Augmented Generation (RAG). Drop PDFs into a folder, and ask questions about them from the terminal. Answers are grounded strictly in your documents, with page-level source citations.

No API keys. No cloud calls. Embeddings, vector store, and the LLM all run on your machine.

---

## Features

- **100% local**: HuggingFace embeddings + Ollama LLM, nothing leaves your machine
- **PDF ingestion** from a `data/` folder (every `*.pdf` is picked up)
- **Persistent vector store** with ChromaDB, so indexing happens once and reloads instantly after
- **Grounded answers**: the prompt forces the model to answer only from retrieved context, or say it couldn't find the answer
- **Source citations**: every answer prints the PDF file and page number of each retrieved chunk
- **Deterministic output**: `temperature=0` for consistent, repeatable answers
- Simple interactive CLI (type `exit` or `quit` to leave)

---

## Tech Stack

| Layer | Tool |
|---|---|
| Orchestration | [LangChain](https://python.langchain.com/) |
| PDF loading | `PyPDFLoader` via `DirectoryLoader` |
| Chunking | `RecursiveCharacterTextSplitter` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace) |
| Vector DB | [ChromaDB](https://www.trychroma.com/) (persistent, on disk) |
| LLM | `llama3.2:3b` served by [Ollama](https://ollama.com/) |
| Package manager | [uv](https://docs.astral.sh/uv/) |

---

## Project Structure

```
rag-assistant/
├── main.py            # Entire pipeline: ingest, index, retrieve, generate, CLI
├── app.py             # Web server: upload, delete, chat API
├── static/index.html  # Browser UI
├── data/              # Put your PDF files here
├── chroma_local/      # Persisted ChromaDB vector store (auto-generated)
├── pyproject.toml     # Project metadata and dependencies
├── uv.lock            # Locked dependency versions
├── .python-version    # Pinned Python version
└── README.md
```

---

## Pipeline Architecture

The system has two phases: a one-time **indexing phase** and a per-question **query phase**.

```mermaid
flowchart TD
    subgraph INDEX["Phase 1: Indexing (runs only if the DB is empty)"]
        A[PDFs in data/] --> B[DirectoryLoader + PyPDFLoader]
        B --> C[Page-level Documents<br/>text + source + page metadata]
        C --> D[RecursiveCharacterTextSplitter<br/>size 1000, overlap 200]
        D --> E[Chunks]
        E --> F[HuggingFace Embeddings<br/>all-MiniLM-L6-v2]
        F --> G[(ChromaDB<br/>chroma_local/)]
    end

    subgraph QUERY["Phase 2: Query (every question)"]
        Q[User question] --> R[Embed question<br/>same model]
        R --> S[Similarity search, top k = 3]
        G --> S
        S --> T[Join chunks into context]
        T --> U[Prompt template<br/>context + question]
        U --> V[Ollama: llama3.2:3b<br/>temperature 0]
        V --> W[Answer + sources<br/>file, page]
    end
```

### Phase 1: Indexing

1. **Load**: `DirectoryLoader` scans `data/` for `*.pdf` and uses `PyPDFLoader` to extract text. Each PDF page becomes one `Document` with metadata (`source` path and zero-indexed `page`).
2. **Split**: `RecursiveCharacterTextSplitter` breaks pages into chunks of **1000 characters** with **200 characters of overlap**. The overlap preserves context across chunk boundaries so sentences aren't cut off from their meaning. `add_start_index=True` stores each chunk's character offset in its metadata.
3. **Embed**: each chunk is converted to a vector using `all-MiniLM-L6-v2`, a small, fast sentence-embedding model that runs on CPU.
4. **Store**: vectors and metadata are saved into ChromaDB at `chroma_local/`. On later runs the app detects the existing store (`db.get(limit=1)`) and skips indexing.

### Phase 2: Query (retrieve, then generate)

1. **Retrieve**: the user's question is embedded with the same model, and ChromaDB returns the **top 3** most similar chunks (`similarity_search(k=3)`).
2. **Augment**: the chunk texts are joined with a `---` separator into a single context block and injected into the prompt template together with the question.
3. **Generate**: the prompt goes to `llama3.2:3b` via Ollama. The template instructs the model to use *only* the provided context and to say it couldn't find the answer in the PDFs otherwise.
4. **Cite**: the file name and page number (converted to 1-indexed) of each retrieved chunk are printed under **Sources**.

### Prompt Template

```text
Answer the question using only the context below.

Context:
{context}

Question:
{question}

If the answer is not present in the context,
say that you could not find the answer in the PDFs.

Give a clear and accurate explanation.
```

---

## Getting Started

### Prerequisites

- Python (version pinned in `.python-version`)
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [Ollama](https://ollama.com/download) installed and running

### 1. Clone the repo

```bash
git clone https://github.com/akshat-2337/rag-assistant.git
cd rag-assistant
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Pull the local LLM

```bash
ollama pull llama3.2:3b
```

Make sure the Ollama service is running (`ollama serve`, or the desktop app) before starting the assistant.

### 4. Add your PDFs

Place one or more PDF files inside the `data/` folder:

```
data/
├── lecture-notes.pdf
└── research-paper.pdf
```

### 5. Run

```bash
uv run main.py
```

The first run downloads the embedding model, indexes your PDFs, and saves the vector store. You should see:

```
Saved 142 chunks.

PDF Chat Assistant is ready!
Type 'exit' to quit.
```

Later runs print `Existing database loaded.` and start immediately.

### 6. Web interface (optional)

A minimal browser UI to upload PDFs and chat:

```bash
pip install fastapi uvicorn python-multipart
python -m uvicorn app:app --port 8000
```

Open http://localhost:8000. Uploaded PDFs are saved to `data/` and indexed right away (re-uploading a file replaces its old chunks), files can be removed with the × on their chip, and each answer lists its source file and page.

---

## Example Session

```
You: What is the main contribution of the paper?

Sources:
data/research-paper.pdf | Page 1
data/research-paper.pdf | Page 2
data/research-paper.pdf | Page 7

AI: The paper proposes ...
```

---

## Configuration

All settings are constants at the top of `main.py` or inline in the relevant function:

| Setting | Default | Where | Effect |
|---|---|---|---|
| `DATA_PATH` | `data/` | top of file | Folder scanned for PDFs |
| `CHROMA_PATH` | `chroma_local/` | top of file | Where the vector store is persisted |
| Embedding model | `all-MiniLM-L6-v2` | `HuggingFaceEmbeddings` | Swap for a larger model for better retrieval |
| LLM | `llama3.2:3b` | `ChatOllama` | Any model you've pulled with Ollama |
| `temperature` | `0` | `ChatOllama` | Higher means more varied answers |
| `chunk_size` | `1000` | text splitter | Characters per chunk |
| `chunk_overlap` | `200` | text splitter | Characters shared between neighbouring chunks |
| `k` | `3` | `similarity_search` | Number of chunks passed to the LLM |

---

## Re-indexing After Adding or Changing PDFs

The app only builds the index when the database is **empty**. If you add, remove, or replace PDFs later, delete the vector store so it gets rebuilt on the next run:

```bash
rm -rf chroma_local/
uv run main.py
```

(On Windows PowerShell: `Remove-Item -Recurse -Force chroma_local`)

---

## Known Limitations

- **No incremental indexing**: new PDFs are ignored until `chroma_local/` is deleted and rebuilt.
- **No conversation memory**: every question is answered independently, so follow-ups like "explain that more" won't work.
- **Text PDFs only**: scanned or image-only PDFs have no extractable text (the app prints `No extractable text found.`). OCR is not included.
- **Top-k without a score threshold**: it always returns 3 chunks even if they are only loosely relevant, so the prompt's "not found" instruction is what guards against off-topic answers.
- **Small model**: `llama3.2:3b` is fast and light, but may struggle with complex multi-step reasoning across many chunks.

---

## Roadmap Ideas

- [ ] Incremental ingestion (hash files, add only new ones)
- [ ] Conversation history / follow-up question rewriting
- [ ] Relevance score threshold and MMR retrieval
- [ ] Reranking step (cross-encoder) for better top-k quality
- [x] Web UI (FastAPI + plain HTML, see `app.py`)
- [ ] Support for `.txt`, `.docx`, and `.md` sources
- [ ] Evaluation set to measure retrieval and answer quality

---


---

## Author

**Akshat Verma**: [GitHub](https://github.com/akshat-2337)
