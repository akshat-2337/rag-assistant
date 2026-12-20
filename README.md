# RAG Assistant

**Your documents. Your AI. Completely local.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6446?style=flat-square)

A privacy-focused PDF assistant powered by **Retrieval-Augmented Generation (RAG)**. Upload your documents, ask questions, and receive context-aware answers with page-level source references — all on your own machine.

No API keys. No cloud inference. No subscriptions.

## Features

- Chat with multiple PDF documents.
- Context-aware answers with source citations.
- Local LLM inference using Ollama.
- Persistent vector storage using ChromaDB.
- Minimal web interface and interactive CLI.
- Upload, remove, and index PDFs through the web interface.

## Tech Stack

| Component | Technology |
| --- | --- |
| Language | Python |
| RAG Framework | LangChain |
| LLM | Llama 3.2 (3B) via Ollama |
| Embeddings | HuggingFace MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Web Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Package Manager | uv |

## How It Works

```mermaid
flowchart LR
    A[PDFs] --> B[Text Chunks]
    B --> C[Embeddings]
    C --> D[(ChromaDB)]
    E[Question] --> F[Retrieval]
    D --> F
    F --> G[Local LLM]
    G --> H[Answer + Sources]
```

## Getting Started

**Prerequisites:** Python, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com/).

```bash
# Clone the repository
git clone https://github.com/akshat-2337/rag-assistant.git
cd rag-assistant

# Install dependencies
uv sync

# Download the local model
ollama pull llama3.2:3b
```

Ensure Ollama is running before launching the assistant. Internet access is required for the initial dependency and model downloads.

### Web Interface

```bash
uv run --with fastapi --with uvicorn --with python-multipart uvicorn app:app --port 8000
```

Open [localhost:8000](http://localhost:8000), upload a PDF, and start chatting.

### Terminal Interface

Place your PDFs inside the `data/` directory and run:

```bash
uv run main.py
```

Currently supports text-based PDFs; scanned PDFs require OCR, which is not included. For CLI document changes, rebuild the existing vector index.

---

Built by [Akshat Verma](https://github.com/akshat-2337).
