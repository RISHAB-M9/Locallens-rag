# LocalLens

**An offline, privacy-first Retrieval-Augmented Generation (RAG) assistant for question answering over PDF and text documents.**

LocalLens lets you ask questions in plain English and get answers grounded in your own documents. Everything runs on a local machine: no API keys, no cloud services, and no document data leaves the device.

---

## Highlights

- **Fully local pipeline:** document loading, embedding, vector search and answer generation all run on-device through Ollama.
- **Zero cost:** open-source models and libraries only. No paid APIs.
- **Grounded answers:** the model is instructed to answer strictly from retrieved context, and to reply "I don't know based on the provided documents" when the answer is not present.
- **Source transparency:** the Streamlit UI exposes the retrieved chunks and their metadata (source file, page number) for every answer, so each response can be verified.
- **Persistent vector store:** embeddings are stored in Chroma, so documents are indexed once and reused.
- **Runs on modest hardware:** developed and tested on a 4 GB RAM, CPU-only laptop.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12+ |
| Package management | uv |
| LLM runtime | Ollama |
| Generation model | `llama3.2:1b` |
| Embedding model | `nomic-embed-text` (768-dimensional vectors) |
| Orchestration | LangChain |
| Vector database | Chroma (persistent, local) |
| Document parsing | `PyPDFLoader`, `TextLoader` |
| Text splitting | `RecursiveCharacterTextSplitter` |
| UI | Streamlit |

---

## Architecture

```
 Ingestion (run once)                         Query (every question)
 --------------------                         ----------------------
 PDF / TXT files (DATA/)                      User question
        |                                            |
        v                                            v
 Document loaders                             Embed question
 (page-level PDF docs,                        (nomic-embed-text)
  file-level TXT docs)                               |
        |                                            v
        v                                     Similarity search in Chroma
 Recursive text splitter                      (top-k chunks + metadata)
 (chunk size + overlap)                              |
        |                                            v
        v                                     Prompt = instructions
 Embed chunks                                 + retrieved context
 (nomic-embed-text)                           + question
        |                                            |
        v                                            v
 Chroma vector store  --------------------->  llama3.2:1b generates answer
 (persisted in CHROMA_DB/)                           |
                                                     v
                                              Answer + retrieved sources
```

---

## How It Works

1. **Load.** PDFs are loaded page by page, so each document carries `source` and `page` metadata. Text files are loaded as one document each, with `source` metadata.
2. **Chunk.** `RecursiveCharacterTextSplitter` splits documents on paragraph, line and word boundaries, with overlap between chunks so that facts at a boundary are not lost. Chunk size and overlap are set in `loaders.py` and can be tuned.
3. **Embed and store.** Each chunk is converted to a 768-dimensional vector with `nomic-embed-text` and stored in a persistent Chroma collection.
4. **Retrieve.** The user question is embedded with the same model, and the closest chunks by vector similarity are returned.
5. **Generate.** The retrieved chunks are placed into a constrained prompt, and `llama3.2:1b` produces a short answer using only that context.

---

## Getting Started

### Prerequisites

- [Python 3.12+](https://www.python.org/)
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/)

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/RISHAB-M9/Locallens-rag.git
cd Locallens-rag

# 2. Pull the local models
ollama pull llama3.2:1b
ollama pull nomic-embed-text

# 3. Install dependencies
uv sync
```

### Build the index

Place your `.pdf` and `.txt` files in the `DATA/` folder, then run:

```bash
uv run loaders.py
```

This loads, chunks and embeds the documents into `CHROMA_DB/`. Embedding takes a few minutes on a CPU.

> **Note:** delete the `CHROMA_DB/` folder before re-running, otherwise the same chunks are added to the collection a second time.

### Run the app

```bash
uv run streamlit run app.py
```

---

