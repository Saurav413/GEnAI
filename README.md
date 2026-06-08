# GenAI Document Q&A (RAG Chatbot)

A **Retrieval-Augmented Generation (RAG)** chatbot that lets you upload documents and ask questions about them. Built strictly as a GenAI application — no model training or data science pipelines.

## Tech Stack

| Layer | Technology |
|-------|------------|
| API | FastAPI |
| Orchestration | LangChain |
| Vector DB | ChromaDB |
| LLM | Groq (open-source models via API) |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |

## Features

- Upload PDF, TXT, or Markdown documents
- Chunk and index documents into ChromaDB
- Ask natural-language questions with source citations
- REST API with auto-generated docs at `/docs`

## Setup

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
```

Add your [Groq API key](https://console.groq.com/) to `.env`:

```
GROQ_API_KEY=gsk_...
```

### 4. Run the server

```bash
uvicorn app.main:app --reload --port 8000
```

Open [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive API.

## API Usage

### Health check

```bash
curl http://localhost:8000/health
```

### Upload a document

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@your_document.pdf"
```

### Ask a question

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?"}'
```

## Project Structure

```
GenAI_project/
├── app/
│   ├── main.py       # FastAPI routes
│   ├── rag.py        # RAG pipeline (ingest + chat)
│   ├── config.py     # Settings from .env
│   └── schemas.py    # Request/response models
├── data/             # Auto-created: uploads + ChromaDB
├── requirements.txt
├── .env.example
└── README.md
```

## How It Works

```mermaid
flowchart LR
    A[Upload PDF/TXT] --> B[Text Splitter]
    B --> C[Embeddings]
    C --> D[(ChromaDB)]
    E[User Question] --> F[Similarity Search]
    D --> F
    F --> G[Context + Question]
    G --> H[Groq LLM]
    H --> I[Answer + Sources]
```

1. **Ingest**: Documents are split into chunks, embedded, and stored in ChromaDB.
2. **Retrieve**: User questions are embedded and matched against stored chunks.
3. **Generate**: Relevant context + question are sent to Groq's LLM for an answer.
