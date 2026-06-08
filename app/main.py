import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.rag import RAGService
from app.schemas import ChatRequest, ChatResponse, HealthResponse, IngestResponse

app = FastAPI(
    title="GenAI Document Q&A",
    description="RAG-powered chatbot using LangChain, ChromaDB, and Groq LLMs",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    rag_service = RAGService()
except ValueError as exc:
    rag_service = None
    _startup_error = str(exc)
else:
    _startup_error = None


@app.on_event("startup")
async def startup_check() -> None:
    if _startup_error:
        import logging

        logging.getLogger("uvicorn.error").warning(_startup_error)

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}


def _require_rag() -> RAGService:
    if rag_service is None:
        raise HTTPException(
            status_code=503,
            detail=_startup_error or "RAG service is not configured.",
        )
    return rag_service


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    docs = rag_service.document_count() if rag_service else 0
    return HealthResponse(
        status="ok" if rag_service else "degraded",
        model=settings.groq_model,
        documents_indexed=docs,
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)) -> IngestResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    settings.ensure_dirs()
    dest = settings.upload_dir / (file.filename or "upload")
    with dest.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        chunks = _require_rag().ingest_file(dest)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return IngestResponse(
        filename=file.filename or "upload",
        chunks_indexed=chunks,
        message=f"Successfully indexed {chunks} chunks from {file.filename}",
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    return _require_rag().chat(request.question, top_k=request.top_k)
