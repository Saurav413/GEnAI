from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.schemas import ChatResponse, SourceChunk

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant that answers questions using only the provided context. "
            "If the answer is not in the context, say you don't know based on the uploaded documents. "
            "Be concise and accurate.",
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:",
        ),
    ]
)


class RAGService:
    def __init__(self) -> None:
        if not settings.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your Groq API key."
            )
        settings.ensure_dirs()
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        self._llm = ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=0.2,
        )
        self._embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self._vectorstore = Chroma(
            collection_name="documents",
            embedding_function=self._embeddings,
            persist_directory=str(settings.chroma_persist_dir),
        )

    def ingest_file(self, file_path: Path) -> int:
        documents = self._load_documents(file_path)
        chunks = self._text_splitter.split_documents(documents)
        if not chunks:
            return 0

        self._vectorstore.add_documents(chunks)
        return len(chunks)

    def chat(self, question: str, top_k: int = 4) -> ChatResponse:
        docs = self._vectorstore.similarity_search(question, k=top_k)

        if not docs:
            return ChatResponse(
                answer="No documents have been uploaded yet. Please upload a PDF or text file first.",
                sources=[],
            )

        context = "\n\n".join(doc.page_content for doc in docs)
        chain = RAG_PROMPT | self._llm
        result = chain.invoke({"context": context, "question": question})
        answer = result.content if hasattr(result, "content") else str(result)

        sources = [
            SourceChunk(
                content=doc.page_content[:300],
                source=doc.metadata.get("source", "unknown"),
                page=doc.metadata.get("page"),
            )
            for doc in docs
        ]

        return ChatResponse(answer=answer, sources=sources)

    def document_count(self) -> int:
        result = self._vectorstore.get()
        return len(result.get("ids", []))

    def _load_documents(self, file_path: Path) -> list[Document]:
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            loader = PyPDFLoader(str(file_path))
        elif suffix in {".txt", ".md"}:
            loader = TextLoader(str(file_path), encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: {suffix}. Use PDF, TXT, or MD.")

        return loader.load()
