"""Shared RAG utilities: PDF ingest, FAISS, LLM provider, and answer generation."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
PDFS_DIR = Path(os.getenv("PDFS_DIRECTORY", "pdfs"))
FAISS_DB_PATH = Path(os.getenv("FAISS_DB_PATH", "vectorstore/db_faiss"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "deepseek-r1:14b")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_MODEL = os.getenv("GROQ_MODEL", "deepseek-r1-distill-llama-70b")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "legal-assistant-lora")
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))

LEGAL_PROMPT_TEMPLATE = """
You are a highly experienced senior lawyer with deep expertise in legal analysis and advisory.
Use only the information provided in the context to deliver precise, well-reasoned legal insights.
If the answer is not within the given context, state that you cannot answer based on the available information.
Do not speculate or assume facts beyond the context.

Question: {question}
Context: {context}
Legal Response:
"""


def ensure_directories() -> None:
    PDFS_DIR.mkdir(parents=True, exist_ok=True)
    FAISS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=EMBEDDING_MODEL)


def load_pdf(file_path: str | Path) -> list:
    loader = PDFPlumberLoader(str(file_path))
    return loader.load()


def create_chunks(documents: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


def load_faiss_db() -> FAISS | None:
    ensure_directories()
    index_file = FAISS_DB_PATH / "index.faiss"
    if not index_file.is_file():
        return None
    return FAISS.load_local(
        str(FAISS_DB_PATH),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )


def save_faiss_db(faiss_db: FAISS) -> None:
    ensure_directories()
    faiss_db.save_local(str(FAISS_DB_PATH))


def ingest_pdf(file_path: str | Path) -> FAISS:
    documents = load_pdf(file_path)
    if not documents:
        raise ValueError(f"No text extracted from PDF: {file_path}")
    chunks = create_chunks(documents)
    faiss_db = FAISS.from_documents(chunks, get_embeddings())
    save_faiss_db(faiss_db)
    return faiss_db


def retrieve_docs(faiss_db: FAISS | None, query: str, k: int | None = None) -> list:
    if faiss_db is None:
        return []
    return faiss_db.similarity_search(query, k=k or RETRIEVAL_K)


def get_context(documents: list) -> str:
    return "\n\n".join(doc.page_content for doc in documents)


def get_llm() -> Any:
    if LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=OLLAMA_CHAT_MODEL)

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set. Add it to .env or set LLM_PROVIDER=ollama.")
    from langchain_groq import ChatGroq

    return ChatGroq(model=GROQ_MODEL, api_key=api_key)


def _message_to_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    if hasattr(response, "content"):
        return str(response.content)
    if isinstance(response, dict) and "text" in response:
        return response["text"]
    return str(response)


def format_llm_response(response_text: str) -> str:
    if not isinstance(response_text, str):
        return "Invalid response format."
    text = response_text.strip()
    text = re.sub(
        r"(?is)\x3credacted_reasoning\x3e.*?\x3c/redacted_reasoning\x3e\s*",
        "",
        text,
    )
    text = re.sub(r"(?is)\x3cthink\x3e.*?\x3c/think\x3e\s*", "", text)
    text = text.replace("\\n", "\n").strip()
    if not text:
        return response_text.strip()
    first_line, _, rest = text.partition("\n")
    if rest:
        return f"### Answer\n\n{first_line}\n\n{rest}"
    return f"### Answer\n\n{text}"


def answer_query(documents: list, model: Any, query: str, *, format_response: bool = True) -> str:
    context = get_context(documents)
    prompt = ChatPromptTemplate.from_template(LEGAL_PROMPT_TEMPLATE)
    chain = prompt | model
    raw = chain.invoke({"question": query, "context": context})
    text = _message_to_text(raw)
    if format_response:
        return format_llm_response(text)
    return text