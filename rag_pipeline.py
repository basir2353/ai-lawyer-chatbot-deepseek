"""RAG answer path used by Streamlit phase scripts and training eval."""

from rag_core import answer_query, get_llm, load_faiss_db, retrieve_docs as _retrieve_docs

llm_model = get_llm()
_faiss = load_faiss_db()


def get_faiss_db():
    global _faiss
    if _faiss is None:
        _faiss = load_faiss_db()
    return _faiss


def reload_faiss_db():
    global _faiss
    _faiss = load_faiss_db()
    return _faiss


def retrieve_docs(query: str):
    return _retrieve_docs(get_faiss_db(), query)