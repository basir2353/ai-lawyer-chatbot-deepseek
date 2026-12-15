import streamlit as st

from rag_core import (
    PDFS_DIR,
    LLM_PROVIDER,
    OLLAMA_CHAT_MODEL,
    answer_query,
    ensure_directories,
    get_llm,
    ingest_pdf,
    load_faiss_db,
    retrieve_docs,
)

ensure_directories()

st.set_page_config(page_title="AI Legal Assistant", page_icon="⚖️")

st.markdown(
    """
<h1 style='text-align: center;'>Upload Your File & Get Instant Legal Insights ⚖️</h1>
    <p style='text-align: center;'>
        <a href='https://www.linkedin.com/in/abdul-basit-1a56b3275/' target='_blank'>LinkedIn</a> |
        <a href='https://github.com/basir2353' target='_blank'>GitHub</a> |
        <a href='https://www.instagram.com/dogar_basit08/' target='_blank'>Instagram</a>
    </p>
    """,
    unsafe_allow_html=True,
)

provider_label = (
    f"Ollama (`{OLLAMA_CHAT_MODEL}`)"
    if LLM_PROVIDER == "ollama"
    else "Groq API"
)
st.caption(f"LLM: {provider_label} · Set `LLM_PROVIDER` in `.env` (see `.env.example`)")

if "faiss_db" not in st.session_state:
    st.session_state.faiss_db = load_faiss_db()
if "llm_model" not in st.session_state:
    try:
        st.session_state.llm_model = get_llm()
    except ValueError as e:
        st.session_state.llm_model = None
        st.error(str(e))

uploaded_file = st.file_uploader("Upload PDF", type="pdf")
user_query = st.text_area("Enter your prompt:", height=150, placeholder="Ask Anything!")

reindex = st.checkbox("Re-index PDF on ask (uncheck to reuse saved vector store)", value=True)

if st.button("Ask AI Lawyer"):
    if not user_query:
        st.error("Enter a question.")
    elif st.session_state.llm_model is None:
        st.error("LLM not configured. Check `.env`.")
    else:
        if uploaded_file:
            dest = PDFS_DIR / uploaded_file.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("wb") as f:
                f.write(uploaded_file.getbuffer())
            if reindex or st.session_state.faiss_db is None:
                with st.spinner("Indexing PDF..."):
                    try:
                        st.session_state.faiss_db = ingest_pdf(dest)
                    except Exception as e:
                        st.error(f"Indexing failed: {e}")
                        st.stop()
        if st.session_state.faiss_db is None:
            st.error("Upload a PDF and index it, or run `python vector_database.py` first.")
        else:
            retrieved = retrieve_docs(st.session_state.faiss_db, user_query)
            with st.spinner("Thinking..."):
                response = answer_query(
                    retrieved,
                    st.session_state.llm_model,
                    user_query,
                )
            st.chat_message("user").write(user_query)
            st.chat_message("AI Lawyer").write(response)