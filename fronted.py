import streamlit as st
from rag_pipeline import answer_query, llm_model, retrieve_docs, reload_faiss_db

st.set_page_config(page_title="AI Legal Assistant (Phase 1)", page_icon="⚖️")

uploaded_file = st.file_uploader("Upload PDF", type="pdf", accept_multiple_files=False)
user_query = st.text_area("Enter your prompt: ", height=150, placeholder="Ask Anything!")
ask_question = st.button("Ask AI Lawyer")

if ask_question:
    if not user_query:
        st.error("Enter a question.")
    elif not reload_faiss_db():
        st.error("No vector index. Run `python vector_database.py` or use main.py to upload.")
    else:
        st.chat_message("user").write(user_query)
        retrieved_docs = retrieve_docs(user_query)
        response = answer_query(documents=retrieved_docs, model=llm_model, query=user_query)
        st.chat_message("AI Lawyer").write(response)