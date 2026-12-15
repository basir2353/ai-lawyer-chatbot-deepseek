# AI Legal Assistant — Final Year Project Documentation

**Project Title:** AI Legal Assistant: Retrieval-Augmented Generation (RAG) with Open-Source LLM Fine-Tuning  
**Technology:** Python, Streamlit, LangChain, FAISS, Groq API, Ollama, DeepSeek-family models  
**Document Version:** 1.0  
**Author:** Muhammad *(update with roll number / supervisor / department as required)*  
**Institution:** *(your university name)*  
**Academic Year:** 2025–2026  

---

## Table of Contents

1. [Abstract](#1-abstract)  
2. [Introduction](#2-introduction)  
3. [Problem Statement](#3-problem-statement)  
4. [Objectives](#4-objectives)  
5. [Scope and Limitations](#5-scope-and-limitations)  
6. [Related Work](#6-related-work)  
7. [System Overview](#7-system-overview)  
8. [Architecture](#8-architecture)  
9. [End-to-End Data Flow](#9-end-to-end-data-flow)  
10. [User Interface (UI) Design](#10-user-interface-ui-design)  
11. [Module-Wise Description](#11-module-wise-description)  
12. [RAG Pipeline (Detailed)](#12-rag-pipeline-detailed)  
13. [LLM Integration](#13-llm-integration)  
14. [Open-Source Fine-Tuning Pipeline](#14-open-source-fine-tuning-pipeline)  
15. [Project Directory Structure](#15-project-directory-structure)  
16. [Configuration and Environment](#16-configuration-and-environment)  
17. [Installation and Deployment](#17-installation-and-deployment)  
18. [Testing and Evaluation](#18-testing-and-evaluation)  
19. [Security and Ethics](#19-security-and-ethics)  
20. [Future Enhancements](#20-future-enhancements)  
21. [Conclusion](#21-conclusion)  
22. [References](#22-references)  
23. [Appendices](#23-appendices)  

---

## 1. Abstract

Legal documents are often long, technical, and difficult for non-lawyers to interpret quickly. This project implements an **AI Legal Assistant** that allows users to upload a **PDF legal document**, ask questions in natural language, and receive answers **grounded in that document**. The system uses **Retrieval-Augmented Generation (RAG)**: text is split into chunks, embedded into vectors, stored in a **FAISS** index, and the most relevant chunks are retrieved at query time and passed to a **Large Language Model (LLM)** with strict instructions to answer only from the provided context.

The application presents a **web UI built with Streamlit**. Inference can use **Groq-hosted DeepSeek R1** models or a **locally fine-tuned open-source model** via **Ollama**. An optional **QLoRA fine-tuning** workflow trains the model on legal-style question–answer pairs derived from document chunks, improving response format and adherence to “context-only” answering policy.

**Keywords:** Legal tech, RAG, FAISS, LangChain, LLM, fine-tuning, QLoRA, Streamlit, Ollama, Groq.

---

## 2. Introduction

Modern **Large Language Models** can generate fluent text but may **hallucinate** facts—unacceptable in legal scenarios. **RAG** reduces this risk by retrieving real excerpts from the user’s document and conditioning the model on those excerpts. This project demonstrates a complete pipeline from **document ingestion** to **interactive Q&A**, aligned with final-year project goals: applied AI, full-stack prototyping (UI + backend logic), and optional **open-source model customization**.

The project evolved in **phases**:

| Phase | Focus | Entry point |
|-------|--------|-------------|
| Phase 1 | UI skeleton + chat | `fronted.py` |
| Phase 2 | Vector database from PDF | `vector_database.py` |
| Phase 3 | RAG + LLM answers | `rag_pipeline.py` |
| Integrated app | All-in-one Streamlit app | `main.py` |
| Core library | Shared logic | `rag_core.py` |
| Research extension | Dataset + QLoRA fine-tune | `training/` |

---

## 3. Problem Statement

Individuals and small businesses struggle to:

- Extract specific clauses, obligations, and timelines from lengthy contracts and legal PDFs.  
- Get quick explanations without manually searching hundreds of pages.  
- Trust generic chatbots that are not tied to **their** document.

**Need:** A system that answers questions **only from uploaded legal PDFs**, with clear refusal when information is missing, presented through an accessible web interface.

---

## 4. Objectives

### Primary objectives

1. Build a **PDF upload** and **question–answer** interface for legal documents.  
2. Implement **RAG** with chunking, embeddings, vector search (FAISS), and context-conditioned generation.  
3. Integrate **LLM APIs** (Groq) and support **local models** (Ollama).  
4. Persist vector indexes on disk for reuse across sessions.  

### Secondary objectives

5. Provide a **reproducible fine-tuning path** (dataset preparation, QLoRA, export to Ollama).  
6. Document architecture, flows, and evaluation for **academic submission**.  

### Non-objectives (explicit)

- Replacing licensed attorneys or giving binding legal advice.  
- Training a foundation model from scratch on consumer hardware.  

---

## 5. Scope and Limitations

### In scope

- PDF text extraction (text-based PDFs via PDFPlumber).  
- English-language legal-style Q&A (prompt can be extended).  
- Single-document index per run (latest uploaded PDF when re-indexing).  

### Limitations

| Limitation | Impact |
|------------|--------|
| Scanned/image PDFs | Poor OCR support unless extended |
| Multi-document merge | Not fully merged; re-index replaces store |
| Jurisdiction | Model does not know law unless stated in PDF |
| Latency | Depends on Groq/Ollama and embedding model |
| Fine-tuning | Requires GPU and curated training data |

**Disclaimer (must appear in demo/report):** This tool is for **educational and informational** use only. It is **not** a substitute for professional legal counsel.

---

## 6. Related Work

- **Retrieval-Augmented Generation (Lewis et al., 2020):** Combines retrieval with generation for knowledge-intensive tasks.  
- **LangChain:** Orchestrates loaders, splitters, vector stores, and LLM chains.  
- **FAISS (Facebook AI):** Efficient similarity search over dense vectors.  
- **Parameter-efficient fine-tuning (LoRA / QLoRA):** Adapts large models with modest GPU resources.  
- **DeepSeek R1 family:** Reasoning-oriented models; distills used via Groq for inference.  

---

## 7. System Overview

At a high level, the system has three layers:

```mermaid
flowchart TB
    subgraph presentation [Presentation Layer]
        UI[Streamlit Web UI - main.py]
    end
    subgraph application [Application Layer]
        RC[rag_core.py]
        RP[rag_pipeline.py]
    end
    subgraph data_ai [Data and AI Layer]
        PDF[PDF Files]
        FAISS[FAISS Vector Store]
        EMB[Ollama Embeddings]
        LLM[Groq or Ollama Chat LLM]
    end
    UI --> RC
    RP --> RC
    RC --> PDF
    RC --> FAISS
    RC --> EMB
    RC --> LLM
```

**Roles:**

- **User** uploads PDF and types questions.  
- **Streamlit** renders UI and calls Python functions.  
- **rag_core** performs ingest, retrieval, prompting, and formatting.  
- **FAISS + embeddings** find relevant text.  
- **LLM** produces the natural-language legal-style answer.  

---

## 8. Architecture

### 8.1 Logical components

| Component | Responsibility |
|-----------|----------------|
| Document loader | Read PDF pages into LangChain `Document` objects |
| Text splitter | Chunk text (size 1000, overlap 200) |
| Embedding model | Map chunks to vectors (Ollama) |
| Vector store | Save/load FAISS index on disk |
| Retriever | Top-*k* similarity search for user query |
| Prompt template | Lawyer persona + context-only rules |
| LLM provider | Groq (cloud) or Ollama (local / fine-tuned) |
| Response formatter | Strip model “thinking” blocks; structure answer |

### 8.2 Deployment view (typical student setup)

```mermaid
flowchart LR
    Browser[User Browser]
    ST[Streamlit Server localhost:8501]
    Ollama[Ollama localhost:11434]
    Groq[Groq Cloud API]
    Disk[(pdfs/ vectorstore/)]
    Browser --> ST
    ST --> Disk
    ST --> Ollama
    ST --> Groq
```

- **Embeddings** always use **Ollama** (local).  
- **Chat** uses **Groq** by default or **Ollama** after fine-tune export.  

---

## 9. End-to-End Data Flow

### 9.1 Document ingestion flow

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Streamlit main.py
    participant RC as rag_core
    participant PDF as PDFPlumber
    participant E as Ollama Embeddings
    participant V as FAISS

    U->>UI: Upload PDF
    UI->>RC: Save to pdfs/
    UI->>RC: ingest_pdf(path)
    RC->>PDF: load_pdf
    PDF-->>RC: Documents
    RC->>RC: create_chunks
    RC->>E: embed each chunk
    RC->>V: build index + save_local
    V-->>UI: Index ready
```

### 9.2 Question answering flow

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Streamlit
    participant RC as rag_core
    participant V as FAISS
    participant L as LLM Groq/Ollama

    U->>UI: Enter question + Ask
    UI->>RC: retrieve_docs(faiss, query)
    RC->>V: similarity_search k=4
    V-->>RC: Top chunks
    RC->>RC: Build context string
    RC->>L: Prompt question + context
    L-->>RC: Generated answer
    RC->>RC: format_llm_response
    RC-->>UI: Formatted markdown
    UI-->>U: Chat bubbles User / AI Lawyer
```

### 9.3 Session behavior (`main.py`)

- On first load, **loads existing FAISS** from `vectorstore/db_faiss` if present.  
- **Checkbox “Re-index PDF on ask”:** when checked, rebuilds index from uploaded PDF; when unchecked, reuses stored index.  
- **Session state** holds `faiss_db` and `llm_model` for the Streamlit session.  

---

## 10. User Interface (UI) Design

### 10.1 Technology

The UI is implemented with **Streamlit** (Python). It is suitable for FYP demos and rapid iteration. A future **React** frontend can call the same logic via a REST API (see [Section 20](#20-future-enhancements)).

### 10.2 Main application screen (`streamlit run main.py`)

**Layout (top to bottom):**

| UI element | Type | Purpose |
|------------|------|---------|
| Page title | HTML markdown | “Upload Your File & Get Instant Legal Insights” |
| Social links | HTML links | Portfolio links (LinkedIn, GitHub, Instagram) |
| Caption | Text | Shows active LLM provider (Groq vs Ollama model name) |
| Upload PDF | `file_uploader` | Accepts `.pdf` |
| Enter your prompt | `text_area` | User’s legal question |
| Re-index checkbox | `checkbox` | Control full re-ingest vs reuse FAISS |
| Ask AI Lawyer | `button` | Triggers index (if needed) + RAG + LLM |
| User message | `chat_message("user")` | Displays submitted question |
| AI Lawyer message | `chat_message("AI Lawyer")` | Displays formatted answer |

**Wireframe (ASCII):**

```
+----------------------------------------------------------+
|     Upload Your File & Get Instant Legal Insights        |
|              [LinkedIn] | [GitHub] | [Instagram]         |
|  LLM: Groq API · Set LLM_PROVIDER in .env                |
+----------------------------------------------------------+
|  Upload PDF                                              |
|  [ Choose File ]  contract.pdf                           |
+----------------------------------------------------------+
|  Enter your prompt:                                      |
|  +----------------------------------------------------+  |
|  | What is the notice period for termination?          |  |
|  +----------------------------------------------------+  |
|  [x] Re-index PDF on ask                                 |
|  [ Ask AI Lawyer ]                                       |
+----------------------------------------------------------+
|  User: What is the notice period...                      |
|  AI Lawyer: ### Answer                                   |
|            According to Section ...                      |
+----------------------------------------------------------+
```

### 10.3 Phase 1 UI (`streamlit run fronted.py`)

Simpler flow: assumes FAISS already built via `python vector_database.py`. No upload-to-index in full pipeline—used to teach UI + RAG hookup.

### 10.4 Error states (user-visible)

- Missing question → “Enter a question.”  
- Missing `GROQ_API_KEY` when provider is Groq → configuration error.  
- No index and no upload → prompt to upload or run `vector_database.py`.  
- Indexing failure → PDF extraction error message.  

### 10.5 Screenshots for report

For your printed/PDF report, capture:

1. Home screen before upload.  
2. PDF selected + sample question.  
3. Successful answer with “### Answer” heading.  
4. Case where context does not contain answer (model refusal).  
5. *(Optional)* Terminal showing `vector_database.py` or `training/eval.py` output.  

*Insert figures as Figure 4.1, 4.2, … in your university template.*

---

## 11. Module-Wise Description

### 11.1 `rag_core.py` (central engine)

| Function | Description |
|----------|-------------|
| `load_pdf` | Loads PDF via PDFPlumberLoader |
| `create_chunks` | Recursive character splitting |
| `ingest_pdf` | Load → chunk → embed → FAISS → save |
| `load_faiss_db` | Load index from disk if exists |
| `retrieve_docs` | Similarity search, default *k* = 4 |
| `get_llm` | Returns ChatGroq or ChatOllama per `.env` |
| `answer_query` | Prompt + invoke + optional format |
| `format_llm_response` | Removes chain-of-thought wrappers |

**Environment-driven constants:** `EMBEDDING_MODEL`, `LLM_PROVIDER`, `GROQ_MODEL`, `OLLAMA_CHAT_MODEL`, `FAISS_DB_PATH`, `RETRIEVAL_K`.

### 11.2 `main.py`

Full Streamlit application: file save, optional ingest, retrieval, chat display, provider caption.

### 11.3 `vector_database.py`

CLI: `python vector_database.py [--pdf path]` — builds FAISS without UI. Used for Phase 2 demos and batch indexing.

### 11.4 `rag_pipeline.py`

Thin wrapper for Phase 3: exposes `llm_model`, `retrieve_docs(query)`, `get_faiss_db()`, `reload_faiss_db()` for `fronted.py` and scripts.

### 11.5 `fronted.py`

Phase 1 Streamlit chat wired to pre-built index.

### 11.6 `training/prepare_dataset.py`

Creates `data/legal_rag_sft.jsonl` from PDF chunks; optional `--synthetic` uses Groq to draft Q&A pairs for human review.

### 11.7 `training/finetune_unsloth.py`

QLoRA supervised fine-tuning with Unsloth (optional GPU stack in `requirements-train.txt`).

### 11.8 `training/eval.py`

Runs a list of eval questions through retrieve + generate for qualitative comparison.

### 11.9 `training/EXPORT_OLLAMA.md`

Steps to register fine-tuned weights in Ollama and switch `LLM_PROVIDER=ollama`.

---

## 12. RAG Pipeline (Detailed)

### Step 1 — Load document

- Input: PDF file path.  
- Output: List of page-level documents with `page_content` metadata.  

### Step 2 — Chunking

- **Chunk size:** 1000 characters.  
- **Overlap:** 200 characters (preserves continuity across clause boundaries).  
- **Rationale:** Balance retrieval precision vs context length for the LLM.  

### Step 3 — Embedding

- Model: configurable Ollama embedding model (default `deepseek-r1:14b`).  
- Each chunk → high-dimensional vector.  

### Step 4 — Indexing (FAISS)

- Vectors stored in `vectorstore/db_faiss`.  
- Enables fast approximate nearest neighbor search at query time.  

### Step 5 — Retrieval

- User query embedded with same model.  
- **Top 4** chunks selected (`RETRIEVAL_K`).  

### Step 6 — Augmented generation

Prompt instructs the model to:

- Act as senior lawyer.  
- Use **only** retrieved context.  
- Refuse if answer not in context.  

### Step 7 — Post-processing

- Strip `redacted_reasoning` / `think` blocks if present.  
- Present user-facing answer under **### Answer** heading.  

---

## 13. LLM Integration

### 13.1 Groq (default)

- Model example: `deepseek-r1-distill-llama-70b`.  
- Requires `GROQ_API_KEY` in `.env`.  
- Pros: Strong quality, no local GPU for chat.  
- Cons: Network dependency, API limits, data leaves machine (check provider policy for FYP ethics section).  

### 13.2 Ollama (local / fine-tuned)

- Set `LLM_PROVIDER=ollama` and `OLLAMA_CHAT_MODEL=legal-assistant-lora`.  
- Pros: Offline chat, custom fine-tuned behavior.  
- Cons: Hardware requirements; model quality depends on base + training data.  

### 13.3 What this project does **not** do at runtime

- **No training** during Streamlit inference.  
- **No weight updates** when user uploads PDF (only RAG index updates).  

---

## 14. Open-Source Fine-Tuning Pipeline

Fine-tuning is **optional** and complements RAG—it teaches **how to answer**, not memorizing entire statutes without retrieval.

```mermaid
flowchart LR
    PDF[Legal PDFs]
    PREP[prepare_dataset.py]
    JSONL[legal_rag_sft.jsonl]
    FT[finetune_unsloth.py]
    LORA[LoRA adapter]
    OLL[Export to Ollama]
    APP[main.py LLM_PROVIDER=ollama]

    PDF --> PREP --> JSONL --> FT --> LORA --> OLL --> APP
```

| Step | Command / artifact |
|------|---------------------|
| 1. Dataset | `python training/prepare_dataset.py --pdf pdfs/doc.pdf --synthetic` |
| 2. Review | Edit `data/legal_rag_sft.jsonl` |
| 3. Train | `pip install -r requirements-train.txt` then `python training/finetune_unsloth.py` |
| 4. Deploy | `training/EXPORT_OLLAMA.md` |
| 5. Eval | `python training/eval.py --eval-file data/eval.jsonl` |

**Training example format (JSONL):**

```json
{
  "instruction": "Answer using only the provided context...",
  "input": "Context:\n...\n\nQuestion: ...",
  "output": "..."
}
```

This mirrors runtime RAG: at inference, context comes from FAISS instead of the training `input` field.

---

## 15. Project Directory Structure

```
ai-lawyer-chatbot-deepseek/
├── main.py                 # Main Streamlit application
├── fronted.py              # Phase 1 UI
├── rag_core.py             # Core RAG + LLM logic
├── rag_pipeline.py         # Phase 3 wrapper
├── vector_database.py      # Phase 2 CLI indexer
├── requirements.txt        # Runtime dependencies
├── requirements-train.txt    # Fine-tuning dependencies (optional)
├── .env.example            # Environment template
├── .env                    # Local secrets (do not commit)
├── pdfs/                   # Uploaded / sample PDFs
├── vectorstore/db_faiss/   # Persisted FAISS index
├── data/
│   ├── legal_rag_sft.jsonl # Training data (generated)
│   └── eval.jsonl          # Eval questions
├── training/
│   ├── prepare_dataset.py
│   ├── finetune_unsloth.py
│   ├── eval.py
│   └── EXPORT_OLLAMA.md
└── docs/
    └── FINAL_YEAR_PROJECT_DOCUMENTATION.md  # This document
```

---

## 16. Configuration and Environment

Copy `.env.example` to `.env`.

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | — | API key for Groq chat |
| `GROQ_MODEL` | `deepseek-r1-distill-llama-70b` | Groq model id |
| `LLM_PROVIDER` | `groq` | `groq` or `ollama` |
| `OLLAMA_CHAT_MODEL` | `legal-assistant-lora` | Ollama model name |
| `EMBEDDING_MODEL` | `deepseek-r1:14b` | Ollama pull required |
| `PDFS_DIRECTORY` | `pdfs` | PDF storage |
| `FAISS_DB_PATH` | `vectorstore/db_faiss` | Index directory |
| `RETRIEVAL_K` | `4` | Chunks retrieved per query |

---

## 17. Installation and Deployment

### 17.1 Prerequisites

- Python 3.9+  
- [Ollama](https://ollama.com) installed; pull embedding model:  
  `ollama pull deepseek-r1:14b` *(or your chosen `EMBEDDING_MODEL`)*  
- Groq account and API key (if using Groq)  

### 17.2 Install runtime

```bash
cd ai-lawyer-chatbot-deepseek
python -m venv venv
# Windows:
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Edit .env with GROQ_API_KEY
```

### 17.3 Run application

```bash
streamlit run main.py
```

Open browser at `http://localhost:8501`.

### 17.4 Phase-wise demo (for viva)

```bash
python vector_database.py --pdf pdfs\sample.pdf
streamlit run fronted.py
streamlit run main.py
```

### 17.5 Fine-tuning (optional)

See README and [Section 14](#14-open-source-fine-tuning-pipeline).

---

## 18. Testing and Evaluation

### 18.1 Functional test cases

| ID | Test | Expected result |
|----|------|-----------------|
| T1 | Upload valid PDF + question | Grounded answer from document |
| T2 | Question unrelated to PDF | Refusal or “cannot answer from context” |
| T3 | No PDF, no prior index | Error guiding user to upload/index |
| T4 | Re-index unchecked, same session | Uses existing FAISS |
| T5 | Switch `LLM_PROVIDER=ollama` | Answers via local model |

### 18.2 Evaluation metrics (suggested for report)

- **Retrieval relevance:** Manual check if top-*k* chunks contain answer span.  
- **Groundedness:** Binary—answer supported by context or not.  
- **Latency:** Time from button click to displayed answer.  
- **Comparative:** Groq vs fine-tuned Ollama on same `data/eval.jsonl`.  

### 18.3 Eval script

```bash
copy data\eval.sample.jsonl data\eval.jsonl
# Edit questions for your PDF
python training/eval.py --eval-file data/eval.jsonl
```

---

## 19. Security and Ethics

1. **API keys:** Store only in `.env`; never commit to Git. Rotate keys if exposed.  
2. **Privacy:** User PDFs stay on local disk by default; Groq path sends context to cloud—investigate provider data policy for your report.  
3. **Legal disclaimer:** Always state tool is not professional legal advice.  
4. **Bias and errors:** LLMs can misread complex clauses; human review is mandatory for real decisions.  

---

## 20. Future Enhancements

| Enhancement | Benefit |
|-------------|---------|
| **React + FastAPI** | Production UI, mobile-friendly, auth |
| **Multi-PDF knowledge base** | Single index per case/case_id |
| **OCR for scanned PDFs** | Broader document support |
| **Reranker model** | Better retrieval precision |
| **Citation links** | Page numbers in answers |
| **User accounts & history** | Audit trail for firms |
| **Swagger API** | Integration with other systems |

Proposed React architecture:

```mermaid
flowchart LR
    React[React Frontend]
    API[FastAPI]
    RC[rag_core]
    React -->|HTTP JSON| API --> RC
```

---

## 21. Conclusion

This project delivers an **end-to-end AI Legal Assistant** combining **RAG**, **vector search**, and **LLM inference**, with a **Streamlit UI** suitable for demonstration and evaluation. It separates **facts (retrieved chunks)** from **language generation (LLM)**, addressing hallucination risk in a principled way. The optional **QLoRA fine-tuning** path demonstrates **open-source LLM adaptation** without replacing RAG. Together, these elements satisfy typical final-year project requirements: problem definition, design, implementation, testing, and documentation.

---

## 22. References

1. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.*  
2. LangChain Documentation — https://python.langchain.com  
3. FAISS — https://github.com/facebookresearch/faiss  
4. Groq API Documentation — https://console.groq.com/docs  
5. Ollama — https://ollama.com  
6. Hu, E. J., et al. LoRA: Low-Rank Adaptation of Large Language Models.  
7. Unsloth — https://github.com/unslothai/unsloth  

*(Add your university-required citation style: IEEE, APA, etc.)*

---

## 23. Appendices

### Appendix A — Prompt template (legal)

Used in `rag_core.py`:

- Persona: senior lawyer.  
- Constraint: context-only answers.  
- Refusal when information missing.  

### Appendix B — Sample viva questions

1. What is RAG and why use it instead of fine-tuning alone?  
2. Explain chunk size and overlap trade-offs.  
3. How does FAISS similarity search work at a high level?  
4. Difference between embedding model and chat model?  
5. What is QLoRA and what did you fine-tune vs what stayed frozen?  
6. How do you prevent the model from inventing clauses?  
7. What are Groq vs Ollama trade-offs in your design?  

### Appendix C — Glossary

| Term | Meaning |
|------|---------|
| RAG | Retrieval-Augmented Generation |
| FAISS | Vector similarity index |
| Embedding | Numeric representation of text |
| LoRA | Low-rank adapter fine-tuning |
| QLoRA | Quantized LoRA training |
| Inference | Using a trained model to generate output |
| Hallucination | Model stating false unsupported facts |

---

**End of document**

*For a shorter technical README, see `README.md` in the project root.*