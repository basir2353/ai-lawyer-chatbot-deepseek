# AI Legal Assistant (DeepSeek + RAG)

Streamlit app for **legal PDF Q&A** using **RAG** (FAISS + Ollama embeddings) and **LLM** inference (Groq or Ollama). Optional **QLoRA fine-tuning** under `training/`.

**Final year project documentation (full overview, flows, UI):**  
[`docs/FINAL_YEAR_PROJECT_DOCUMENTATION.md`](docs/FINAL_YEAR_PROJECT_DOCUMENTATION.md)  
**Report chapter mapping:** [`docs/REPORT_CHAPTER_OUTLINE.md`](docs/REPORT_CHAPTER_OUTLINE.md)

---

This repository also includes phased Python modules for incremental development. Below are setup and run instructions.

---

## Table of Contents
1. [Environment Setup](#environment-setup)
    - [Using Pipenv](#using-pipenv)
    - [Using Conda](#using-conda)
    - [Using Pip](#using-pip)
2. [Running the Project](#running-the-project)

---

## Environment Setup

### Using Pipenv
Pipenv is a tool that manages dependencies and virtual environments for Python projects.

1. Install Pipenv if you don't have it:
    ```
    pip install pipenv
    ```

2. Navigate to the project directory and create a virtual environment:
    ```
    pipenv install
    ```

3. Activate the virtual environment:
    ```
    pipenv shell
    ```

4. (Optional) Install any additional dependencies:
    ```
    pipenv install <package_name>
    ```

---

### Using Conda
Conda is an open-source package management system and environment management system.

1. Create a new conda environment:
    ```
    conda create -n myenv python=3.9
    ```

2. Activate the environment:
    ```
    conda activate myenv
    ```

3. Install dependencies from `requirements.txt` (if available):
    ```
    pip install -r requirements.txt
    ```

---

### Using Pip
Pip is the standard package installer for Python.

1. Install virtualenv if you don't have it:
    ```
    pip install virtualenv
    ```

2. Create a virtual environment:
    ```
    virtualenv venv
    ```

3. Activate the virtual environment:
    - On Windows:
        ```
        venv\Scripts\activate
        ```
    - On macOS/Linux:
        ```
        source venv/bin/activate
        ```

4. Install dependencies from `requirements.txt` (if available):
    ```
    pip install -r requirements.txt
    ```

---

## Running the Project

The project consists of three Python files, each corresponding to a different phase of the project:

### To run the App directly
```
streamlit run main.py
```

### To run app in different phases

1. Phase 1: Run the first phase using:
    ```
    streamlit run fronted.py
    ```

2. Phase 2: Run the second phase using:
    ```
    python vector_database.py
    ```

3. Phase 3: Run the third phase using:
    ```
    python rag_pipeline.py
    ```

Ensure that all dependencies are installed before running the scripts.

---

## Configuration

Copy `.env.example` to `.env` and set your keys:

```bash
cp .env.example .env   # Windows: copy .env.example .env
```

| Variable | Purpose |
|----------|---------|
| `GROQ_API_KEY` | Groq chat API (default provider) |
| `LLM_PROVIDER` | `groq` or `ollama` (for fine-tuned local model) |
| `OLLAMA_CHAT_MODEL` | Ollama model name after export (e.g. `legal-assistant-lora`) |
| `EMBEDDING_MODEL` | Ollama embedding model (`ollama pull` first) |

Shared RAG logic lives in `rag_core.py`. The app loads a **persistent** FAISS index under `vectorstore/`.

---

## Open-source fine-tuning (QLoRA)

1. **Build training data** from PDFs:
   ```bash
   python training/prepare_dataset.py --pdf pdfs/your.pdf --synthetic --max-examples 50
   ```
   Review and edit `data/legal_rag_sft.jsonl` (remove placeholders).

2. **Install training dependencies** (GPU recommended):
   ```bash
   pip install -r requirements-train.txt
   ```

3. **Fine-tune**:
   ```bash
   python training/finetune_unsloth.py --dataset data/legal_rag_sft.jsonl
   ```

4. **Export to Ollama** — follow `training/EXPORT_OLLAMA.md`, then set `LLM_PROVIDER=ollama` in `.env`.

5. **Evaluate** (after indexing a PDF):
   ```bash
   copy data\eval.sample.jsonl data\eval.jsonl
   python training/eval.py --eval-file data/eval.jsonl
   ```

---

If you encounter any issues, feel free to reach out or check the documentation for the tools mentioned above.
