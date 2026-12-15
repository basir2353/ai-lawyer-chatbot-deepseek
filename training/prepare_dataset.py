"""
Build supervised fine-tuning data from PDF chunks (RAG-style: context + question -> answer).

Usage:
  python training/prepare_dataset.py --pdf pdfs/your.pdf --max-examples 50
  python training/prepare_dataset.py --synthetic   # requires GROQ_API_KEY in .env
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_core import create_chunks, load_pdf  # noqa: E402

load_dotenv(ROOT / ".env")

OUTPUT_PATH = ROOT / "data" / "legal_rag_sft.jsonl"
INSTRUCTION = (
    "Answer the legal question using only the provided context. "
    "If the context is insufficient, say you cannot answer from the available information."
)


def chunk_to_training_row(context: str, question: str, answer: str) -> dict:
    user_block = f"Context:\n{context}\n\nQuestion: {question}"
    return {
        "instruction": INSTRUCTION,
        "input": user_block,
        "output": answer,
    }


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def synthetic_qa_from_chunk(chunk_text: str, llm) -> tuple[str, str] | None:
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Generate one realistic legal question answerable ONLY from the text. "
                "Return JSON with keys question and answer. No markdown.",
            ),
            ("human", "Text:\n{chunk}"),
        ]
    )
    chain = prompt | llm
    try:
        raw = chain.invoke({"chunk": chunk_text[:3500]})
        text = raw.content if hasattr(raw, "content") else str(raw)
        data = json.loads(text)
        return data["question"], data["answer"]
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=str, help="Path to a PDF under pdfs/")
    parser.add_argument("--max-examples", type=int, default=30)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use Groq to generate Q&A pairs from chunks (review output before training)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(OUTPUT_PATH),
        help="Output JSONL path",
    )
    args = parser.parse_args()

    pdf_dir = ROOT / "pdfs"
    pdf_path = Path(args.pdf) if args.pdf else None
    if pdf_path is None:
        pdfs = list(pdf_dir.glob("*.pdf"))
        if not pdfs:
            print("No PDF found. Add a file to pdfs/ or pass --pdf path.")
            sys.exit(1)
        pdf_path = pdfs[0]

    documents = load_pdf(pdf_path)
    chunks = create_chunks(documents)
    if not chunks:
        print("No chunks from PDF.")
        sys.exit(1)

    rows: list[dict] = []
    sampled = random.sample(chunks, min(args.max_examples, len(chunks)))

    llm = None
    if args.synthetic:
        from rag_core import get_llm

        llm = get_llm()

    for doc in sampled:
        text = doc.page_content
        if args.synthetic and llm:
            pair = synthetic_qa_from_chunk(text, llm)
            if pair:
                q, a = pair
                rows.append(chunk_to_training_row(text, q, a))
        else:
            rows.append(
                chunk_to_training_row(
                    text,
                    "Summarize the key legal point in this excerpt.",
                    "REPLACE_WITH_HUMAN_REVIEWED_ANSWER",
                )
            )

    out = Path(args.output)
    write_jsonl(rows, out)
    print(f"Wrote {len(rows)} examples to {out}")
    if not args.synthetic:
        print("Edit placeholders in the JSONL before fine-tuning, or re-run with --synthetic.")


if __name__ == "__main__":
    main()