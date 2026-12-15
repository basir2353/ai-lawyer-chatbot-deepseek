"""Run retrieval + generation on eval questions (JSONL with `question` field)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_core import answer_query, get_llm, load_faiss_db, retrieve_docs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-file", default="data/eval.jsonl")
    parser.add_argument("--no-format", action="store_true")
    args = parser.parse_args()

    path = ROOT / args.eval_file
    if not path.is_file():
        print(f"Create {path} from data/eval.sample.jsonl")
        sys.exit(1)

    faiss_db = load_faiss_db()
    if faiss_db is None:
        print("No FAISS index. Ingest a PDF via the app or vector_database.py first.")
        sys.exit(1)

    llm = get_llm()
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            row = json.loads(line)
            q = row["question"]
            docs = retrieve_docs(faiss_db, q)
            ans = answer_query(
                docs,
                llm,
                q,
                format_response=not args.no_format,
            )
            print(f"\n--- Q{i}: {q}\n{ans}\n")


if __name__ == "__main__":
    main()