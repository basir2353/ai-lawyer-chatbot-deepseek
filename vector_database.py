"""
Build or refresh the FAISS index from a PDF.

Usage:
  python vector_database.py
  python vector_database.py --pdf pdfs/your.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rag_core import FAISS_DB_PATH, PDFS_DIR, ingest_pdf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=str, default=None, help="PDF path (default: first in pdfs/)")
    args = parser.parse_args()

    PDFS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = Path(args.pdf) if args.pdf else None
    if pdf_path is None:
        pdfs = sorted(PDFS_DIR.glob("*.pdf"))
        if not pdfs:
            print(f"Add a PDF to {PDFS_DIR} or pass --pdf")
            return
        pdf_path = pdfs[0]

    ingest_pdf(pdf_path)
    print(f"Indexed {pdf_path} -> {FAISS_DB_PATH}")


if __name__ == "__main__":
    main()