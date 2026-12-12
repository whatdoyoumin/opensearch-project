import os
import re
import json
import hashlib
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
NDJSON_OUTPUT = Path(os.getenv("NDJSON_OUTPUT", "data/cleaned_papers.ndjson"))
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def clean_text(text: str) -> str:
    text = re.sub(r"-\s*\n\s*", "", text)  # rejoin hyphenated line breaks
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    start = 0
    length = len(text)
    while start < length:
        end = min(start + size, length)
        yield text[start:end].strip()
        if end == length:
            break
        start += size - overlap


def make_chunk_id(filename: str, page_num: int, chunk_idx: int) -> str:
    raw = f"{filename}::p{page_num}::c{chunk_idx}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def process_pdfs():
    pdf_files = sorted(DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {DATA_DIR.resolve()}")
        return

    NDJSON_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    total_chunks = 0

    with NDJSON_OUTPUT.open("w", encoding="utf-8") as out_f:
        for pdf_path in pdf_files:
            print(f"Processing {pdf_path.name}...")
            reader = PdfReader(str(pdf_path))
            paper_slug = pdf_path.stem

            for page_idx, page in enumerate(reader.pages, start=1):
                raw_text = page.extract_text() or ""
                cleaned = clean_text(raw_text)
                if len(cleaned) < 40:
                    continue

                for chunk_idx, chunk in enumerate(chunk_text(cleaned)):
                    doc = {
                        "chunk_id": make_chunk_id(pdf_path.name, page_idx, chunk_idx),
                        "source_file": pdf_path.name,
                        "topic_tag": paper_slug,
                        "page": page_idx,
                        "chunk_index": chunk_idx,
                        "text": chunk,
                    }
                    out_f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                    total_chunks += 1

    print(f"Wrote {total_chunks} chunks from {len(pdf_files)} PDFs to {NDJSON_OUTPUT}")


if __name__ == "__main__":
    process_pdfs()