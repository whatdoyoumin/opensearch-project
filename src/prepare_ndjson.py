import os
import re
import json
import hashlib
from pathlib import Path
from dotenv import load_dotenv

try:
    import fitz  # PyMuPDF (faster, cleaner paragraph block extraction)
    HAS_PYMUPDF = True
except ImportError:
    from pypdf import PdfReader
    HAS_PYMUPDF = False

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
NDJSON_OUTPUT = Path(os.getenv("NDJSON_OUTPUT", "data/cleaned_papers.ndjson"))
MAX_CHUNK_SIZE = 800
MIN_CHUNK_SIZE = 80
OVERLAP_PARAGRAPHS = 1

SECTION_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+|[IVX]+\.\s+)[A-Z][^\n]{2,80}$")
REFERENCES_RE = re.compile(r"^(?:\d+\.?\s+)?(?:references|bibliography)\s*$", re.IGNORECASE)


def extract_pdf_title(pdf_path: Path, doc_or_reader) -> str:
    """Extract embedded PDF title metadata, falling back to first-page largest text or filename."""
    raw_title = ""

    if HAS_PYMUPDF:
        raw_title = (doc_or_reader.metadata.get("title") or "").strip()
        # Fallback: grab the largest font block near the top of page 1
        if not raw_title or raw_title.lower() in {"untitled", "none", "latex"}:
            if len(doc_or_reader) > 0:
                first_page = doc_or_reader[0]
                blocks = first_page.get_text("dict").get("blocks", [])
                candidates = []
                for b in blocks:
                    if b.get("type") != 0:
                        continue
                    for line in b.get("lines", []):
                        for span in line.get("spans", []):
                            txt = span.get("text", "").strip()
                            if len(txt) > 3 and not txt.lower().startswith("arxiv:"):
                                candidates.append((span.get("size", 0), b["bbox"][1], txt))
                if candidates:
                    max_size = max(c[0] for c in candidates)
                    title_parts = [
                        c[2] for c in candidates if c[0] >= max_size - 0.5 and c[1] < 300
                    ]
                    raw_title = " ".join(title_parts).strip()
    else:
        meta = getattr(doc_or_reader, "metadata", None)
        if meta and getattr(meta, "title", None):
            raw_title = meta.title.strip()

    if not raw_title or raw_title.lower() in {"untitled", "none", "latex"}:
        raw_title = pdf_path.stem.replace("_", " ").replace("-", " ").title()

    return re.sub(r"\s+", " ", raw_title)


def extract_paragraphs_from_page(page_obj) -> list[str]:
    """Extract clean paragraphs while preserving paragraph breaks and joining wrapped lines."""
    if HAS_PYMUPDF:
        # Sort blocks top-to-bottom, left-to-right to handle 2-column arXiv layouts
        blocks = page_obj.get_text("blocks")
        blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))
        raw_paragraphs = [b[4] for b in blocks if b[6] == 0 and b[4].strip()]
    else:
        raw_text = page_obj.extract_text() or ""
        raw_paragraphs = re.split(r"\n\s*\n", raw_text)

    cleaned_paragraphs = []
    for para in raw_paragraphs:
        # Rejoin hyphenated line breaks across wrapped lines
        p = re.sub(r"-\s*\n\s*", "", para)
        # Collapse single line breaks inside a paragraph into spaces
        p = re.sub(r"\s*\n\s*", " ", p)
        # Normalize multiple spaces
        p = re.sub(r"\s{2,}", " ", p).strip()
        if len(p) >= 25:  # skip isolated page numbers / headers
            cleaned_paragraphs.append(p)

    return cleaned_paragraphs


def split_oversized_paragraph(paragraph: str, max_size: int = MAX_CHUNK_SIZE) -> list[str]:
    """Split a paragraph larger than max_size along sentence boundaries."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    sub_chunks = []
    current = ""

    for sent in sentences:
        if len(sent) > max_size:
            # Hard fallback only if a single sentence exceeds max_size
            if current:
                sub_chunks.append(current.strip())
                current = ""
            for i in range(0, len(sent), max_size):
                sub_chunks.append(sent[i : i + max_size].strip())
            continue

        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= max_size:
            current = candidate
        else:
            sub_chunks.append(current.strip())
            current = sent

    if current.strip():
        sub_chunks.append(current.strip())
    return sub_chunks


def chunk_by_paragraphs(
    paragraphs: list[str],
    max_size: int = MAX_CHUNK_SIZE,
    overlap_paras: int = OVERLAP_PARAGRAPHS,
) -> list[str]:
    """Group whole paragraphs up to max_size, carrying over trailing paragraphs for context."""
    normalized_paras = []
    for p in paragraphs:
        if len(p) > max_size:
            normalized_paras.extend(split_oversized_paragraph(p, max_size))
        else:
            normalized_paras.append(p)

    chunks = []
    buffer: list[str] = []
    buffer_len = 0

    for para in normalized_paras:
        added_len = len(para) + (2 if buffer else 0)  # +2 for "\n\n"

        if buffer and (buffer_len + added_len > max_size):
            chunks.append("\n\n".join(buffer))
            buffer = buffer[-overlap_paras:] if overlap_paras > 0 else []
            buffer_len = sum(len(p) for p in buffer) + max(0, 2 * (len(buffer) - 1))

            if buffer and (buffer_len + len(para) + 2 > max_size):
                buffer = []
                buffer_len = 0

        buffer.append(para)
        buffer_len += len(para) + (2 if len(buffer) > 1 else 0)

    if buffer:
        chunks.append("\n\n".join(buffer))

    return [c for c in chunks if len(c) >= MIN_CHUNK_SIZE]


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
            print(f"Processing {pdf_path.name} ({'PyMuPDF' if HAS_PYMUPDF else 'pypdf'})...")
            paper_slug = pdf_path.stem
            current_section = "Abstract / Intro"
            hit_references = False

            if HAS_PYMUPDF:
                doc_obj = fitz.open(str(pdf_path))
                paper_title = extract_pdf_title(pdf_path, doc_obj)
                pages = doc_obj
            else:
                reader = PdfReader(str(pdf_path))
                paper_title = extract_pdf_title(pdf_path, reader)
                pages = reader.pages

            print(f"  -> Title: {paper_title}")

            for page_idx, page in enumerate(pages, start=1):
                if hit_references:
                    break

                paragraphs = extract_paragraphs_from_page(page)
                filtered_paragraphs = []

                for p in paragraphs:
                    if REFERENCES_RE.match(p):
                        hit_references = True
                        break
                    if SECTION_RE.match(p):
                        current_section = p
                    filtered_paragraphs.append(p)

                page_chunks = chunk_by_paragraphs(filtered_paragraphs)

                for chunk_idx, chunk in enumerate(page_chunks):
                    doc = {
                        "chunk_id": make_chunk_id(pdf_path.name, page_idx, chunk_idx),
                        "source_file": pdf_path.name,
                        "paper_title": paper_title,
                        "topic_tag": paper_slug,
                        "section": current_section,
                        "page": page_idx,
                        "chunk_index": chunk_idx,
                        "text": chunk,
                    }
                    out_f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                    total_chunks += 1

            if HAS_PYMUPDF:
                doc_obj.close()

    print(f"Wrote {total_chunks} paragraph-aligned chunks from {len(pdf_files)} PDFs to {NDJSON_OUTPUT}")


if __name__ == "__main__":
    process_pdfs()