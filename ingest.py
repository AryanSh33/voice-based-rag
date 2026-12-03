import os
from pathlib import Path

import chromadb
import pypdfium2 as pdfium

# STORAGE_DIR points both at a persistent disk when hosted (e.g. Render); locally they sit next to the code.
_STORAGE = Path(os.environ.get("STORAGE_DIR", Path(__file__).parent))
DATA_DIR = _STORAGE / "data"
DB_DIR = _STORAGE / "chroma_db"


def chunk_text(text, size=1000, overlap=200):
    """Split text into ~size-char chunks with overlap, breaking on whitespace."""
    assert 0 <= overlap < size
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start, end)
            end = cut if cut > start + overlap else end
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return [c for c in chunks if c]


def get_collection(db_dir=DB_DIR, collection="docs"):
    client = chromadb.PersistentClient(path=str(db_dir))
    return client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})


def ingest_pdf(pdf_path, col=None):
    """Chunk one PDF and replace its chunks in the collection. Returns the chunk count."""
    col = col if col is not None else get_collection()
    pdf_path = Path(pdf_path)
    pdf = pdfium.PdfDocument(str(pdf_path))
    ids, docs, metas = [], [], []
    for page_no, page in enumerate(pdf, start=1):
        # shortcut: no OCR, scanned PDFs yield nothing; add OCR if such PDFs show up.
        text = " ".join(page.get_textpage().get_text_range().split())
        for i, chunk in enumerate(chunk_text(text)):
            ids.append(f"{pdf_path.stem}-p{page_no}-c{i}")
            docs.append(chunk)
            metas.append({"source": pdf_path.name, "page": page_no, "chunk": i})
    pdf.close()
    col.delete(where={"source": pdf_path.name})  # drop stale chunks so an edited PDF never leaves leftovers
    for b in range(0, len(ids), 500):
        col.upsert(ids=ids[b:b + 500], documents=docs[b:b + 500], metadatas=metas[b:b + 500])
    return len(ids)


def delete_document(name, data_dir=DATA_DIR, col=None):
    """Remove a PDF's chunks from the index and its file from data_dir."""
    (col if col is not None else get_collection()).delete(where={"source": name})
    (Path(data_dir) / name).unlink(missing_ok=True)


def ingest(data_dir=DATA_DIR, db_dir=DB_DIR, collection="docs"):
    """Index every PDF in data_dir."""
    col = get_collection(db_dir, collection)
    for pdf_path in sorted(Path(data_dir).glob("*.pdf")):
        print(f"{pdf_path.name}: {ingest_pdf(pdf_path, col)} chunks")
    return col


def retrieve(query, k=4, db_dir=DB_DIR, collection="docs"):
    """Return the k chunks closest to query, best first, as dicts with text, metadata and distance."""
    col = get_collection(db_dir, collection)
    if col.count() == 0:
        return []
    res = col.query(query_texts=[query], n_results=min(k, col.count()))
    return [
        {"text": doc, **meta, "distance": dist}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


if __name__ == "__main__":
    assert chunk_text("a " * 10, size=6, overlap=2)  # self-check
    col = ingest()
    print("total:", col.count())
    print(col.query(query_texts=["startup schemes"], n_results=2)["metadatas"])
