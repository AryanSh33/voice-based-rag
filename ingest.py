from pathlib import Path

import chromadb
import pypdfium2 as pdfium

DATA_DIR = Path(__file__).parent / "data"
DB_DIR = Path(__file__).parent / "chroma_db"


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


def ingest(data_dir=DATA_DIR, db_dir=DB_DIR, collection="docs"):
    """Chunk every PDF in data_dir and upsert into a persistent, HNSW-indexed Chroma collection."""
    client = chromadb.PersistentClient(path=str(db_dir))
    col = client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})
    for pdf_path in sorted(Path(data_dir).glob("*.pdf")):
        pdf = pdfium.PdfDocument(str(pdf_path))
        ids, docs, metas = [], [], []
        for page_no, page in enumerate(pdf, start=1):
            # shortcut: no OCR, scanned PDFs yield nothing; add OCR if such PDFs show up.
            text = " ".join(page.get_textpage().get_text_range().split())
            for i, chunk in enumerate(chunk_text(text)):
                # Stable ids make re-runs upsert instead of duplicating.
                ids.append(f"{pdf_path.stem}-p{page_no}-c{i}")
                docs.append(chunk)
                metas.append({"source": pdf_path.name, "page": page_no, "chunk": i})
        # shortcut: upsert never deletes stale chunks of a shrunk PDF; delete where source=... first if PDFs get edited.
        for b in range(0, len(ids), 500):
            col.upsert(ids=ids[b:b + 500], documents=docs[b:b + 500], metadatas=metas[b:b + 500])
        print(f"{pdf_path.name}: {len(ids)} chunks")
    return col


def retrieve(query, k=4, db_dir=DB_DIR, collection="docs"):
    """Return the k chunks closest to query, best first, as dicts with text, metadata and distance."""
    col = chromadb.PersistentClient(path=str(db_dir)).get_collection(collection)
    res = col.query(query_texts=[query], n_results=k)
    return [
        {"text": doc, **meta, "distance": dist}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


if __name__ == "__main__":
    assert chunk_text("a " * 10, size=6, overlap=2)  # self-check
    col = ingest()
    print("total:", col.count())
    print(col.query(query_texts=["startup schemes"], n_results=2)["metadatas"])
