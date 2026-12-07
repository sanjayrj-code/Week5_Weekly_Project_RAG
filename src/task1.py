"""Task 1: Multi-source PDF and CSV ingestion with incremental file hashing."""
from pathlib import Path
import hashlib, json, time
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from .common import DATA, RESULTS, save_json

HASH_FILE = DATA / "database" / "file_hashes.json"
DB_DIR = DATA / "database"
DB_DIR.mkdir(parents=True, exist_ok=True)

def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()

def ingest(chunk_size=700, chunk_overlap=100):
    started = time.perf_counter()
    previous = json.loads(HASH_FILE.read_text()) if HASH_FILE.exists() else {}
    current, pdf_docs, csv_docs = {}, [], []
    skipped = 0

    splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap
)
    for path in sorted((DATA / "pdfs").glob("*.pdf")):
        digest = file_hash(path); current[str(path.relative_to(DATA))] = digest
        if previous.get(str(path.relative_to(DATA))) == digest:
            skipped += 1
            continue
        pages = PyPDFLoader(str(path)).load()
        for page in pages:
            page.metadata.update({"source_type": "pdf", "file_name": path.name})
        pdf_docs.extend(splitter.split_documents(pages))

    for path in sorted((DATA / "csv").glob("*.csv")):
        digest = file_hash(path); current[str(path.relative_to(DATA))] = digest
        if previous.get(str(path.relative_to(DATA))) == digest:
            skipped += 1
            continue
        frame = pd.read_csv(path).fillna("")
        for idx, row in frame.iterrows():
            body = " | ".join(f"{col}: {row[col]}" for col in frame.columns)
            csv_docs.append(Document(page_content=body, metadata={
                "source_type": "csv", "file_name": path.name, "row": int(idx) + 1
            }))

    HASH_FILE.write_text(json.dumps(current, indent=2), encoding="utf-8")
    summary = {
        "pdf_files": len(list((DATA / "pdfs").glob("*.pdf"))),
        "pdf_chunks_new": len(pdf_docs),
        "csv_files": len(list((DATA / "csv").glob("*.csv"))),
        "csv_chunks_new": len(csv_docs),
        "skipped_unchanged": skipped,
        "elapsed_seconds": round(time.perf_counter() - started, 3)
    }
    save_json("task1_ingestion_summary.json", summary)
    print("TASK 1 - INGESTION SUMMARY")
    print(json.dumps(summary, indent=2))
    return pdf_docs + csv_docs

if __name__ == "__main__":
    ingest()
