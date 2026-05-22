"""
ingest.py — MediMind
Run this ONCE to download the medical dataset, chunk it, embed it, and store in MongoDB.

Usage:
    python ingest.py                  # auto-downloads medical Q&A dataset
    python ingest.py --file myfile.pdf  # or use your own medical PDF/txt
"""

import os
import argparse
from dotenv import load_dotenv
from pymongo import MongoClient
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

load_dotenv()

# ── MongoDB setup ─────────────────────────────────────────────────────────────
client = MongoClient(os.getenv("MONGO_URI"))
db     = client[os.getenv("DB_NAME")]
col    = db[os.getenv("CHUNKS_COLLECTION")]

# ── Embedding model ───────────────────────────────────────────────────────────
print("🧠 Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")   # 384-dim vectors

# ── Text splitter (smaller chunks = more precise medical retrieval) ───────────
splitter = RecursiveCharacterTextSplitter(
    chunk_size=350,
    chunk_overlap=60,
    separators=["\n\n", "\n", ".", " ", ""]
)


def download_medical_dataset() -> str:
    """
    Download the MedAlpaca medical Q&A dataset from Hugging Face.
    Contains ~14,000 real medical question-answer pairs from mediqa.
    Saves to medical_dataset.txt and returns the path.
    """
    from datasets import load_dataset

    print("📥 Downloading medical Q&A dataset (mediqa)...")
    print("   This may take a minute on first run...\n")

    ds = load_dataset("medalpaca/medical_meadow_mediqa", split="train")

    path = "medical_dataset.txt"
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in ds:
            question = row.get("input", "").strip()
            answer   = row.get("output", "").strip()
            if question and answer:
                f.write(f"Question: {question}\nAnswer: {answer}\n\n")
                count += 1

    print(f"✅ Saved {count} medical Q&A pairs to {path}")
    return path


def load_text(file_path: str) -> str:
    """Load text from .txt or .pdf file."""
    if file_path.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        text = "\n\n".join(page.extract_text() for page in reader.pages)
        print(f"   Extracted {len(reader.pages)} pages from PDF.")
        return text
    else:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()


def ingest(file_path: str):
    """Main ingestion pipeline: read → chunk → embed → store."""
    print(f"\n📂 Loading: {file_path}")
    text = load_text(file_path)
    print(f"   Total characters: {len(text):,}")

    chunks = splitter.split_text(text)
    print(f"   Total chunks:     {len(chunks):,}")

    # Drop old data for a fresh ingest
    col.drop()
    print("   Cleared existing chunks collection.\n")

    batch_size = 100
    total_inserted = 0

    for i in range(0, len(chunks), batch_size):
        batch      = chunks[i : i + batch_size]
        embeddings = embedder.encode(batch, show_progress_bar=False).tolist()
        docs = [
            {
                "chunk_id":  i + j,
                "text":      chunk,
                "embedding": embeddings[j],
                "source":    os.path.basename(file_path),
                "domain":    "medical",
            }
            for j, chunk in enumerate(batch)
        ]
        col.insert_many(docs)
        total_inserted += len(batch)
        print(f"   ✔ Inserted {total_inserted:,} / {len(chunks):,} chunks")

    print(f"\n✅ MediMind ingestion complete!")
    print(f"   {len(chunks):,} medical chunks stored in MongoDB.")
    print("\n⚠️  Next: create vector search indexes in MongoDB Atlas (see README).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MediMind — ingest medical dataset.")
    parser.add_argument("--file", type=str, help="Path to a custom .txt or .pdf file")
    args = parser.parse_args()

    if args.file:
        ingest(args.file)
    else:
        # Default: auto-download the medical Q&A dataset
        path = download_medical_dataset()
        ingest(path)
