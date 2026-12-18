import hashlib
from pathlib import Path
from typing import Dict, List, Set, Tuple

import psycopg2
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.vector_stores.postgres import PGVectorStore
from sqlalchemy import make_url

from config import DATABASE_URL, EMBED_DIM, PDF_DIR, TABLE_NAME, configure_models
from pdf_loader import chunk_documents, load_pdf_pages


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash by streaming in 1 MB chunks."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as file_obj:
        for block in iter(lambda: file_obj.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def discover_pdfs(base_dir: Path) -> Dict[str, Path]:
    """Find all .pdf files and map relative POSIX path -> Path."""
    if not base_dir.exists():
        raise FileNotFoundError(f"PDF directory does not exist: {base_dir}")

    pdfs: Dict[str, Path] = {}
    for path in sorted(base_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() == ".pdf":
            rel_key = path.relative_to(base_dir).as_posix()
            pdfs[rel_key] = path
    return pdfs


def init_tracking_table(conn) -> None:
    """Create table that tracks processed PDF hashes."""
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS ingested_files (
                source_file TEXT PRIMARY KEY,
                sha256_hash TEXT NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """
        )
    conn.commit()


def fetch_existing_hashes(conn) -> Dict[str, str]:
    """Return {source_file: sha256_hash} for previously indexed PDFs."""
    with conn.cursor() as cur:
        cur.execute("SELECT source_file, sha256_hash FROM ingested_files;")
        return {row[0]: row[1] for row in cur.fetchall()}


def delete_pdf_data(conn, source_file: str) -> None:
    """Delete vector chunks and tracking row for a removed or modified PDF."""
    vector_table = f"data_{TABLE_NAME}"
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s);", (f"public.{vector_table}",))
        exists = cur.fetchone()[0] is not None

        if exists:
            # Safe identifier check + parameterized value
            cur.execute(
                f"DELETE FROM {vector_table} WHERE metadata_->>'source_file' = %s;",
                (source_file,),
            )

        cur.execute(
            "DELETE FROM ingested_files WHERE source_file = %s;",
            (source_file,),
        )
    conn.commit()


def save_file_hash(conn, source_file: str, file_hash: str) -> None:
    """Record or update the SHA-256 hash after successful indexing."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO ingested_files (source_file, sha256_hash, updated_at)
            VALUES (%s, %s, NOW())
            ON CONFLICT (source_file)
            DO UPDATE SET
                sha256_hash = EXCLUDED.sha256_hash,
                updated_at = NOW();
            """,
            (source_file, file_hash),
        )
    conn.commit()


def get_vector_store() -> PGVectorStore:
    """Create a PGVectorStore client from DATABASE_URL."""
    url = make_url(DATABASE_URL)
    return PGVectorStore.from_params(
        database=url.database,
        host=url.host,
        password=url.password,
        port=url.port or 5432,
        user=url.username,
        table_name=TABLE_NAME,
        embed_dim=EMBED_DIM,
    )


def sync_pdfs() -> None:
    """Sync new, modified, and deleted PDFs into pgvector."""
    configure_models()
    current_pdfs = discover_pdfs(PDF_DIR)

    conn = psycopg2.connect(DATABASE_URL)
    try:
        init_tracking_table(conn)
        tracked_hashes = fetch_existing_hashes(conn)

        # 1. Remove chunks for PDFs that were deleted from disk
        deleted_files: Set[str] = set(tracked_hashes.keys()) - set(current_pdfs.keys())
        for rel_key in sorted(deleted_files):
            print(f"[DELETED] {rel_key}")
            delete_pdf_data(conn, rel_key)

        # 2. Identify new or modified PDFs
        changed_files: List[Tuple[str, Path, str]] = []
        for rel_key, file_path in current_pdfs.items():
            file_hash = compute_sha256(file_path)
            if tracked_hashes.get(rel_key) == file_hash:
                print(f"[SKIP]    {rel_key} (unchanged)")
                continue
            print(f"[UPDATED] {rel_key}")
            changed_files.append((rel_key, file_path, file_hash))

        if not changed_files:
            print("PDF index is already up to date.")
            return

        # 3. Load and chunk only changed/new PDFs
        all_documents = []
        for rel_key, file_path, _ in changed_files:
            delete_pdf_data(conn, rel_key)
            all_documents.extend(load_pdf_pages(file_path, rel_key))

        nodes = chunk_documents(all_documents)
        print(f"Generated {len(nodes)} chunks from {len(changed_files)} PDF(s).")

        # 4. Index chunks and commit file hashes only after indexing succeeds
        if nodes:
            vector_store = get_vector_store()
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            VectorStoreIndex(nodes, storage_context=storage_context, show_progress=True)

        for rel_key, _, file_hash in changed_files:
            save_file_hash(conn, rel_key, file_hash)

        print("PDF sync finished successfully.")
    finally:
        conn.close()


if __name__ == "__main__":
    sync_pdfs()