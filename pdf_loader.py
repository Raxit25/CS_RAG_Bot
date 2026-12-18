from datetime import datetime, timezone
from pathlib import Path
from typing import List

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.readers.file import PyMuPDFReader

from config import CHUNK_OVERLAP, CHUNK_SIZE


def load_pdf_pages(file_path: Path, source_key: str) -> List[Document]:
    """Load a single PDF and return one Document per page with metadata."""
    reader = PyMuPDFReader()
    raw_pages = reader.load(file_path=str(file_path))
    ingested_at = datetime.now(timezone.utc).isoformat()

    documents: List[Document] = []
    for index, page in enumerate(raw_pages):
        text = (page.text or "").strip()
        if not text:
            continue

        page_number = str(page.metadata.get("page_label") or (index + 1))
        documents.append(
            Document(
                text=text,
                metadata={
                    "source_file": source_key,
                    "doc_type": "pdf",
                    "page_number": page_number,
                    "ingested_at": ingested_at,
                },
            )
        )

    return documents


def chunk_documents(documents: List[Document]) -> List[TextNode]:
    """Split page documents into overlapping chunks for embedding."""
    if not documents:
        return []

    splitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    nodes = splitter.get_nodes_from_documents(documents)

    # Keep ingestion timestamps out of embeddings and retrieved context
    for node in nodes:
        node.excluded_embed_metadata_keys = ["ingested_at"]
        node.excluded_llm_metadata_keys = ["ingested_at"]

    return nodes