import os
from pathlib import Path

from llama_index.core import Settings
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

PDF_DIR = Path(os.getenv("PDF_DIR", "./knowledge_base/pdfs"))
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:password@localhost:5432/cs_rag_db",
)
TABLE_NAME = os.getenv("VECTOR_TABLE_NAME", "cs_pdf_chunks")
EMBED_DIM = 3072  # Match the dimension of your chosen Gemini embedding model

CHUNK_SIZE = 512
CHUNK_OVERLAP = 75


def configure_models() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY environment variable is not set.")

    Settings.embed_model = GoogleGenAIEmbedding(
        model_name="gemini-embedding-001",
        api_key=api_key,
    )