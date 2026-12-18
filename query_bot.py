import os
from sqlalchemy import make_url
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.vector_stores.postgres import PGVectorStore

DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:password@localhost:5432/cs_rag_db",
)
API_KEY = os.getenv("GEMINI_API_KEY")
TABLE_NAME = "cs_pdf_chunks"  # Matches LlamaIndex's data_<TABLE_NAME>
EMBED_DIM = 3072  # Must match the dimension used during sync_pdfs.py


def build_chat_engine():
    url = make_url(DB_URL)

    Settings.embed_model = GoogleGenAIEmbedding(
        model_name="gemini-embedding-001",
        api_key=API_KEY,
    )
    Settings.llm = GoogleGenAI(
        model="gemini-3.8-flash",
        api_key=API_KEY,
    )

    vector_store = PGVectorStore.from_params(
        database=url.database,
        host=url.host,
        port=url.port or 5432,
        user=url.username,
        password=url.password,
        table_name=TABLE_NAME,
        embed_dim=EMBED_DIM,
    )

    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    memory = ChatMemoryBuffer.from_defaults(token_limit=3000)

    return index.as_chat_engine(
        chat_mode="context",
        memory=memory,
        similarity_top_k=4,
        system_prompt=(
            "You are a Customer Support resolution assistant. Answer strictly using "
            "the retrieved SOP/PDF context. Return numbered step-by-step instructions "
            "and add page metadata when available. If the context "
            "does not contain the answer, say you don't know and recommend escalation."
            "And most important, answer in few lines with more focused answer to the question."
            "Try to answer in short, typically in 3-8 lines"
        ),
    )


def main():
    if not API_KEY:
        raise RuntimeError("Set GEMINI_API_KEY before running query_bot.py")

    chat_engine = build_chat_engine()
    print("CS RAG Bot ready. Type a ticket question or 'exit' to quit.\n")

    while True:
        question = input("Agent> ").strip()
        if not question or question.lower() in {"exit", "quit"}:
            break

        response = chat_engine.chat(question)
        print(f"\nBot> {response}\n")

        if response.source_nodes:
            print("Sources:")
            for node in response.source_nodes:
                meta = node.metadata or {}
                src = meta.get("source_file", "unknown")
                page = meta.get("page_label", meta.get("page", "?"))
                score = f"{node.score:.3f}" if node.score is not None else "n/a"
                print(f"  - {src} (page {page}, score={score})")
            print()


if __name__ == "__main__":
    main()