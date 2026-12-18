# CS_RAG_Bot

Customer Support RAG Chatbot — Technical Architecture & Demo ReferenceTarget Audience: 

- **LLM:** `gemini-3.8-flash`
- **Embeddings:** `gemini-embedding-001`
- **Orchestration:** LlamaIndex + PyMuPDF
- **Storage:** PostgreSQL + `pgvector` (`ingested_files`, `data_cs_pdf_chunks`)
- **Change Tracking:** SHA-256 content hash per `source_file`

## Runbook
1. Set `GEMINI_API_KEY` and `DATABASE_URL` in PowerShell.
2. Ingest/sync PDFs: `python sync_pdfs.py`
3. Verify in pgAdmin 4 (`ingested_files` & `data_cs_pdf_chunks`).
4. Query via CLI: `python query_bot.py` (`exit` or `Ctrl+C` to quit).
