# RAG Chatbot (LangGraph + FAISS, optional Pinecone)

A compact Retrieval-Augmented Generation (RAG) chatbot using **LangGraph** for flow control
and **FAISS** for local vector search (works offline). You can switch to Pinecone by setting env vars.

## Quickstart
```bash
pip install -r requirements.txt

# Ingest sample documents to local FAISS index
python ingest.py

# Run chat (mock mode; no key needed)
python app.py --mock --query "What is RAG?"

# Or with OpenAI
export OPENAI_API_KEY=sk-...
python app.py --query "How does the pipeline work?"
```

## Files
- `ingest.py` – builds FAISS index from `data/*.md`
- `app.py` – minimal RAG chat with LangGraph
- `tests/test_rag.py` – sanity test for mock mode
- `data/sample_knowledge.md` – toy docs

## Pinecone (optional)
Set `PINECONE_API_KEY` and `PINECONE_INDEX` to use Pinecone instead of FAISS.
