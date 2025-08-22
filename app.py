import os
import argparse
from pathlib import Path
from rich import print
from langchain_community.vectorstores import FAISS

STORE = Path(__file__).parent / "store"

USE_MOCK = os.getenv("OPENAI_API_KEY") is None

def answer(query: str) -> str:
    # Load FAISS store
    vs = FAISS.load_local(str(STORE), embeddings=None, allow_dangerous_deserialization=True)
    # Use same TinyHashEmbeddings as in ingest
    from ingest import TinyHashEmbeddings
    embedder = TinyHashEmbeddings()

    docs = vs.similarity_search_by_vector(embedder.embed_query(query), k=4)
    context = "\n".join(d.page_content for d in docs)

    if USE_MOCK:
        return f"[MOCK RAG]\nQ: {query}\nContext used:\n{context}\nA: Based on the retrieved snippets, the system explains the topic succinctly."
    else:
        try:
            from openai import OpenAI
            client = OpenAI()
            content = f"Use the provided context to answer succinctly.\n\nContext:\n{context}\n\nQuestion: {query}"
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role":"user","content":content}],
                temperature=0.2,
            )
            return resp.choices[0].message.content
        except Exception as e:
            return f"[FALLBACK MOCK] OpenAI error: {e}\nContext:\n{context}"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, required=True, help="Your question")
    parser.add_argument("--mock", action="store_true", help="Force mock mode")
    args = parser.parse_args()
    if args.mock:
        os.environ.pop("OPENAI_API_KEY", None)
    print(answer(args.query))
