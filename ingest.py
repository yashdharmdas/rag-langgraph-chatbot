from pathlib import Path
from langchain_community.vectorstores import FAISS
from typing import List
import numpy as np
import hashlib

DATA = Path(__file__).parent / "data"
STORE = Path(__file__).parent / "store"

class TinyHashEmbeddings:
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._hash_vec(t) for t in texts]
    def embed_query(self, text: str) -> List[float]:
        return self._hash_vec(text)
    def _hash_vec(self, text: str) -> List[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        # turn 32 bytes into 16-dim vector
        arr = np.frombuffer(h, dtype=np.uint8)[:16].astype(np.float32)
        return (arr / (np.linalg.norm(arr) + 1e-9)).tolist()

def main():
    texts = []
    for p in DATA.glob("*.md"):
        texts.append(p.read_text(encoding="utf-8"))
    if not texts:
        raise SystemExit("No markdown files in ./data")

    embedder = TinyHashEmbeddings()
    vs = FAISS.from_texts(texts, embedder)
    vs.save_local(str(STORE))

if __name__ == "__main__":
    main()
