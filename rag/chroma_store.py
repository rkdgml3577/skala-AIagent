"""ChromaDB 래퍼. 약관/상품공시 청크를 저장·검색한다.

임베딩:
- OPENAI_API_KEY 가 있으면 OpenAI `text-embedding-3-small` 사용
  (multilingual — 한국어 질의-약관 매칭 품질이 좋다).
- 없으면 Chroma 기본(로컬 MiniLM) 으로 폴백.

주의: 적재(ingest)와 검색(search)은 반드시 같은 임베딩으로 해야 한다.
임베딩을 바꾸면 기존 컬렉션을 지우고 다시 적재해야 한다(차원이 다름).
"""

from __future__ import annotations

import os

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_DIR", "./data/chroma")
COLLECTION = "insurance_docs"
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")


def _embedding_function():
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        return embedding_functions.OpenAIEmbeddingFunction(
            api_key=api_key, model_name=EMBED_MODEL
        )
    # 키가 없으면 로컬 기본 임베딩으로 폴백 (한국어 품질은 낮음)
    return embedding_functions.DefaultEmbeddingFunction()


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(
        name=COLLECTION, embedding_function=_embedding_function()
    )


def add_chunks(chunks: list[dict]) -> int:
    """chunks: [{id, text, metadata}] 를 적재."""
    col = get_collection()
    col.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    return len(chunks)


def search(query: str, k: int = 3) -> list[dict]:
    """질의와 유사한 청크 top-k 를 반환."""
    col = get_collection()
    if col.count() == 0:
        return []
    res = col.query(query_texts=[query], n_results=k)
    out = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        out.append({"text": doc, "metadata": meta, "distance": dist})
    return out
