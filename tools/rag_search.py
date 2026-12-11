"""RAG 검색 도구. 약관 Q&A Agent 가 사용한다."""

from __future__ import annotations

from rag.chroma_store import search


def rag_search(query: str, k: int = 3) -> list[dict]:
    """질의에 관련된 약관 청크를 반환. 각 항목에 출처 메타데이터 포함."""
    return search(query, k=k)
