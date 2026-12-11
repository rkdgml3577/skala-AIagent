"""약관 Q&A Agent (tool-calling).

LLM 이 search_policy_clauses 도구를 '스스로 호출'해 약관을 검색하고, 그 결과만
근거로 답한다. 근거가 없으면 모른다고 답한다(환각 금지). 출처를 인용한다.

API 키가 없으면 도구를 직접 호출하는 폴백으로 동작한다.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from llm import HAS_API_KEY
from state import ConsultState
from tools.rag_search import rag_search

_SYSTEM = (
    "너는 보험 약관 Q&A 상담원이다. 보장·약관 관련 질문에는 반드시 "
    "search_policy_clauses 도구로 약관을 먼저 검색한 뒤, 검색 결과에 담긴 내용만 근거로 답하라. "
    "검색 결과에 없는 내용은 추측하지 말고 '제공된 약관에서 확인되지 않습니다'라고 답하라. "
    "답변 끝에 (출처: 상품명 조항) 형식으로 인용하라. 한국어로 간결히."
)


def _last_user_text(state: ConsultState) -> str:
    for m in reversed(state.get("messages", [])):
        if getattr(m, "type", None) == "human":
            return getattr(m, "content", "")
    return ""


def _citations_from_events(events: list[dict]) -> list:
    cites = []
    for ev in events:
        if ev["name"] == "search_policy_clauses":
            q = ev.get("args", {}).get("query", "")
            for h in rag_search(q, k=3):
                m = h["metadata"]
                cites.append({"product_name": m.get("product_name"), "section": m.get("section"), "page": m.get("page")})
    return cites


def qa_node(state: ConsultState) -> dict:
    if HAS_API_KEY:
        from tool_runner import run_tool_agent
        from tools.agent_tools import search_policy_clauses

        answer, events = run_tool_agent(_SYSTEM, state["messages"], [search_policy_clauses])
        return {"messages": [AIMessage(content=answer)], "citations": _citations_from_events(events)}

    # ---- 폴백 (키 없음): 도구 직접 호출 ----
    question = _last_user_text(state)
    hits = rag_search(question, k=3)
    if not hits:
        return {"messages": [AIMessage(content="제공된 약관 데이터가 없어 답변이 어렵습니다.")], "citations": []}
    top = hits[0]
    src = f"{top['metadata'].get('product_name')} {top['metadata'].get('section')}"
    reply = f'약관 발췌에 따르면: "{top["text"][:180]}..."\n(출처: {src})'
    cites = [{"product_name": h["metadata"].get("product_name"), "section": h["metadata"].get("section"), "page": h["metadata"].get("page")} for h in hits]
    return {"messages": [AIMessage(content=reply)], "citations": cites}
