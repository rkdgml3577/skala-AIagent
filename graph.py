"""StateGraph 조립 + HITL interrupt.

흐름:
    START → orchestrator → (조건부 라우팅) → recommend | qa | quote | confirm → END

confirm 노드는 가입 확정 직전에 interrupt() 로 그래프를 멈추고 상담사(사람)
입력을 기다린다. 이것이 HITL 설계의 핵심이다.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agents.orchestrator import orchestrator_node, route_selector
from agents.qa import qa_node
from agents.quote import quote_node
from agents.recommender import recommender_node
from state import ConsultState


def confirm_node(state: ConsultState) -> dict:
    """가입 확정 — 사람(상담사)에게 제어를 넘긴다 (HITL)."""
    payload = {
        "message": "⚠️ 가입 확정 요청입니다. 계약·고지의무 관련으로 상담사 확인이 필요합니다.",
        "quote": state.get("quote"),
        "customer_needs": state.get("customer_needs"),
    }
    # 여기서 그래프가 멈추고, 상담사의 'approve'/'reject' 입력으로 재개된다.
    decision = interrupt(payload)

    if str(decision).lower().startswith("approve"):
        reply = "상담사 확인이 완료되어 가입 접수되었습니다. 세부 계약 절차를 담당 상담사가 안내드립니다."
        return {"stage": "done", "awaiting_human": False, "messages": [AIMessage(content=reply)]}

    reply = "상담사 검토 결과 보류되었습니다. 조건을 다시 조정해 보시겠어요?"
    return {"stage": "quote", "awaiting_human": False, "messages": [AIMessage(content=reply)]}


def build_graph():
    g = StateGraph(ConsultState)

    g.add_node("orchestrator", orchestrator_node)
    g.add_node("recommend", recommender_node)
    g.add_node("qa", qa_node)
    g.add_node("quote", quote_node)
    g.add_node("confirm", confirm_node)

    g.add_edge(START, "orchestrator")
    g.add_conditional_edges(
        "orchestrator",
        route_selector,
        {"recommend": "recommend", "qa": "qa", "quote": "quote", "confirm": "confirm"},
    )
    for node in ("recommend", "qa", "quote", "confirm"):
        g.add_edge(node, END)

    # 체크포인터가 있어야 interrupt/resume 이 동작한다.
    return g.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    # 그래프 구조 출력 (Mermaid)
    graph = build_graph()
    print(graph.get_graph().draw_mermaid())
