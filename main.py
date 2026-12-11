"""CLI 진입점 — 보험 가입 상담 Agent 를 대화형으로 실행한다.

실행:
    python -m rag.ingest --seed      # (최초 1회) 샘플 약관 적재
    python main.py                   # 상담 시작

HITL: 가입 확정 시 그래프가 멈추면, 콘솔에서 상담사 역할로 approve/reject 를 입력한다.
"""

from __future__ import annotations

import uuid

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from graph import build_graph
from llm import HAS_API_KEY, MODEL


def _print_new_ai(result: dict) -> None:
    """가장 최근 AI 메시지 하나만 출력한다 (state 는 전체 이력을 누적하므로)."""
    for m in reversed(result.get("messages", [])):
        if getattr(m, "type", None) == "ai":
            print(f"\n🤖 상담원: {m.content}\n")
            return


def main() -> None:
    graph = build_graph()
    thread = {"configurable": {"thread_id": str(uuid.uuid4())}}

    print("=" * 60)
    print("  보험 가입 상담 Agent (멀티 에이전트 + RAG + HITL)")
    print(f"  모드: {'LLM (' + MODEL + ')' if HAS_API_KEY else 'MOCK (API 키 없음)'}")
    print("  종료: 'quit' / 'exit'")
    print("=" * 60)
    print("\n🤖 상담원: 안녕하세요, 어떤 보험을 찾으세요?\n")

    while True:
        try:
            user = input("🙋 고객: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n상담을 종료합니다.")
            return
        if user.lower() in ("quit", "exit", "종료"):
            print("상담을 종료합니다.")
            return
        if not user:
            continue

        result = graph.invoke({"messages": [HumanMessage(content=user)]}, config=thread)

        # HITL interrupt 발생 여부 확인
        state = graph.get_state(thread)
        if state.interrupts:
            payload = state.interrupts[0].value
            print("\n" + "─" * 60)
            print(f"🛑 [HITL] {payload['message']}")
            print(f"    견적: {payload.get('quote')}")
            print(f"    니즈: {payload.get('customer_needs')}")
            decision = input("👩‍💼 상담사 (approve/reject): ").strip() or "reject"
            print("─" * 60)
            result = graph.invoke(Command(resume=decision), config=thread)

        _print_new_ai(result)


if __name__ == "__main__":
    main()
