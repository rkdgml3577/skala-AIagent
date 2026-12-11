"""견적 Agent (tool-calling).

LLM 이 calculate_premium 도구를 '스스로 호출'해 보험료를 산출한다. 직접 계산하지
않는다. 추천된 상품 id 와 고객 나이를 참고정보로 받는다.

도구가 실제로 호출되면, 그 결과를 구조화해 state['quote'] 에 저장한다
(가입확정 HITL 가드가 이 값을 요구하기 때문).

API 키가 없으면 도구를 직접 호출하는 폴백으로 동작한다.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from llm import HAS_API_KEY
from state import ConsultState
from tools.premium_calc import premium_calc

_SYSTEM = (
    "너는 보험 견적 상담원이다. 고객이 가격·보험료·견적을 물으면 반드시 "
    "calculate_premium 도구로 계산한다. 숫자를 직접 추정하지 마라. "
    "참고정보의 추천 상품 id 와 고객 나이를 사용한다. 나이를 모르면 도구를 부르지 말고 나이를 되묻는다. "
    "계산 후 '가입을 원하시면 가입할게요 라고 말씀해 주세요'라고 안내한다. 한국어로 간결히."
)


def _context(state: ConsultState) -> str:
    needs = state.get("customer_needs", {})
    cands = [{"id": c["id"], "name": c["name"]} for c in state.get("candidate_products", [])]
    return f"[참고정보] 추천 상품: {cands} / 고객 나이: {needs.get('age')} / 성별: {needs.get('sex', 'M')}"


def _quote_from_events(events: list[dict]) -> dict | None:
    """calculate_premium 호출 이벤트에서 구조화된 견적을 복원한다."""
    for ev in events:
        if ev["name"] == "calculate_premium":
            args = ev.get("args", {})
            r = premium_calc(
                product_id=args.get("product_id", ""),
                age=args.get("age", 0),
                sex=args.get("sex", "M"),
            )
            if "error" not in r:
                return r
    return None


def quote_node(state: ConsultState) -> dict:
    needs = state.get("customer_needs", {})
    candidates = state.get("candidate_products", [])

    if "age" not in needs:
        return {"messages": [AIMessage(content="견적을 내려면 나이가 필요해요. 나이가 어떻게 되세요?")]}
    if not candidates:
        return {"messages": [AIMessage(content="먼저 어떤 상품을 원하시는지 알려주시면 견적을 내드릴게요.")]}

    if HAS_API_KEY:
        from tool_runner import run_tool_agent
        from tools.agent_tools import calculate_premium

        msgs = list(state["messages"]) + [HumanMessage(content=_context(state))]
        answer, events = run_tool_agent(_SYSTEM, msgs, [calculate_premium])
        quote = _quote_from_events(events)
        out = {"messages": [AIMessage(content=answer)]}
        if quote:
            out["quote"] = quote
        return out

    # ---- 폴백 (키 없음): 도구 직접 호출 ----
    target = candidates[0]
    result = premium_calc(product_id=target["id"], age=needs["age"], sex=needs.get("sex", "M"))
    reply = (
        f"{result['product']} 기준 예상 보험료는 **월 {result['monthly_premium']:,}원** 입니다. "
        f"(조건: 만 {result['conditions']['age']}세 / {result['conditions']['sex']})\n"
        f"가입을 원하시면 '가입할게요' 라고 말씀해 주세요."
    )
    return {"quote": result, "messages": [AIMessage(content=reply)]}
