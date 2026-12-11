"""예외 상황 시나리오 테스트 (결정적 — LLM 불필요).

교수님 피드백 반영: 정상 흐름뿐 아니라 아래 예외 상황까지 검증한다.
- 필수 정보 누락 (나이 없이 견적 요청)
- 잘못된 라우팅 방지 (WEAK 키워드 오매칭, 니즈 재진술)
- 견적 전 가입 요청 (가드가 confirm → quote/recommend 로 강등)
- HITL 승인 / 거절
- 보험료 계산의 일관성 (같은 입력 = 같은 결과)
- 도구 단계 입력 검증

실행:
    python -m tests.test_scenarios
"""

from __future__ import annotations

import os
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.types import Command  # noqa: E402

from agents.orchestrator import _apply_guards, classify_route  # noqa: E402
from agents.quote import quote_node  # noqa: E402
from graph import build_graph  # noqa: E402
from tools.agent_tools import calculate_premium  # noqa: E402
from tools.premium_calc import premium_calc  # noqa: E402

_PASS, _FAIL = 0, 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global _PASS, _FAIL
    if cond:
        _PASS += 1
        print(f"  ✅ {name}")
    else:
        _FAIL += 1
        print(f"  ❌ {name}  {detail}")


# ---------------------------------------------------------------------------
def test_missing_required_info():
    """필수 정보 누락: 나이 없이 견적 요청 → 되묻기."""
    print("\n[1] 필수 정보 누락 (나이 없이 견적)")
    state = {"messages": [], "customer_needs": {"purpose": "cancer"}, "candidate_products": [{"id": "cancer-A", "name": "든든암보험A"}]}
    out = quote_node(state)
    msg = out["messages"][0].content
    check("나이를 되묻는다", "나이" in msg, f"→ {msg!r}")
    check("견적(quote)을 만들지 않는다", "quote" not in out)


def test_routing_guards():
    """잘못된 라우팅 방지 + 견적 전 가입 요청."""
    print("\n[2] 라우팅 가드레일")

    # WEAK 키워드 오매칭 방지 (rule 은 틀리지만 분류 함수 자체 동작 확인)
    r, src = classify_route("가입할게요", mode="rule")
    check("'가입할게요' → confirm", r == "confirm", f"→ {r}")

    # 견적 전 가입 요청: 견적(quote) 없음 → confirm 강등
    state_no_quote = {"candidate_products": [{"id": "cancer-A"}]}  # quote 없음
    guarded = _apply_guards("confirm", state_no_quote, "가입할게요")
    check("견적 전 '가입할게요' → confirm 차단(quote 로 강등)", guarded == "quote", f"→ {guarded}")

    # 추천 전 견적 요청: 추천 상품 없음 → recommend 강등
    state_empty = {}
    guarded2 = _apply_guards("quote", state_empty, "얼마예요?")
    check("추천 전 '얼마예요?' → quote 차단(recommend 로 강등)", guarded2 == "recommend", f"→ {guarded2}")

    # 니즈 재진술이 견적으로 오분류되지 않음
    guarded3 = _apply_guards("quote", {"candidate_products": [{"id": "x"}]}, "40살 5만원")
    check("'40살 5만원'(가격키워드 없음) → recommend", guarded3 == "recommend", f"→ {guarded3}")


def test_hitl_approve_reject():
    """HITL 승인 / 거절 — 그래프 중단 후 재개."""
    print("\n[3] HITL 승인 / 거절")
    base_state = {
        "messages": [HumanMessage(content="가입할게요")],
        "customer_needs": {"age": 40, "purpose": "cancer"},
        "candidate_products": [{"id": "cancer-A", "name": "든든암보험A"}],
        "quote": {"product": "든든암보험A", "monthly_premium": 38000, "conditions": {"age": 40, "sex": "M"}},
    }

    for decision, expect_kw in [("approve", "접수"), ("reject", "보류")]:
        graph = build_graph()
        cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
        graph.invoke(dict(base_state), config=cfg)
        st = graph.get_state(cfg)
        check(f"[{decision}] 가입확정 시 그래프 중단(interrupt)", bool(st.interrupts), f"interrupts={st.interrupts}")
        result = graph.invoke(Command(resume=decision), config=cfg)
        last_ai = [m for m in result["messages"] if getattr(m, "type", None) == "ai"][-1]
        check(f"[{decision}] 재개 후 응답에 '{expect_kw}' 포함", expect_kw in last_ai.content, f"→ {last_ai.content!r}")


def test_premium_consistency():
    """보험료 계산 일관성: 같은 입력 = 같은 결과."""
    print("\n[4] 보험료 계산 일관성 (규칙 기반)")
    a = premium_calc("cancer-A", 40, "M")
    b = premium_calc("cancer-A", 40, "M")
    check("같은 입력 → 같은 보험료", a == b, f"{a} vs {b}")
    young = premium_calc("cancer-A", 30, "M")["monthly_premium"]
    old = premium_calc("cancer-A", 50, "M")["monthly_premium"]
    check("나이 많을수록 보험료 높다", old > young, f"30세={young}, 50세={old}")


def test_tool_validation():
    """도구 단계 입력 검증."""
    print("\n[5] 도구 입력 검증 (defense in depth)")
    check("없는 product_id → 오류", "오류" in calculate_premium.invoke({"product_id": "nope", "age": 40}))
    check("나이 범위밖 → 오류", "오류" in calculate_premium.invoke({"product_id": "cancer-A", "age": 999}))
    check("정상 입력 → 금액 반환", "원" in calculate_premium.invoke({"product_id": "cancer-A", "age": 40}))


if __name__ == "__main__":
    print("=" * 56)
    print("  예외 상황 시나리오 테스트")
    print("=" * 56)
    test_missing_required_info()
    test_routing_guards()
    test_hitl_approve_reject()
    test_premium_consistency()
    test_tool_validation()
    print("\n" + "=" * 56)
    print(f"  결과: {_PASS} PASS / {_FAIL} FAIL")
    print("=" * 56)
    sys.exit(1 if _FAIL else 0)
