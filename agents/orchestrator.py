"""Orchestrator Agent — Hybrid Router · 맥락 유지 · HITL 트리거.

라우팅 전략(ROUTER_MODE 로 전환, 기본 hybrid):
- rule   : 키워드 신호만 사용. 신호 없으면 recommend. (결정적·빠름)
- llm    : 항상 LLM 분류. (유연하나 덜 결정적)
- hybrid : 명확한 요청(키워드 신호 O)은 규칙으로, 모호한 요청(신호 X)만 LLM 분류.
           → 안정성과 유연성의 절충.

어떤 모드든 분류 결과에 '전제조건 가드레일'을 적용한다(§_apply_guards):
견적은 추천 상품이 있어야, 가입확정은 견적이 있어야 전환된다.
"""

from __future__ import annotations

import os

from llm import HAS_API_KEY, chat
from state import ConsultState

ROUTES = ["recommend", "qa", "quote", "confirm"]
ROUTER_MODE = os.getenv("ROUTER_MODE", "hybrid")  # rule | llm | hybrid

# 신호 키워드 — STRONG(거의 오분류 없음) / WEAK(문맥 따라 오분류 가능) 2단계.
# rule 모드는 STRONG+WEAK 를 모두 쓰고, hybrid 는 STRONG 만 규칙으로 처리하고
# WEAK(또는 신호 없음)는 LLM 에 넘긴다. (조언 ①: 명확=규칙, 모호=LLM)
STRONG_CONFIRM = ["가입할게요", "가입하겠", "계약할", "신청할", "들게요"]
WEAK_CONFIRM = ["가입하", "계약", "가입할"]
STRONG_QUOTE = ["얼마", "견적", "보험료", "월납", "얼마나"]
WEAK_QUOTE = ["가격", "비용"]
STRONG_QA = ["약관", "면책", "조항", "특약", "보상", "포함"]
WEAK_QA = ["보장", "되나요", "되요", "돼요"]  # '걱정돼요' 등에 오매칭 → hybrid 는 LLM 으로

CONFIRM_KW = STRONG_CONFIRM + WEAK_CONFIRM
QUOTE_KW = STRONG_QUOTE + WEAK_QUOTE
QA_KW = STRONG_QA + WEAK_QA

_ROUTER_SYSTEM = (
    "너는 보험 상담 라우터다. 고객 발화를 다음 중 하나로만 분류해 한 단어로 답하라: "
    "recommend(상품 탐색/니즈/그 외 전부), qa(특정 보장·약관 내용 질문), "
    "quote(가격·보험료·견적을 명시적으로 물음), confirm(가입·계약을 명시적으로 하겠다 함). "
    "짧거나 애매하면 recommend. 오직 하나의 라벨만 출력."
)


def _signal_route(text: str) -> str | None:
    """전체 키워드(STRONG+WEAK)로 판단. rule 모드용. 없으면 None."""
    if any(k in text for k in CONFIRM_KW):
        return "confirm"
    if any(k in text for k in QUOTE_KW):
        return "quote"
    if any(k in text for k in QA_KW):
        return "qa"
    return None


def _strong_signal(text: str) -> str | None:
    """STRONG 키워드만으로 판단. hybrid 가 규칙으로 확정하는 신호. 없으면 None."""
    if any(k in text for k in STRONG_CONFIRM):
        return "confirm"
    if any(k in text for k in STRONG_QUOTE):
        return "quote"
    if any(k in text for k in STRONG_QA):
        return "qa"
    return None


def _llm_route(text: str) -> str:
    """LLM 분류. 키가 없으면 recommend 로 안전 폴백."""
    if not HAS_API_KEY:
        return "recommend"
    label = chat(_ROUTER_SYSTEM, text, temperature=0).strip().lower()
    return next((r for r in ROUTES if r in label), "recommend")


def classify_route(text: str, mode: str | None = None) -> tuple[str, str]:
    """라우팅 분류(가드 적용 전). Returns (route, source).

    source: 'rule'(키워드), 'llm'(LLM 분류), 'default'(기본 recommend).
    평가 스크립트가 세 모드를 비교할 때도 이 함수를 쓴다.
    """
    mode = mode or ROUTER_MODE

    if mode == "rule":
        kw = _signal_route(text)
        return (kw, "rule") if kw else ("recommend", "default")
    if mode == "llm":
        return (_llm_route(text), "llm")

    # hybrid: STRONG 신호는 규칙으로 확정, WEAK/무신호는 LLM 에 위임
    strong = _strong_signal(text)
    if strong is not None:
        return (strong, "rule")
    return (_llm_route(text), "llm") if HAS_API_KEY else ("recommend", "default")


def _last_user_text(state: ConsultState) -> str:
    for m in reversed(state.get("messages", [])):
        role = getattr(m, "type", None) or (m.get("role") if isinstance(m, dict) else None)
        if role in ("human", "user"):
            return getattr(m, "content", None) or m.get("content", "")
    return ""


def _apply_guards(route: str, state: ConsultState, text: str) -> str:
    """전제조건 가드레일.

    - quote: 추천 상품이 있고 + 가격 키워드가 실제로 있어야 한다. 아니면 recommend.
    - confirm: 견적이 있고 + 가입 키워드가 실제로 있어야 한다. 아니면 quote/recommend.
    """
    has_candidates = bool(state.get("candidate_products"))
    has_quote = bool(state.get("quote"))

    if route == "quote":
        if not has_candidates or not any(k in text for k in QUOTE_KW):
            return "recommend"
    if route == "confirm":
        if not any(k in text for k in CONFIRM_KW):
            return "recommend"
        if not has_quote:
            return "quote" if has_candidates else "recommend"
    return route


def orchestrator_node(state: ConsultState) -> dict:
    text = _last_user_text(state)
    route, source = classify_route(text)
    route = _apply_guards(route, state, text)
    return {"route": route, "stage": route, "route_source": source}


def route_selector(state: ConsultState) -> str:
    """조건부 엣지 함수: state['route'] 값으로 분기."""
    return state.get("route", "recommend")
