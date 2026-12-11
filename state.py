"""공유 상태(State) 정의.

모든 Agent 노드가 이 단일 State를 읽고 쓴다. 멀티턴·멀티에이전트
대화에서 맥락 일관성을 유지하는 근간이다.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class ConsultState(TypedDict, total=False):
    # 전체 대화 이력 (add_messages 리듀서로 누적)
    messages: Annotated[list, add_messages]

    # 고객 니즈: {age, purpose, budget, existing_coverage, ...}
    customer_needs: dict

    # 추천된 상품 후보 목록
    candidate_products: list

    # 산출된 견적: {product, monthly_premium, conditions}
    quote: dict | None

    # 라우팅 단계: routing | recommend | qa | quote | confirm | done
    stage: str

    # 직전 라우팅 결정 (디버깅/로그용)
    route: str

    # 라우팅 출처: rule | llm | default (Hybrid Router 분석용)
    route_source: str

    # HITL 대기 플래그
    awaiting_human: bool

    # 약관 Q&A 출처 (상품명, 조항, 페이지)
    citations: list
