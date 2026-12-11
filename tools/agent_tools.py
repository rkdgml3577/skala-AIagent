"""LLM 에 바인딩되는 tool-calling 도구.

슬라이드의 Tool 설계 4원칙을 반영한다:
- 명확한 이름: 기능이 이름만으로 유추되도록
- 상세한 description: docstring 이 곧 Agent 의 호출 판단 근거
- 최소 권한: 각 도구는 한 가지 일만, 필요한 입력만 받음
- 오류 처리: 실패 시 Agent 가 이해할 명확한 오류 문자열 반환
"""

from __future__ import annotations

from langchain_core.tools import tool

from tools.premium_calc import premium_calc as _premium_calc
from tools.product_lookup import CATALOG
from tools.rag_search import rag_search as _rag_search


@tool
def search_policy_clauses(query: str) -> str:
    """보험 '약관'에서 질문과 관련된 조항을 검색한다.

    보장 범위·면책·특약·지급 조건 등 약관 내용을 확인해야 할 때 호출한다.
    일반 상담(상품 추천, 가격)에는 호출하지 않는다.

    Args:
        query: 확인할 내용을 담은 자연어 질의 (예: "뇌출혈 보장 여부").

    Returns:
        관련 약관 발췌와 출처(상품명·조항). 결과가 없으면 그 사실을 문자열로 알린다.
    """
    hits = _rag_search(query, k=3)
    if not hits:
        return "검색 결과 없음: 관련 약관 조항을 찾지 못했습니다. 답을 지어내지 마세요."
    blocks = []
    for h in hits:
        m = h["metadata"]
        blocks.append(f"[출처: {m.get('product_name')} {m.get('section')}] {h['text']}")
    return "\n\n".join(blocks)


@tool
def calculate_premium(product_id: str, age: int, sex: str = "M") -> str:
    """지정한 상품·고객 조건으로 '월 보험료'를 계산한다.

    고객이 가격/보험료/견적을 물을 때 호출한다. 숫자를 직접 추정하지 말고
    반드시 이 도구로 계산한다.

    Args:
        product_id: 상품 id (예: "cancer-A"). 취급 상품 목록의 id 여야 한다.
        age: 고객 나이(만).
        sex: 성별 "M" 또는 "F". 기본 "M".

    Returns:
        계산된 월 보험료와 조건 문자열. 입력이 유효하지 않으면 오류 메시지.
    """
    # --- 도구 단계 필수 상태 검증 (노드 가드와 별개의 이중 안전망) ---
    valid_ids = {p["id"] for p in CATALOG}
    if not product_id or product_id not in valid_ids:
        return f"오류: 유효하지 않은 product_id '{product_id}'. 다음 중 하나여야 합니다: {', '.join(sorted(valid_ids))}"
    try:
        age = int(age)
    except (TypeError, ValueError):
        return f"오류: age 는 정수여야 합니다 (받은 값: {age!r}). 고객 나이를 먼저 확인하세요."
    if not (0 < age < 120):
        return f"오류: age 가 허용 범위(1~119)를 벗어났습니다: {age}"
    if sex not in ("M", "F"):
        return f"오류: sex 는 'M' 또는 'F' 여야 합니다 (받은 값: {sex!r})"

    r = _premium_calc(product_id=product_id, age=age, sex=sex)
    if "error" in r:
        return f"오류: {r['error']}"
    c = r["conditions"]
    return f'{r["product"]} 월 보험료 {r["monthly_premium"]:,}원 (만 {c["age"]}세 / {c["sex"]})'
