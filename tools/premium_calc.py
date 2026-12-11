"""보험료 계산 도구 (간단 공식).

LLM 이 직접 숫자를 계산하지 않고 반드시 이 도구에 위임해 정확성을 보장한다.
요율 로직은 Mock 이며, 실제로는 사내 요율 API 로 교체한다.
"""

from __future__ import annotations

from tools.product_lookup import CATALOG


def _find(product_id: str) -> dict | None:
    for p in CATALOG:
        if p["id"] == product_id or p["name"] == product_id:
            return p
    return None


def premium_calc(product_id: str, age: int, sex: str = "M") -> dict:
    """상품·나이·성별로 월 보험료를 산출."""
    product = _find(product_id)
    if not product:
        return {"error": f"상품을 찾을 수 없음: {product_id}"}

    base = product["base_premium"]
    # 나이 가중: 40세 기준, 10세당 ±15%
    age_factor = 1 + (age - 40) / 10 * 0.15
    age_factor = max(0.7, age_factor)
    sex_factor = 1.0 if sex.upper() == "M" else 0.95

    premium = round(base * age_factor * sex_factor / 100) * 100
    return {
        "product": product["name"],
        "monthly_premium": premium,
        "conditions": {"age": age, "sex": sex.upper(), "base": base},
    }
