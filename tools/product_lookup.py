"""상품 조회 도구.

상품 카탈로그는 data/products.json 에서 로드한다 (코드 수정 없이 상품 추가 가능).
추천/견적은 반드시 이 카탈로그 안의 상품만 사용한다.
"""

from __future__ import annotations

import json
import os

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PRODUCTS_PATH = os.path.join(_HERE, "data", "products.json")

CATEGORY_KO = {
    "cancer": "암",
    "health": "실손/의료비",
    "life": "종신/사망",
    "driver": "운전자",
    "dental": "치아",
    "child": "어린이",
    "pension": "연금/저축",
}


def load_catalog() -> list[dict]:
    with open(_PRODUCTS_PATH, encoding="utf-8") as f:
        return json.load(f)


CATALOG = load_catalog()


def catalog_summary() -> str:
    """LLM 에 넘길 상품 목록 요약 (추천을 이 안으로 제한하기 위함)."""
    lines = []
    for p in CATALOG:
        cat = CATEGORY_KO.get(p["category"], p["category"])
        lines.append(f'- id={p["id"]} | {p["name"]} | 분류:{cat} | 월{p["base_premium"]:,}원~ | {p["desc"]}')
    return "\n".join(lines)


def get_by_ids(ids: list[str]) -> list[dict]:
    """ID 목록으로 카탈로그에서 상품을 가져온다 (존재하는 것만)."""
    idset = set(ids)
    return [p for p in CATALOG if p["id"] in idset]


def product_lookup(category: str | None = None, max_premium: int | None = None) -> list[dict]:
    """카테고리·예산 조건으로 상품 후보를 조회."""
    items = CATALOG
    if category:
        items = [p for p in items if p["category"] == category]
    if max_premium:
        items = [p for p in items if p["base_premium"] <= max_premium]
    return items
