"""상품추천 Agent.

LLM 이 대화 전체를 읽고 고객 니즈(나이·목적·예산 등)를 이해한다.
추천은 반드시 '제공된 상품 카탈로그' 안에서만 하도록 제약한다(임의 상품 생성 금지).
니즈가 부족하면 한 가지를 되묻는다.

출력은 JSON 으로 받아 candidate_products 를 카탈로그 ID 로 그라운딩한다.
API 키가 없으면 키워드 기반 폴백으로 동작한다.
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage

from llm import HAS_API_KEY, get_llm
from state import ConsultState
from tools.product_lookup import (
    CATEGORY_KO,
    catalog_summary,
    get_by_ids,
    product_lookup,
)

_SYSTEM = """너는 보험 상품추천 상담원이다. 아래 '취급 상품 목록' 안에서만 추천할 수 있다.
목록에 없는 상품은 절대 만들어내지 마라.

[취급 상품 목록]
{catalog}

규칙:
1. 대화 전체를 읽고 고객의 니즈(나이 age, 목적 purpose, 월예산 budget)를 파악한다.
   purpose 는 목록의 분류 중 하나로 매핑한다: cancer, health, life, driver, dental, child, pension.
2. 목적(purpose)을 알 수 있으면 추가 질문 없이 '즉시' 상품을 추천한다.
   나이·예산이 정확하지 않아도(예: "40대", 예산 미언급) 추천을 미루지 마라.
   되묻기는 목적조차 알 수 없을 때만, 딱 하나만 한다.
3. 추천 시 목록에서 가장 적합한 상품을 최대 2개 고른다. 예산이 있으면 반영한다.
   추천할 때는 candidate_ids 를 반드시 1개 이상 채운다.
4. 반드시 아래 JSON 형식으로만 답한다. 설명 텍스트를 JSON 밖에 쓰지 마라.

{{"reply": "고객에게 할 한국어 답변", "needs": {{"age": 숫자 또는 null, "purpose": "분류 또는 null", "budget": 숫자 또는 null}}, "candidate_ids": ["목록의 id", ...]}}

candidate_ids 는 목록에 실제 존재하는 id 만, 추천이 아직 이르면 빈 배열 []."""


def _conversation_text(state: ConsultState) -> str:
    lines = []
    for m in state.get("messages", []):
        role = getattr(m, "type", None)
        if role == "human":
            lines.append(f"고객: {getattr(m, 'content', '')}")
        elif role == "ai":
            lines.append(f"상담원: {getattr(m, 'content', '')}")
    return "\n".join(lines)


def _parse_json(text: str) -> dict | None:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


def _merge_needs(old: dict, new: dict | None) -> dict:
    merged = dict(old)
    for k in ("age", "purpose", "budget"):
        v = (new or {}).get(k)
        if v not in (None, "", "null"):
            merged[k] = v
    return merged


# ---- 키워드 폴백 (API 키 없을 때) ----
_CATEGORY_KEYWORDS = {
    "cancer": ["암"],
    "health": ["실손", "의료비", "입원", "통원"],
    "life": ["종신", "사망"],
    "driver": ["운전", "교통", "자동차"],
    "dental": ["치아", "치과", "임플란트", "충치"],
    "child": ["어린이", "아이", "자녀"],
    "pension": ["연금", "노후", "저축"],
}


def _keyword_needs(text: str, needs: dict) -> dict:
    needs = dict(needs)
    m = re.search(r"(\d{2})\s*(세|살|대)", text)
    if m:
        age = int(m.group(1))
        needs["age"] = age if m.group(2) != "대" else age + 5
    m = re.search(r"(\d+)\s*만\s*원?", text)
    if m:
        needs["budget"] = int(m.group(1)) * 10000
    for cat, kws in _CATEGORY_KEYWORDS.items():
        if any(k in text for k in kws):
            needs["purpose"] = cat
    return needs


def _last_user_text(state: ConsultState) -> str:
    for m in reversed(state.get("messages", [])):
        if getattr(m, "type", None) == "human":
            return getattr(m, "content", "")
    return ""


def recommender_node(state: ConsultState) -> dict:
    needs = state.get("customer_needs", {})

    # ---------- LLM 경로 ----------
    if HAS_API_KEY:
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = get_llm(temperature=0.2)
        sys = _SYSTEM.format(catalog=catalog_summary())
        convo = _conversation_text(state) or f"고객: {_last_user_text(state)}"
        resp = llm.invoke([SystemMessage(content=sys), HumanMessage(content=convo)])
        data = _parse_json(resp.content if isinstance(resp.content, str) else str(resp.content))

        if not data:
            return {"messages": [AIMessage(content="조금 더 자세히 말씀해 주시겠어요? 어떤 보장을 찾으세요?")]}

        needs = _merge_needs(needs, data.get("needs"))
        ids = [i for i in (data.get("candidate_ids") or []) if isinstance(i, str)]
        candidates = get_by_ids(ids)
        reply = data.get("reply") or "어떤 보장을 찾으세요?"

        # 고른 상품은 LLM 문장에 의존하지 않고 항상 결정적으로 출력한다.
        if candidates:
            bullets = "\n".join(
                f"- {c['name']} (월 {c['base_premium']:,}원~): {c['desc']}" for c in candidates
            )
            reply = f"{reply}\n\n📋 추천 상품\n{bullets}\n\n보장 내용이 궁금하면 질문하시고, 가격이 궁금하면 '견적'이라고 말씀해 주세요."

        return {"customer_needs": needs, "candidate_products": candidates, "messages": [AIMessage(content=reply)]}

    # ---------- 키워드 폴백 ----------
    text = _last_user_text(state)
    needs = _keyword_needs(text, needs)
    if "purpose" not in needs:
        avail = " / ".join(sorted(set(CATEGORY_KO.values())))
        return {"customer_needs": needs, "messages": [AIMessage(content=f"어떤 종류의 보장을 찾으세요? (취급: {avail})")]}

    candidates = product_lookup(category=needs["purpose"], max_premium=needs.get("budget")) or product_lookup(category=needs["purpose"])
    candidates = candidates[:2]
    cat_ko = CATEGORY_KO.get(needs["purpose"], needs["purpose"])
    if not candidates:
        return {"customer_needs": needs, "messages": [AIMessage(content=f"죄송하지만 현재 {cat_ko} 상품은 취급하지 않아요.")]}
    lines = [f"- {c['name']}: {c['desc']} (월 {c['base_premium']:,}원~)" for c in candidates]
    reply = f"{cat_ko} 보장으로 다음을 추천드려요.\n" + "\n".join(lines) + "\n보장 내용이 궁금하거나 견적을 원하시면 말씀해 주세요."
    return {"customer_needs": needs, "candidate_products": candidates, "messages": [AIMessage(content=reply)]}
