"""LLM 클라이언트 헬퍼 (OpenAI).

OPENAI_API_KEY 가 있으면 실제 GPT 를 호출하고, 없으면 Mock 모드로
동작해 API 키 없이도 그래프 흐름(라우팅·HITL)을 시연할 수 있게 한다.

공급자를 바꾸려면 이 파일만 수정하면 된다 — 모든 Agent 는 chat()/get_llm()
만 사용한다.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
HAS_API_KEY = bool(os.getenv("OPENAI_API_KEY"))


def get_llm(temperature: float = 0.2):
    """ChatOpenAI 인스턴스를 반환. 키가 없으면 None."""
    if not HAS_API_KEY:
        return None
    from langchain_openai import ChatOpenAI

    # base_url 을 바꾸면 OpenAI 호환 엔드포인트(사내 Gateway 등)도 사용 가능하다.
    kwargs = {"model": MODEL, "temperature": temperature, "max_tokens": 1024}
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


def chat(system: str, user: str, temperature: float = 0.2) -> str:
    """간단한 single-turn 호출. Mock 모드면 안내 문구를 반환."""
    llm = get_llm(temperature)
    if llm is None:
        return f"[MOCK 응답] (OPENAI_API_KEY 미설정)\nsystem: {system[:60]}...\nuser: {user[:120]}"
    from langchain_core.messages import HumanMessage, SystemMessage

    resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    return resp.content if isinstance(resp.content, str) else str(resp.content)
