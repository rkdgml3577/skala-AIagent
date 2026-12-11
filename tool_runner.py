"""tool-calling 루프 헬퍼.

LLM 에 도구를 bind 하고, LLM 이 스스로 도구 호출을 결정하면 실행해 결과를
다시 넣어주는 ReAct 식 루프. 도구 실행 실패는 구조화된 오류로 LLM 에 돌려준다.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from llm import get_llm


def run_tool_agent(
    system: str,
    convo_messages: list,
    tools: list,
    max_steps: int = 4,
    temperature: float = 0.1,
) -> tuple[str, list[dict]]:
    """도구를 쓰는 single-agent 루프.

    Returns:
        (최종 답변 텍스트, 호출된 도구 이벤트 목록[{name, args, result}])
    """
    llm = get_llm(temperature)
    llm_with_tools = llm.bind_tools(tools)
    toolmap = {t.name: t for t in tools}

    msgs = [SystemMessage(content=system)] + list(convo_messages)
    events: list[dict] = []

    for _ in range(max_steps):
        ai = llm_with_tools.invoke(msgs)
        msgs.append(ai)

        tool_calls = getattr(ai, "tool_calls", None) or []
        if not tool_calls:
            return (ai.content if isinstance(ai.content, str) else str(ai.content)), events

        for tc in tool_calls:
            name, args, call_id = tc["name"], tc.get("args", {}), tc["id"]
            tool = toolmap.get(name)
            if tool is None:
                result = f"오류: 알 수 없는 도구 '{name}'"
            else:
                try:
                    result = tool.invoke(args)
                except Exception as e:  # 도구 실패 → 명확한 오류를 LLM 에 반환
                    result = f"도구 실행 오류({name}): {e}"
            events.append({"name": name, "args": args, "result": result})
            msgs.append(ToolMessage(content=str(result), tool_call_id=call_id))

    # 스텝 소진 시: 도구 결과를 근거로 최종 답변을 강제
    final = llm.invoke(msgs + [HumanMessage(content="위 도구 결과만 근거로 최종 답변을 한국어로 작성하라.")])
    return (final.content if isinstance(final.content, str) else str(final.content)), events
