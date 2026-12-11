"""라우팅 전략 비교 평가.

rule / llm / hybrid 세 전략을 라벨링된 발화셋으로 돌려 정확도와 오분류를 비교한다.
(조언 ③: 규칙·LLM·Hybrid 라우팅의 정확도와 오분류 사례 비교)

실행:
    python -m eval.routing_eval          # 세 전략 비교
    python -m eval.routing_eval --show   # 오분류 상세 출력
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.orchestrator import classify_route  # noqa: E402
from llm import HAS_API_KEY  # noqa: E402

# (발화, 정답 라우트). 명확한 발화 + 모호한 발화를 섞었다.
CASES: list[tuple[str, str]] = [
    # --- 명확 (키워드 신호 O) ---
    ("암보험 알아보려고요", "recommend"),
    ("40대인데 실손 하나 추천해줘", "recommend"),
    ("뇌출혈도 보장돼요?", "qa"),
    ("이 특약 면책사항이 뭐야", "qa"),
    ("환급도 되나요?", "qa"),
    ("얼마예요?", "quote"),
    ("월 보험료 얼마나 나와요", "quote"),
    ("견적 좀 뽑아주세요", "quote"),
    ("가입할게요", "confirm"),
    ("이걸로 계약할게요", "confirm"),
    # --- 모호 (키워드 신호 X → LLM 이 유리할 수 있음) ---
    ("뭔데", "recommend"),
    ("그래서요?", "recommend"),
    ("29살 3만원", "recommend"),
    ("운전을 많이 해서 사고가 걱정돼요", "recommend"),
    ("좀 더 저렴한 거 없을까요", "recommend"),
    ("애기 보험 알아보는 중이에요", "recommend"),
    # --- 함정 (규칙이 틀리기 쉬운 것) ---
    ("가입 절차는 어떻게 되나요?", "qa"),       # '가입' 있지만 확정 아님 (절차 문의)
    ("보장 잘 되는 걸로 추천해줘", "recommend"),  # '보장' 있지만 추천 요청
]

MODES = ["rule", "llm", "hybrid"]


def evaluate(mode: str) -> tuple[int, list[tuple[str, str, str, str]], int]:
    correct = 0
    misses = []
    llm_calls = 0
    for text, gold in CASES:
        pred, source = classify_route(text, mode=mode)
        if source == "llm":
            llm_calls += 1
        if pred == gold:
            correct += 1
        else:
            misses.append((text, gold, pred, source))
    return correct, misses, llm_calls


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true", help="오분류 상세 출력")
    args = ap.parse_args()

    total = len(CASES)
    print(f"테스트 케이스: {total}개 | LLM 사용 가능: {HAS_API_KEY}\n")
    print(f"{'전략':<8}{'정확도':>12}{'오분류':>8}{'LLM호출':>9}")
    print("-" * 38)

    results = {}
    for mode in MODES:
        correct, misses, llm_calls = evaluate(mode)
        results[mode] = misses
        acc = correct / total * 100
        print(f"{mode:<8}{correct}/{total} ({acc:4.0f}%){len(misses):>7}{llm_calls:>7}/{total}")

    if args.show:
        for mode in MODES:
            misses = results[mode]
            print(f"\n[{mode}] 오분류 {len(misses)}건")
            for text, gold, pred, source in misses:
                print(f'  "{text}"  정답={gold} / 예측={pred} ({source})')

    if not HAS_API_KEY:
        print("\n※ API 키가 없어 llm/hybrid 는 LLM 분류 대신 recommend 로 폴백됩니다.")
        print("  정확한 비교는 OPENAI_API_KEY 설정 후 실행하세요.")


if __name__ == "__main__":
    main()
