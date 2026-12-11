# 보험 가입 상담 Agent

멀티 에이전트(Orchestrator + 전문 Agent 3개) 기반 대화형 보험 상담 시스템.
**니즈 파악 → 상품 추천 → 약관 Q&A(RAG) → 보험료 견적 → 가입 안내(HITL)** 를 한 대화에서 처리한다.

> 아키텍처 설계 상세는 [DESIGN.md](DESIGN.md) 참고.

> ⚠️ **모든 보험 상품·약관·보험료는 목(Mock) 데이터입니다.** 실제 상품이 아니며,
> 보험료는 가상의 상품별 기본료 × 연령·성별 계수로 산출한 간단한 규칙 기반 값입니다.
> 이 프로젝트의 목적은 데이터 정교함이 아니라 **에이전트 설계·State·제어 흐름의 정상 동작** 검증입니다.

## 빠른 시작

```bash
# 1. 가상환경 + 의존성
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. 환경변수 (선택 — 없으면 Mock 모드로 동작)
cp .env.example .env        # OPENAI_API_KEY 입력

# 3. 약관 데이터 적재 (샘플)
python -m rag.ingest --seed
#   또는 실제 PDF: data/pdfs/ 에 넣고  python -m rag.ingest

# 4. 상담 시작
python main.py
```

## 동작 모드

| 모드 | 조건 | 동작 |
|---|---|---|
| **LLM** | `OPENAI_API_KEY` 설정 | GPT 로 라우팅(모호한 발화)·tool-calling·응답 생성 |
| **Mock** | 키 없음 | 키워드 규칙으로 그래프 흐름(라우팅·RAG·HITL)을 그대로 시연 |

> 공급자(OpenAI → 다른 LLM) 교체는 [llm.py](llm.py) 한 곳만 수정하면 된다.

## 구조

```
graph.py          StateGraph 조립 + HITL interrupt
state.py          공유 상태 ConsultState
agents/           orchestrator(Hybrid Router) · recommender · qa · quote
tools/            agent_tools(@tool) · rag_search · premium_calc · product_lookup
rag/              ingest(PDF→chunk→Chroma) · chroma_store
tool_runner.py    tool-calling 루프 (호출→실행→결과 반환)
eval/             routing_eval  (rule/llm/hybrid 라우팅 정확도 비교)
tests/            test_scenarios (예외 상황 시나리오 테스트)
main.py           CLI 진입점 (HITL 상담사 입력)
```

## 테스트 & 평가

```bash
# 예외 상황 시나리오 테스트 (필수정보 누락·라우팅 차단·견적 전 가입·HITL 승인/거절)
python -m tests.test_scenarios

# 라우팅 전략 비교 (규칙 / LLM / Hybrid 정확도·오분류·LLM 호출수)
python -m eval.routing_eval --show
```

## 시연 시나리오

```
고객: 40대인데 암보험 알아보려고요, 월 5만원 정도요
 → 상품추천 Agent: 니즈 파악 후 카탈로그 내에서 추천
고객: 이거 뇌출혈도 보장되나요?
 → 약관 Q&A Agent: LLM 이 search_policy_clauses 도구 호출 → 출처 인용
고객: 그럼 얼마예요?
 → 견적 Agent: LLM 이 calculate_premium 도구 호출 → 월 보험료
고객: 가입할게요
 → 🛑 HITL: 그래프 중단 → 상담사 approve/reject
```

## 그래프 구조 확인

```bash
python graph.py        # Mermaid 다이어그램 출력
```
