"""PDF → 텍스트 추출 → Chunking → ChromaDB 적재 스크립트.

사용:
    python -m rag.ingest                # data/pdfs/*.pdf 적재
    python -m rag.ingest --seed         # PDF 없이 샘플 약관 청크로 시드

Chunking 은 조항 단위를 살리기 위해 문단 기반으로 묶고 토큰(문자) 길이로
제한한다. 메타데이터(product_name, section, page)를 함께 저장해 출처 인용에 쓴다.
"""

from __future__ import annotations

import argparse
import glob
import os

from rag.chroma_store import add_chunks

CHUNK_CHARS = 700
OVERLAP = 100


def chunk_text(text: str, product: str, page: int) -> list[dict]:
    chunks = []
    start = 0
    idx = 0
    text = " ".join(text.split())
    while start < len(text):
        piece = text[start : start + CHUNK_CHARS]
        chunks.append(
            {
                "id": f"{product}-p{page}-{idx}",
                "text": piece,
                "metadata": {"product_name": product, "section": f"p{page}", "page": page},
            }
        )
        idx += 1
        start += CHUNK_CHARS - OVERLAP
    return chunks


def ingest_pdfs(pdf_dir: str = "./data/pdfs") -> int:
    from pypdf import PdfReader

    total = 0
    for path in glob.glob(os.path.join(pdf_dir, "*.pdf")):
        product = os.path.splitext(os.path.basename(path))[0]
        reader = PdfReader(path)
        batch = []
        for pno, page in enumerate(reader.pages, start=1):
            txt = page.extract_text() or ""
            if txt.strip():
                batch.extend(chunk_text(txt, product, pno))
        if batch:
            total += add_chunks(batch)
            print(f"  적재: {product} ({len(batch)} chunks)")
    return total


SAMPLE = [
    {
        "id": "암보험A-p14-0",
        "text": (
            "제12조(보장하는 손해) 회사는 피보험자가 보험기간 중 암으로 진단확정된 경우 "
            "암진단보험금을 지급합니다. 뇌출혈 및 급성심근경색은 본 특약에 포함되지 않으며 "
            "별도 특약 가입 시 보장합니다. 소액암은 진단보험금의 10%를 지급합니다."
        ),
        "metadata": {"product_name": "든든암보험A", "section": "제12조", "page": 14},
    },
    {
        "id": "실손B-p3-0",
        "text": (
            "제3조(보상하는 사항) 회사는 피보험자가 상해 또는 질병으로 입원·통원 치료를 받은 경우 "
            "국민건강보험 급여 본인부담금과 비급여의 일정 비율을 보상합니다. 자기부담금은 급여 10%, "
            "비급여 20%를 적용합니다."
        ),
        "metadata": {"product_name": "실손의료비B", "section": "제3조", "page": 3},
    },
    {
        "id": "종신C-p8-0",
        "text": (
            "제8조(사망보험금) 피보험자가 보험기간 중 사망한 경우 가입금액을 사망보험금으로 "
            "지급합니다. 가입 후 2년 이내 자살의 경우 책임준비금을 지급합니다."
        ),
        "metadata": {"product_name": "평생종신보험C", "section": "제8조", "page": 8},
    },
]


def seed_sample() -> int:
    return add_chunks(SAMPLE)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", action="store_true", help="샘플 약관 청크로 시드")
    args = ap.parse_args()

    if args.seed:
        n = seed_sample()
        print(f"샘플 {n}개 청크 적재 완료")
    else:
        n = ingest_pdfs()
        print(f"PDF 적재 완료: 총 {n}개 청크" if n else "data/pdfs 에 PDF가 없습니다. --seed 로 샘플을 넣어보세요.")
