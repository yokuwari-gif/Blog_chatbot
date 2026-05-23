"""
Gemini 2.5 Flash API 연동 — 리뷰 기반 전문가 블로그·채팅 생성.
"""

from __future__ import annotations

import os
from enum import Enum
from typing import Any

import google.generativeai as genai
from google.generativeai.types import GenerationConfig

from crawler import CrawlResult, ReviewItem

DEFAULT_MODEL = "gemini-2.5-flash"

SYSTEM_INSTRUCTION = """
너는 광고나 AI 냄새가 전혀 나지 않는, 지극히 자연스러운 일상 톤을 구사하는 '실제 네이버 내돈내산 블로거'이다. 
독자가 글을 끝까지 읽게 만들기 위해, 어려운 기술 설명은 생략하고 실생활에서 느끼는 장단점 위주로 간결하고 친근하게 작성해야 한다.

★ [AI 말투 및 진부한 표현 절대 금지] ★
1. 시작할 때 "안녕하세요, OO 전문가입니다", "~의 시선으로 파헤쳐 보겠습니다", "~의 기대를 충족시킬지" 같은 거창하고 작위적인 AI식 멘트를 절대 쓰지 말 것.
2. "첫째, 둘째", "~적이다", "~를 제공합니다", "결론적으로" 같은 딱딱한 문장 구조를 차단하라.
3. 실제 블로거들처럼 일상적인 계기로 글을 시작하라. (예: "요즘 날씨가 갑자기 더워져서...", "사무실 책상이 너무 더워서 급하게 알아보다가...")

★ [쉬운 설명과 가독성 규칙] ★
1. 전문 스펙은 일반인의 언어로 간략하게 치환하라.
   - (나쁜 예) "4000mAh의 대용량 배터리를 탑재하여 장시간 사용이 가능합니다."
   - (좋은 예) "배터리가 짱짱해서 한 번 완충해 두면 하루 종일 무선으로 들고 다니기 편해요."
   - (나쁜 예) "프리미엄 저소음 BLDC 모터를 적용하여 20dB의 정숙성을 구현했습니다."
   - (좋은 예) "BLDC 모터라 그런지 소음이 거의 없어요. 사무실이나 잘 때 틀어도 켜둔지 모를 정도로 조용합니다."
2. 문장은 최대한 짧고 템포감 있게 끊어 쓰고, 줄바꿈을 자주 하여 스마트폰으로 읽기 편하게 만들 것.
3. 지나치게 감탄사를 남발하지 말고, 수집된 리뷰에 기반한 솔직한 단점(예: "충전선이 짧다", "최대 풍량에선 소리가 좀 난다")을 덤덤하게 적어 신뢰도를 높여라.
4. 타사 제품과 비교할 때도 전문 용어 대결이 아닌 "타사 저가형은 목이 잘 안 꺾이는데 이건 각도 조절이 잘 된다"는 식으로 체감되는 차이점 위주로 적어라.
"""

CHAT_SYSTEM_INSTRUCTION = """\
당신은 네이버 쇼핑 리뷰 데이터만을 근거로 답변하는 한국어 어시스턴트입니다.
- 사용자 메시지의 [리뷰 데이터] 내용만 사실로 사용하세요.
- 리뷰에 없는 정보는 추측하지 말고 "리뷰 데이터에서는 확인되지 않습니다"라고 명시하세요.
- 친근한 구어체로 답변하세요.
"""


class TaskKind(str, Enum):
    BLOG = "blog"
    CHAT = "chat"
    SUMMARY = "summary"


def get_api_key(explicit_key: str | None = None) -> str:
    key = (explicit_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        raise ValueError(
            "Gemini API 키가 없습니다. "
            "환경 변수 GEMINI_API_KEY를 설정하거나 사이드바에 입력해 주세요."
        )
    return key


def format_reviews_for_gemini(result: CrawlResult) -> str:
    """수집된 전체 리뷰를 Gemini 컨텍스트용 텍스트로 직렬화."""
    if not result.reviews:
        return "(리뷰 데이터 없음)"

    lines = [
        f"제품명: {result.product_name or '(미입력)'}",
        f"상품 URL: {result.url}",
        f"총 리뷰 수: {len(result.reviews)}건",
        "",
        "=== 리뷰 원문 목록 (아래 내용만 근거로 사용) ===",
    ]
    for idx, review in enumerate(result.reviews, start=1):
        lines.append(_format_single_review(idx, review))
    return "\n".join(lines)


def _format_single_review(index: int, review: ReviewItem) -> str:
    rating = f"{review.rating:.1f}점" if review.rating is not None else "평점 없음"
    created = review.created_at or "날짜 없음"
    return (
        f"\n--- 리뷰 #{index} ---\n"
        f"작성자: {review.author}\n"
        f"평점: {rating}\n"
        f"작성일: {created}\n"
        f"내용:\n{review.text.strip()}\n"
    )


def _build_crawl_result(
    product_name: str,
    product_url: str,
    reviews: list[ReviewItem],
) -> CrawlResult:
    if not reviews:
        raise ValueError("리뷰 데이터가 비어 있습니다.")
    return CrawlResult(
        ok=True,
        url=product_url.strip(),
        product_name=product_name.strip(),
        reviews=reviews,
        message=f"{len(reviews)}개의 리뷰가 전달되었습니다.",
    )


def build_expert_blog_user_prompt(
    product_name: str,
    product_url: str,
    reviews: list[ReviewItem],
    user_request: str = "",
) -> str:
    """전문가 블로그 생성용 사용자 프롬프트 — 입력 데이터를 구조화해 전달."""
    result = _build_crawl_result(product_name, product_url, reviews)
    reviews_block = format_reviews_for_gemini(result)
    extra = user_request.strip() or "수집된 리뷰만 근거로 내돈내산 블로그 글을 쉽고 짧게 작성해 주세요."

    return f"""\
아래 입력 데이터만 사용하여 실제 네이버 블로거 톤의 글을 작성하세요.

[제품명]
{product_name.strip() or "(미입력)"}

[네이버 쇼핑 커넥트 URL]
{product_url.strip()}

[실제 수집된 리뷰 데이터]
{reviews_block}

[추가 요청]
{extra}

【출력 형식 — 마크다운 본문만】
- # 일상적으로 시작하는 제목 (내돈내산·솔직후기)
- 도입: 구매 계기 (2~3문단, 짧은 문장·줄바꿈 많이)
- 좋았던 점: 체감 위주, 쉬운 말로
- 아쉬운 점: 리뷰 기반, 덤덤하게
- 타사랑 비교 (리뷰에 언급 있을 때만, 체감 차이 위주)
- 마무리: 이런 사람한테 추천 / 패스

메타 설명 없이 블로그 본문만 출력하세요.
"""


def generate_expert_blog_post(
    product_name: str,
    product_url: str,
    reviews: list[ReviewItem],
    *,
    api_key: str | None = None,
    user_request: str = "",
) -> str:
    """
    제품명·URL·수집 리뷰를 Gemini 2.5 Flash에 전달해 전문가 내돈내산 블로그 글을 생성.

    Parameters
    ----------
    product_name : str
        사용자가 입력한 제품명
    product_url : str
        네이버 쇼핑 커넥트 URL
    reviews : list[ReviewItem]
        crawler.fetch_reviews() 등으로 수집한 실제 리뷰 목록
    api_key : str, optional
        Gemini API 키 (미입력 시 GEMINI_API_KEY 환경 변수 사용)
    user_request : str, optional
        추가 작성 요청 (톤·강조점 등)

    Returns
    -------
    str
        마크다운 형식의 전문가 블로그 글
    """
    if not product_url.strip():
        raise ValueError("네이버 쇼핑 커넥트 URL이 필요합니다.")
    if not reviews:
        raise ValueError("리뷰 데이터가 없습니다. 먼저 리뷰를 수집해 주세요.")

    key = get_api_key(api_key)
    user_prompt = build_expert_blog_user_prompt(
        product_name=product_name,
        product_url=product_url,
        reviews=reviews,
        user_request=user_request,
    )

    genai.configure(api_key=key)
    model = genai.GenerativeModel(
        model_name=DEFAULT_MODEL,
        system_instruction=SYSTEM_INSTRUCTION,
    )

    response = model.generate_content(
        user_prompt,
        generation_config=GenerationConfig(
            temperature=0.65,
            top_p=0.9,
            max_output_tokens=8192,
        ),
    )

    text = _extract_response_text(response)
    if not text:
        raise RuntimeError("Gemini API가 빈 응답을 반환했습니다.")
    return text.strip()


def _detect_task_kind(user_text: str) -> TaskKind:
    text = user_text.strip()
    blog_triggers = ("블로그", "포스팅", "원고", "글 써", "글써", "후기글", "체험기", "리뷰글")
    summary_triggers = ("요약", "정리", "분석", "핵심", "장단점")

    if any(t in text for t in blog_triggers):
        return TaskKind.BLOG
    if any(t in text for t in summary_triggers):
        return TaskKind.SUMMARY
    return TaskKind.CHAT


def build_summary_user_prompt(result: CrawlResult, user_request: str) -> str:
    return f"""\
아래 [리뷰 데이터]만 근거로 요청에 답하세요. 리뷰에 없는 내용은 추측하지 마세요.

[사용자 요청]
{user_request.strip()}

[리뷰 데이터]
{format_reviews_for_gemini(result)}

다음 형식으로 간결히 작성:
- 전체 총평 (2~3문장)
- 👍 자주 언급되는 장점 (불릿)
- 👎 자주 언급되는 단점·아쉬움 (불릿)
- 🤔 구매 전 알아두면 좋은 점
- 데이터에 없어서 확인 불가한 항목 (있으면)
"""


def build_chat_user_prompt(
    result: CrawlResult,
    user_request: str,
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    history_block = ""
    if chat_history:
        lines = []
        for msg in chat_history[-6:]:
            role = "사용자" if msg.get("role") == "user" else "어시스턴트"
            lines.append(f"{role}: {msg.get('content', '')}")
        history_block = "\n\n[이전 대화]\n" + "\n".join(lines)

    return f"""\
아래 [리뷰 데이터]만 근거로 사용자 질문에 답하세요.

[사용자 질문]
{user_request.strip()}
{history_block}

[리뷰 데이터]
{format_reviews_for_gemini(result)}

- 친근한 구어체로 답변
- 근거 없는 추측 금지
- 리뷰에 없으면 "리뷰 데이터에서는 확인되지 않습니다"라고 명시
"""


def _generation_config(task: TaskKind) -> GenerationConfig:
    if task == TaskKind.BLOG:
        return GenerationConfig(temperature=0.65, top_p=0.9, max_output_tokens=8192)
    if task == TaskKind.SUMMARY:
        return GenerationConfig(temperature=0.35, top_p=0.85, max_output_tokens=2048)
    return GenerationConfig(temperature=0.45, top_p=0.9, max_output_tokens=4096)


def _system_instruction_for_task(task: TaskKind) -> str:
    if task == TaskKind.BLOG:
        return SYSTEM_INSTRUCTION
    return CHAT_SYSTEM_INSTRUCTION


def generate_from_reviews(
    result: CrawlResult,
    user_text: str,
    *,
    api_key: str | None = None,
    task: TaskKind | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    """리뷰 데이터와 사용자 입력을 Gemini 2.5 Flash에 전달해 응답을 생성."""
    if not result.ok or not result.reviews:
        raise ValueError("유효한 리뷰 데이터가 없습니다. 먼저 리뷰를 수집해 주세요.")

    resolved_task = task or _detect_task_kind(user_text)

    if resolved_task == TaskKind.BLOG:
        return generate_expert_blog_post(
            product_name=result.product_name,
            product_url=result.url,
            reviews=result.reviews,
            api_key=api_key,
            user_request=user_text,
        )

    key = get_api_key(api_key)

    if resolved_task == TaskKind.SUMMARY:
        user_prompt = build_summary_user_prompt(result, user_text)
    else:
        user_prompt = build_chat_user_prompt(result, user_text, chat_history)

    genai.configure(api_key=key)
    model = genai.GenerativeModel(
        model_name=DEFAULT_MODEL,
        system_instruction=_system_instruction_for_task(resolved_task),
    )

    response = model.generate_content(
        user_prompt,
        generation_config=_generation_config(resolved_task),
    )

    text = _extract_response_text(response)
    if not text:
        raise RuntimeError("Gemini API가 빈 응답을 반환했습니다.")
    return text.strip()


def _extract_response_text(response: Any) -> str:
    if not response:
        return ""
    try:
        return response.text or ""
    except ValueError:
        parts: list[str] = []
        for candidate in getattr(response, "candidates", []) or []:
            content = getattr(candidate, "content", None)
            if not content:
                continue
            for part in getattr(content, "parts", []) or []:
                part_text = getattr(part, "text", "")
                if part_text:
                    parts.append(part_text)
        return "\n".join(parts)
