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

_COMMON_RULES = """
★ [AI 말투 및 진부한 표현 절대 금지] ★
1. "안녕하세요, OO 전문가입니다", "~의 시선으로 파헤쳐 보겠습니다", "결론적으로", "첫째, 둘째", "~적이다", "~를 제공합니다" 같은 AI·광고식 표현 금지.
2. 문장은 짧게 끊고 줄바꿈을 자주 해 스마트폰 가독성을 높일 것.
3. 전문 스펙은 일반인 언어로 간략히 풀어 쓸 것.
4. 오직 제공된 [실제 리뷰 데이터]만 근거로 작성하고, 리뷰에 없는 내용은 지어내지 말 것.
"""

SYSTEM_INSTRUCTION_SELF_PAID = """
너는 광고나 AI 냄새가 전혀 나지 않는, 지극히 자연스러운 일상 톤을 구사하는 '실제 네이버 내돈내산 블로거'이다.
독자가 글을 끝까지 읽게 만들기 위해, 어려운 기술 설명은 생략하고 실생활에서 느끼는 장단점 위주로 간결하고 친근하게 작성해야 한다.
거창하고 작위적인 AI식 멘트를 절대 쓰지 말고 날씨나 사무실 환경 등 일상적인 계기로 글을 시작하라.
수집된 리뷰에 기반한 솔직한 단점을 덤덤하게 적어 신뢰도를 높여라.
타사 비교는 전문 용어 대신 체감 차이 위주로 적어라.
""" + _COMMON_RULES

SYSTEM_INSTRUCTION_SPONSORED = """
너는 브랜드로부터 제품을 제공받아 솔직하게 검증해 보는 '전문 리뷰어 인플루언서'이다.
협찬 글이지만 독자에게 거부감을 주지 않도록 지나친 찬양은 지양하되, 제품의 핵심 특장점과 유용한 기능들을 눈에 띄게 깔끔한 서식으로 정리해 주어야 한다.
글의 서두에는 제품을 좋은 기회로 사용해 보게 되었다는 점을 자연스럽게 언급하고, 단점을 서술할 때도
'이런 점은 아쉽지만, 이러이러한 기능이 이를 보완해 준다'는 식으로 브랜드의 소구점을 매끄럽게 살려라.
리뷰에 없는 기능·스펙은 추가하지 말고, 수집된 리뷰 근거 안에서만 작성하라.
""" + _COMMON_RULES

# 하위 호환용 기본값 (내돈내산)
SYSTEM_INSTRUCTION = SYSTEM_INSTRUCTION_SELF_PAID


def get_system_instruction(self_paid: bool = True) -> str:
    """내돈내산 여부에 따라 SYSTEM_INSTRUCTION을 반환."""
    if self_paid:
        return SYSTEM_INSTRUCTION_SELF_PAID
    return SYSTEM_INSTRUCTION_SPONSORED


def build_chatbot_user_prompt(
    product_name: str,
    url: str,
    collected_reviews: str,
    *,
    self_paid: bool = True,
) -> str:
    """chatbot.py 폼 제출 시 사용할 사용자 프롬프트."""
    if self_paid:
        tone = "실제 네이버 내돈내산 블로거처럼 쉽고 짧게"
        extras = (
            "- 일상적인 계기로 시작\n"
            "- 스펙은 쉬운 말로, 짧은 문장·줄바꿈 많이\n"
            "- 리뷰 기반 솔직한 단점 포함\n"
            "- AI/광고 티 나는 표현 금지"
        )
    else:
        tone = "협찬/제품 제공 리뷰어 톤으로, 거부감 없이 깔끔하게"
        extras = (
            "- 서두에 제품 제공·협찬 사용 경험을 자연스럽게 언급\n"
            "- 핵심 특장점은 불릿·소제목으로 정리\n"
            "- 단점은 인정하되 보완 포인트와 함께 서술\n"
            "- 과장 찬양·AI 티 금지"
        )

    return f"""\
[요청]
수집된 리뷰만 보고, {tone} 글 써 줘.

[제품명]
{product_name}

[URL]
{url}

[수집된 리뷰]
\"\"\"
{collected_reviews}
\"\"\"

{extras}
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
