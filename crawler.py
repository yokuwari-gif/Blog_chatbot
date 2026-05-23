"""
네이버 쇼핑 / 스마트스토어 URL에서 리뷰 텍스트를 안전하게 수집하는 기초 모듈.

주의:
- robots.txt 및 이용약관을 확인하고, 과도한 요청은 피하세요.
- 상용 서비스에서는 공식 API 또는 합법적 데이터 제공 경로를 우선하세요.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

ALLOWED_HOST_SUFFIXES = (
    "naver.com",
    "naver.me",
    "shopping.naver.com",
    "smartstore.naver.com",
    "brand.naver.com",
)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2MB
REQUEST_TIMEOUT_SEC = 15
MIN_REQUEST_INTERVAL_SEC = 1.0

_last_request_at: float = 0.0


@dataclass
class ReviewItem:
    author: str
    rating: float | None
    text: str
    created_at: str | None = None


@dataclass
class CrawlResult:
    ok: bool
    url: str
    product_name: str
    reviews: list[ReviewItem] = field(default_factory=list)
    message: str = ""
    raw_preview: str = ""


class CrawlError(Exception):
    """크롤링 실패 시 사용하는 예외."""


def is_allowed_naver_url(url: str) -> bool:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.netloc or "").lower()
    if not host:
        return False
    return any(host == suffix or host.endswith(f".{suffix}") for suffix in ALLOWED_HOST_SUFFIXES)


def _rate_limit() -> None:
    global _last_request_at
    elapsed = time.monotonic() - _last_request_at
    if elapsed < MIN_REQUEST_INTERVAL_SEC:
        time.sleep(MIN_REQUEST_INTERVAL_SEC - elapsed)
    _last_request_at = time.monotonic()


def fetch_page_safe(url: str) -> str:
    """허용된 네이버 URL만 GET 요청하고 HTML 문자열을 반환한다."""
    if not is_allowed_naver_url(url):
        raise CrawlError("네이버 쇼핑/스마트스토어 URL만 허용됩니다.")

    _rate_limit()

    try:
        with requests.get(
            url,
            headers=DEFAULT_HEADERS,
            timeout=REQUEST_TIMEOUT_SEC,
            allow_redirects=True,
            stream=True,
        ) as response:
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "")
            if "text/html" not in content_type and "application/xhtml" not in content_type:
                raise CrawlError(f"HTML이 아닌 응답입니다: {content_type}")

            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_content(chunk_size=8192):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_RESPONSE_BYTES:
                    raise CrawlError("응답 크기가 허용 한도를 초과했습니다.")
                chunks.append(chunk)

            encoding = response.encoding or "utf-8"
            return b"".join(chunks).decode(encoding, errors="replace")
    except requests.RequestException as exc:
        raise CrawlError(f"페이지 요청 실패: {exc}") from exc


def _extract_json_blob(html: str, marker: str) -> dict[str, Any] | None:
    start = html.find(marker)
    if start == -1:
        return None
    brace_start = html.find("{", start)
    if brace_start == -1:
        return None

    depth = 0
    for idx in range(brace_start, min(len(html), brace_start + 500_000)):
        char = html[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                blob = html[brace_start : idx + 1]
                try:
                    return json.loads(blob)
                except json.JSONDecodeError:
                    return None
    return None


def _walk_for_reviews(node: Any, found: list[dict[str, Any]]) -> None:
    if isinstance(node, dict):
        if "reviewContent" in node and isinstance(node.get("reviewContent"), str):
            found.append(node)
        for value in node.values():
            _walk_for_reviews(value, found)
    elif isinstance(node, list):
        for item in node:
            _walk_for_reviews(item, found)


def extract_reviews_from_preloaded_state(html: str) -> list[ReviewItem]:
    """페이지 내 PRELOADED_STATE JSON에서 리뷰 후보를 추출한다."""
    markers = (
        "window.__PRELOADED_STATE__=",
        "__PRELOADED_STATE__=",
    )
    for marker in markers:
        state = _extract_json_blob(html, marker)
        if not state:
            continue

        raw_reviews: list[dict[str, Any]] = []
        _walk_for_reviews(state, raw_reviews)

        items: list[ReviewItem] = []
        seen_text: set[str] = set()
        for row in raw_reviews:
            text = (row.get("reviewContent") or "").strip()
            if not text or text in seen_text:
                continue
            seen_text.add(text)
            rating = row.get("reviewScore") or row.get("score")
            try:
                rating_val = float(rating) if rating is not None else None
            except (TypeError, ValueError):
                rating_val = None
            items.append(
                ReviewItem(
                    author=str(row.get("writerId") or row.get("maskedWriterId") or "익명"),
                    rating=rating_val,
                    text=text,
                    created_at=row.get("createDate") or row.get("reviewCreateDate"),
                )
            )
        if items:
            return items
    return []


def extract_reviews_from_html(html: str) -> list[ReviewItem]:
    """정적 HTML에서 리뷰 텍스트 후보를 추출한다 (보조 경로)."""
    soup = BeautifulSoup(html, "html.parser")
    selectors = (
        "[class*='review'] [class*='text']",
        "[class*='Review']",
        "div.review_items li",
        "p.review_text",
    )
    items: list[ReviewItem] = []
    seen: set[str] = set()

    for selector in selectors:
        for node in soup.select(selector):
            text = node.get_text(" ", strip=True)
            if len(text) < 10 or text in seen:
                continue
            seen.add(text)
            items.append(ReviewItem(author="익명", rating=None, text=text))

    return items


def fetch_reviews(url: str, product_name: str = "", max_reviews: int = 30) -> CrawlResult:
    """
    URL에서 리뷰 텍스트를 수집한다.

    1) PRELOADED_STATE JSON 파싱
    2) HTML 셀렉터 보조 파싱
    """
    url = url.strip()
    product_name = product_name.strip()

    try:
        html = fetch_page_safe(url)
    except CrawlError as exc:
        return CrawlResult(ok=False, url=url, product_name=product_name, message=str(exc))

    reviews = extract_reviews_from_preloaded_state(html)
    if not reviews:
        reviews = extract_reviews_from_html(html)

    reviews = reviews[:max_reviews]

    if not reviews:
        return CrawlResult(
            ok=False,
            url=url,
            product_name=product_name,
            message=(
                "리뷰를 찾지 못했습니다. "
                "동적 로딩/API 전용 페이지일 수 있습니다. "
                "URL을 확인하거나 max_reviews·셀렉터를 조정해 보세요."
            ),
            raw_preview=html[:500],
        )

    return CrawlResult(
        ok=True,
        url=url,
        product_name=product_name,
        reviews=reviews,
        message=f"{len(reviews)}개의 리뷰를 수집했습니다.",
    )


def summarize_reviews_for_chat(result: CrawlResult, sample_size: int = 5) -> str:
    """챗봇 컨텍스트용 간단 요약 문자열."""
    if not result.ok or not result.reviews:
        return result.message or "리뷰 데이터가 없습니다."

    lines = [f"제품: {result.product_name or '(미입력)'}", f"URL: {result.url}", ""]
    for idx, review in enumerate(result.reviews[:sample_size], start=1):
        rating = f"{review.rating:.1f}점" if review.rating is not None else "평점 없음"
        snippet = review.text[:180] + ("…" if len(review.text) > 180 else "")
        lines.append(f"{idx}. [{rating}] {snippet}")

    if len(result.reviews) > sample_size:
        lines.append(f"\n… 외 {len(result.reviews) - sample_size}건")
    return "\n".join(lines)


def extract_product_id_hint(url: str) -> str | None:
    """URL에서 상품 ID 후보를 추출 (추후 API 연동용 훅)."""
    patterns = (
        r"/products/(?P<pid>\d+)",
        r"originProductNo=(?P<pid>\d+)",
        r"productId=(?P<pid>\d+)",
        r"nvMid=(?P<pid>\d+)",
    )
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group("pid")
    return None
