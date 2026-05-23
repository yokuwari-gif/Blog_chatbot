import hmac
import random
import time
from urllib.parse import urlparse

import streamlit as st
import google.generativeai as genai
import requests
from bs4 import BeautifulSoup

from gemini_client import build_chatbot_user_prompt, get_system_instruction

USER_AGENTS = [
    (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36"
    ),
    (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_3 like Mac OS X) AppleWebKit/605.1.15 "
        "(KHTML, like Gecko) Version/17.2 Mobile/15E148 Safari/604.1"
    ),
    (
        "Mozilla/5.0 (Linux; Android 14; SM-S918N) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Mobile Safari/537.36"
    ),
]

REVIEW_KEYWORDS = ("좋아요", "아쉬워요", "배송", "사용", "진짜", "한달")

# ==========================================
# 1. 초기 보안 및 API 설정
# ==========================================
st.set_page_config(page_title="Gemini Blog Creator", page_icon="✨", layout="wide")

try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    ACCESS_PASSWORD = st.secrets["ACCESS_PASSWORD"]
except (KeyError, FileNotFoundError, AttributeError):
    st.error(
        "Streamlit Secrets가 설정되지 않았습니다.\n\n"
        "Streamlit Cloud **Settings → Secrets** 또는 "
        "로컬 `.streamlit/secrets.toml`에 "
        "`GEMINI_API_KEY`, `ACCESS_PASSWORD`를 추가해 주세요."
    )
    st.stop()

genai.configure(api_key=GEMINI_API_KEY)

# 로그인 세션 상태 초기화
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# 간단한 로그인 UI
if not st.session_state.authenticated:
    st.title("🔒 나만의 제미나이 블로그 챗봇")
    password_input = st.text_input("접속 비밀번호를 입력하세요:", type="password")
    if st.button("로그인"):
        if hmac.compare_digest(password_input.strip(), str(ACCESS_PASSWORD).strip()):
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("비밀번호가 올바르지 않습니다.")
    st.stop()

# ==========================================
# 2. 네이버 쇼핑 리뷰 크롤링 함수 (환각 방지용 데이터 수집)
# ==========================================
def _build_request_headers() -> dict[str, str]:
    return {
        "User-Agent": random.choice(USER_AGENTS),
        "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Referer": "https://www.naver.com/",
        "Connection": "keep-alive",
    }


def _to_mobile_candidate_urls(url: str) -> list[str]:
    """PC 쇼핑 URL을 모바일 후보 URL로 변환해 순차 시도 목록을 만든다."""
    parsed = urlparse(url.strip())
    if not parsed.netloc:
        return [url.strip()]

    host = parsed.netloc.lower()
    path_query = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    candidates: list[str] = [url.strip()]

    if host == "shopping.naver.com":
        candidates.append(f"{parsed.scheme}://mshopping.naver.com{path_query}")
        candidates.append(f"{parsed.scheme}://msearch.shopping.naver.com{path_query}")
        candidates.append(f"{parsed.scheme}://cr.shopping.naver.com{path_query}")
    elif host == "smartstore.naver.com":
        candidates.append(f"{parsed.scheme}://m.smartstore.naver.com{path_query}")

    seen: set[str] = set()
    unique: list[str] = []
    for item in candidates:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def _request_page_html(url: str) -> tuple[str | None, int | None, str | None]:
    """단일 URL 요청. (html, status_code, error_message) 반환."""
    time.sleep(random.uniform(1.0, 2.5))
    try:
        response = requests.get(
            url,
            headers=_build_request_headers(),
            timeout=15,
            allow_redirects=True,
        )
    except requests.Timeout:
        return None, None, "요청 시간이 초과되었습니다."
    except requests.RequestException as exc:
        return None, None, f"네트워크 오류: {exc}"

    if response.status_code == 429:
        return None, 429, "HTTP 429 Too Many Requests — 요청이 일시적으로 제한되었습니다."
    if response.status_code != 200:
        return None, response.status_code, f"HTTP {response.status_code}"

    content_type = response.headers.get("Content-Type", "")
    if "text/html" not in content_type and "application/xhtml" not in content_type:
        return None, response.status_code, f"HTML이 아닌 응답: {content_type}"

    return response.text, response.status_code, None


def _extract_reviews_from_html(html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    reviews: list[str] = []
    seen: set[str] = set()

    for text in soup.find_all(string=True):
        clean_text = text.strip()
        if len(clean_text) <= 20:
            continue
        if not any(keyword in clean_text for keyword in REVIEW_KEYWORDS):
            continue
        if clean_text in seen:
            continue
        seen.add(clean_text)
        reviews.append(clean_text)

    return reviews[:40]


def fetch_naver_reviews(url: str, product_name: str) -> str:
    """
    입력된 네이버 쇼핑 URL에서 실제 리뷰 텍스트를 수집합니다.
    429 발생 시 모바일 URL·랜덤 UA·지연 후 재시도합니다.
    """
    if not url.strip():
        return "URL이 비어 있습니다."

    candidate_urls = _to_mobile_candidate_urls(url)
    last_status: int | None = None
    last_message = "알 수 없는 오류"

    for index, candidate_url in enumerate(candidate_urls):
        html, status_code, error_message = _request_page_html(candidate_url)

        if html:
            reviews = _extract_reviews_from_html(html)
            if reviews:
                return "\n".join(reviews)
            last_message = "페이지는 열렸지만 리뷰 텍스트를 찾지 못했습니다."
            continue

        last_status = status_code
        last_message = error_message or last_message

        if status_code == 429 and index < len(candidate_urls) - 1:
            time.sleep(random.uniform(2.0, 4.0))
            continue

    if last_status == 429:
        return (
            f"'{product_name}' 리뷰 수집 실패: 네이버 요청 제한(HTTP 429)입니다. "
            "1~2분 후 다시 시도하거나 다른 상품 URL을 사용해 주세요."
        )

    if last_status is not None:
        return f"'{product_name}' URL 접속 실패 (코드: {last_status}). {last_message}"

    return f"'{product_name}' 데이터 수집 중 오류: {last_message}"


def create_blog_model(system_instruction: str) -> genai.GenerativeModel:
    """체크박스 상태에 맞는 system_instruction으로 모델 생성."""
    return genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        system_instruction=system_instruction,
    )


# ==========================================
# 3. 제미나이 스타일 UI 레이아웃 (스트림릿)
# ==========================================
# 좌측 사이드바 (히스토리 공간)
with st.sidebar:
    st.title("✨ Gemini Blog Bot")
    st.subheader("작성 히스토리")
    if st.button("새 챗봇 세션 시작"):
        st.session_state.chat_history = []
        st.rerun()
    
    for idx, chat in enumerate(st.session_state.chat_history):
        if chat["role"] == "user":
            st.text(f"📝 {chat['display_title']}")

# 중앙 메인 화면
st.title("🛍️ 전문 블로거 페르소나 리뷰 분석기")
st.caption("실제 네이버 리뷰 데이터를 크롤링하여 환각 없이 사람이 쓴 듯한 블로그 글을 생성합니다.")

# 중앙 고정 피드 (과거 대화 내용 표시)
for chat in st.session_state.chat_history:
    with st.chat_message(chat["role"]):
        st.markdown(chat["content"])

# 입력 폼 (제품 정보 입력)
with st.form("input_form", clear_on_submit=True):
    product_name = st.text_input("1. 분석할 제품명을 입력하세요 (예: 다이슨 Gen5지텍):")
    url_input = st.text_input("2. 네이버 쇼핑 커넥트 혹은 제품 상세 URL을 입력하세요:")
    is_self_paid = st.checkbox(
        "내돈내산 제품인가요? (체크 해제 시 협찬/제품 제공 톤으로 작성)",
        value=True,
    )
    submit_button = st.form_submit_button("전문 블로그 글 작성 시작")

# 실행 로직
if submit_button and product_name and url_input:
    tone_label = "내돈내산" if is_self_paid else "협찬/제품 제공"
    user_message = (
        f"**제품명**: {product_name}\n"
        f"**URL**: {url_input}\n"
        f"**작성 톤**: {tone_label}"
    )
    st.session_state.chat_history.append(
        {"role": "user", "content": user_message, "display_title": product_name}
    )
    with st.chat_message("user"):
        st.markdown(user_message)

    with st.chat_message("assistant"):
        with st.spinner("네이버 쇼핑에서 실제 리뷰를 수집하는 중..."):
            collected_reviews = fetch_naver_reviews(url_input, product_name)

        with st.spinner("블로그 글 작성 중..."):
            model = create_blog_model(get_system_instruction(is_self_paid))
            prompt = build_chatbot_user_prompt(
                product_name,
                url_input,
                collected_reviews,
                self_paid=is_self_paid,
            )
            response = model.generate_content(prompt)
            ai_analysis = response.text

            st.markdown(ai_analysis)
            st.session_state.chat_history.append(
                {"role": "assistant", "content": ai_analysis}
            )
