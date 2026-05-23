import hmac

import streamlit as st
import google.generativeai as genai
import requests
from bs4 import BeautifulSoup
import re

from gemini_client import SYSTEM_INSTRUCTION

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
def fetch_naver_reviews(url, product_name):
    """
    입력된 네이버 쇼핑 URL에서 실제 리뷰 텍스트를 수집합니다.
    기본 크롤링이 막힐 경우를 대비해 텍스트 데이터 추출 로직을 포함합니다.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code != 200:
            return f"URL 접속에 실패했습니다. (코드: {response.status_code})"
        
        soup = BeautifulSoup(response.text, "html.parser")
        
        # 네이버 쇼핑 리뷰 클래스나 텍스트 영역 수집 (네이버 구조 변경에 대비해 텍스트 위주 추출)
        # 실제 서비스 시에는 더 정밀한 크롤러(Playwright 등)로 고도화할 수 있습니다.
        review_elements = soup.find_all(text=True)
        reviews = []
        
        for text in review_elements:
            clean_text = text.strip()
            # 너무 짧거나 의미 없는 문장 필터링 및 리뷰 형태의 문장만 수집
            if len(clean_text) > 20 and any(keyword in clean_text for keyword in ["좋아요", "아쉬워요", "배송", "사용", "진짜", "한달"]):
                reviews.append(clean_text)
                
        # 중복 제거 및 최대 40개 문장으로 제한 (API 토큰 절약 및 핵심 요약용)
        unique_reviews = list(set(reviews))[:40]
        
        if not unique_reviews:
            return f"'{product_name}'에 대한 명확한 리뷰 텍스트를 페이지에서 추출하지 못했습니다. 기본 정보 위주로 분석합니다."
            
        return "\n".join(unique_reviews)
        
    except Exception as e:
        return f"데이터를 가져오는 중 오류가 발생했습니다: {str(e)}"

# ==========================================
# 3. 제미나이 모델 로드
# ==========================================
model = genai.GenerativeModel(
    model_name="gemini-2.5-flash",
    system_instruction=SYSTEM_INSTRUCTION
)

# ==========================================
# 4. 제미나이 스타일 UI 레이아웃 (스트림릿)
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
    submit_button = st.form_submit_button("전문 블로그 글 작성 시작")

# 실행 로직
if submit_button and product_name and url_input:
    # 1. 사용자 질문을 UI에 먼저 띄움
    user_message = f"**제품명**: {product_name}\n**URL**: {url_input}"
    st.session_state.chat_history.append({"role": "user", "content": user_message, "display_title": product_name})
    with st.chat_message("user"):
        st.markdown(user_message)
        
    # 2. 로딩 애니메이션과 함께 크롤링 및 AI 글쓰기 시작
    with st.chat_message("assistant"):
        with st.spinner("네이버 쇼핑에서 실제 리뷰를 수집하는 중..."):
            collected_reviews = fetch_naver_reviews(url_input, product_name)
            
        with st.spinner("블로그 글 작성 중..."):
            prompt = f"""
            [요청]
            수집된 리뷰만 보고, 실제 네이버 내돈내산 블로거처럼 쉽고 짧게 글 써 줘.

            [제품명]
            {product_name}

            [URL]
            {url_input}

            [수집된 리뷰]
            \"\"\"
            {collected_reviews}
            \"\"\"

            - 일상적인 계기로 시작
            - 스펙은 쉬운 말로, 짧은 문장·줄바꿈 많이
            - 리뷰 기반 솔직한 단점 포함
            - AI/광고 티 나는 표현 금지
            """
            
            # AI 글 생성
            response = model.generate_content(prompt)
            ai_analysis = response.text
            
            # UI에 출력
            st.markdown(ai_analysis)
            
            # 히스토리에 저장
            st.session_state.chat_history.append({"role": "assistant", "content": ai_analysis})
