"""
네이버 쇼핑 커넥트 URL + 제품명 입력 챗봇 (Streamlit)

실행: streamlit run app.py
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from auth import logout, render_login_gate
from crawler import CrawlResult, fetch_reviews, summarize_reviews_for_chat
from gemini_client import generate_expert_blog_post, generate_from_reviews

load_dotenv()

# ---------------------------------------------------------------------------
# 페이지 & 스타일 (Gemini 유사 레이아웃)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="쇼핑 커넥트 리뷰 챗봇",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* 사이드바 */
    section[data-testid="stSidebar"] {
        background: #f8f9fa;
        border-right: 1px solid #e3e3e3;
    }
    section[data-testid="stSidebar"] .stButton > button {
        width: 100%;
        border-radius: 24px;
        border: 1px solid #dadce0;
        background: #fff;
    }
    .history-item {
        padding: 0.55rem 0.75rem;
        border-radius: 12px;
        margin-bottom: 0.35rem;
        cursor: pointer;
        font-size: 0.9rem;
        color: #3c4043;
    }
    .history-item:hover {
        background: #eef1f4;
    }
    .history-item.active {
        background: #e8f0fe;
        color: #1a73e8;
        font-weight: 600;
    }
    /* 메인 채팅 영역 */
    .block-container {
        max-width: 900px;
        padding-top: 1.5rem;
    }
    .app-title {
        text-align: center;
        font-size: 1.75rem;
        font-weight: 500;
        color: #202124;
        margin-bottom: 0.25rem;
    }
    .app-subtitle {
        text-align: center;
        color: #5f6368;
        margin-bottom: 1.5rem;
        font-size: 0.95rem;
    }
    div[data-testid="stChatMessage"] {
        border-radius: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

render_login_gate()


# ---------------------------------------------------------------------------
# 세션 상태
# ---------------------------------------------------------------------------

def _empty_conversation() -> dict[str, Any]:
    return {
        "id": str(uuid.uuid4()),
        "title": "새 대화",
        "created_at": datetime.now().isoformat(),
        "product_name": "",
        "product_url": "",
        "crawl_result": None,
        "messages": [],
    }


def init_session_state() -> None:
    if "conversations" not in st.session_state:
        conv = _empty_conversation()
        st.session_state.conversations = [conv]
        st.session_state.active_id = conv["id"]


def get_active_conversation() -> dict[str, Any]:
    for conv in st.session_state.conversations:
        if conv["id"] == st.session_state.active_id:
            return conv
    conv = _empty_conversation()
    st.session_state.conversations.insert(0, conv)
    st.session_state.active_id = conv["id"]
    return conv


def set_active(conversation_id: str) -> None:
    st.session_state.active_id = conversation_id


def create_new_conversation() -> None:
    conv = _empty_conversation()
    st.session_state.conversations.insert(0, conv)
    st.session_state.active_id = conv["id"]


def append_message(role: str, content: str) -> None:
    conv = get_active_conversation()
    conv["messages"].append({"role": role, "content": content})
    if conv["title"] == "새 대화" and role == "user":
        conv["title"] = content[:28] + ("…" if len(content) > 28 else "")


def resolve_api_key(sidebar_key: str) -> str | None:
    sidebar_key = (sidebar_key or "").strip()
    if sidebar_key:
        return sidebar_key

    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        if secret_key:
            return str(secret_key).strip()
    except (AttributeError, FileNotFoundError, KeyError, RuntimeError):
        pass

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    return env_key or None


def bot_reply(user_text: str, conv: dict[str, Any], api_key: str | None) -> str:
    """수집된 리뷰 + Gemini 2.5 Flash로 응답 생성."""
    crawl: CrawlResult | None = conv.get("crawl_result")

    if any(k in user_text for k in ("수집", "크롤")) and "요약" not in user_text and "블로그" not in user_text:
        if not conv.get("product_url"):
            return "먼저 사이드바에 네이버 쇼핑 커넥트 URL을 입력해 주세요."
        if crawl and crawl.ok:
            return summarize_reviews_for_chat(crawl)
        if crawl and not crawl.ok:
            return f"리뷰 수집에 실패했습니다.\n\n{crawl.message}"
        return "아직 리뷰를 가져오지 않았습니다. 사이드바의 **리뷰 수집** 버튼을 눌러 주세요."

    if not crawl or not crawl.ok or not crawl.reviews:
        return (
            "Gemini로 글을 생성하려면 먼저 리뷰를 수집해 주세요.\n\n"
            "1. 사이드바에 **제품명**과 **URL** 입력\n"
            "2. **리뷰 수집** 클릭\n"
            "3. `블로그 글 써줘`, `리뷰 요약해줘` 등 입력"
        )

    if not api_key:
        return (
            "Gemini API 키가 필요합니다.\n\n"
            "Streamlit Cloud **Secrets**에 `GEMINI_API_KEY`를 설정하거나, "
            "사이드바 **API 설정**에 키를 입력해 주세요."
        )

    history = [
        msg for msg in conv.get("messages", [])
        if msg.get("role") in ("user", "assistant")
    ][:-1]

    try:
        return generate_from_reviews(
            crawl,
            user_text,
            api_key=api_key,
            chat_history=history,
        )
    except ValueError as exc:
        return f"⚠️ {exc}"
    except Exception as exc:
        return f"Gemini API 오류가 발생했습니다.\n\n`{exc}`"


def render_main_app() -> None:
    init_session_state()
    active = get_active_conversation()

    with st.sidebar:
        st.markdown("### 대화")
        if st.button("＋ 새 대화", use_container_width=True):
            create_new_conversation()
            st.rerun()

        st.divider()

        for conv in st.session_state.conversations:
            label = conv["title"] or "새 대화"
            is_active = conv["id"] == st.session_state.active_id
            btn_label = f"{'● ' if is_active else ''}{label}"
            if st.button(btn_label, key=f"hist_{conv['id']}", use_container_width=True):
                set_active(conv["id"])
                st.rerun()

        st.divider()
        st.markdown("#### 상품 정보")

        product_name = st.text_input(
            "제품명",
            value=active.get("product_name", ""),
            placeholder="예: 무선 이어폰 Pro",
            key="input_product_name",
        )
        product_url = st.text_input(
            "네이버 쇼핑 커넥트 URL",
            value=active.get("product_url", ""),
            placeholder="https://shopping.naver.com/...",
            key="input_product_url",
        )

        if product_name != active.get("product_name"):
            active["product_name"] = product_name
        if product_url != active.get("product_url"):
            active["product_url"] = product_url
            active["crawl_result"] = None

        if st.button("리뷰 수집", type="primary", use_container_width=True):
            if not product_url.strip():
                st.warning("URL을 입력해 주세요.")
            else:
                with st.spinner("리뷰를 수집하는 중…"):
                    result = fetch_reviews(product_url.strip(), product_name.strip())
                    active["crawl_result"] = result
                    if result.ok:
                        st.success(result.message)
                        append_message(
                            "assistant",
                            f"리뷰 {len(result.reviews)}건을 수집했습니다.\n\n"
                            + summarize_reviews_for_chat(result, sample_size=3),
                        )
                    else:
                        st.error(result.message)

        crawl_result: CrawlResult | None = active.get("crawl_result")
        if crawl_result and crawl_result.ok:
            st.caption(f"수집된 리뷰: {len(crawl_result.reviews)}건")

        st.divider()
        st.markdown("#### API 설정")
        sidebar_api_key = st.text_input(
            "Gemini API 키",
            type="password",
            placeholder="Secrets / .env 사용 시 비워도 됨",
            help="Google AI Studio에서 발급한 API 키",
            key="input_gemini_api_key",
        )
        api_key = resolve_api_key(sidebar_api_key)
        if api_key:
            st.caption("API 키가 설정되었습니다.")
        else:
            st.caption("API 키 미설정 — Secrets 또는 위 입력란 사용")

        if crawl_result and crawl_result.ok and api_key:
            if st.button("✍️ 블로그 글 작성", use_container_width=True):
                with st.spinner("Gemini 2.5 Flash가 블로그 글을 작성 중…"):
                    try:
                        blog_post = generate_expert_blog_post(
                            product_name=crawl_result.product_name,
                            product_url=crawl_result.url,
                            reviews=crawl_result.reviews,
                            api_key=api_key,
                        )
                        append_message("user", "블로그 글 작성 (내돈내산 후기)")
                        append_message("assistant", blog_post)
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

        st.divider()
        if st.button("로그아웃", use_container_width=True):
            logout()
            st.rerun()

    st.markdown('<p class="app-title">쇼핑 커넥트 리뷰 챗봇</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="app-subtitle">리뷰를 수집하고 Gemini 2.5 Flash로 블로그·분석 글을 생성합니다</p>',
        unsafe_allow_html=True,
    )

    for msg in active.get("messages", []):
        with st.chat_message("user" if msg["role"] == "user" else "assistant"):
            st.markdown(msg["content"])

    if prompt := st.chat_input("메시지를 입력하세요… (예: 블로그 글 써줘, 리뷰 요약해줘)"):
        append_message("user", prompt)

        api_key = resolve_api_key(st.session_state.get("input_gemini_api_key", ""))
        with st.spinner("Gemini 2.5 Flash 응답 생성 중…"):
            reply = bot_reply(prompt, active, api_key)
        append_message("assistant", reply)
        st.rerun()


render_main_app()
