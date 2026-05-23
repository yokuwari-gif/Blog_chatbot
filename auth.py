"""
Streamlit 앱 접근 비밀번호 게이트.

Streamlit Cloud: Settings → Secrets 에 APP_PASSWORD 설정
로컬: .env 또는 환경 변수 APP_PASSWORD
"""

from __future__ import annotations

import hmac
import os

import streamlit as st
from dotenv import load_dotenv

load_dotenv()


def get_app_password() -> str | None:
    """서버에 설정된 접근 비밀번호 (없으면 None)."""
    try:
        secret = st.secrets.get("APP_PASSWORD")
        if secret:
            return str(secret).strip()
    except (AttributeError, FileNotFoundError, KeyError, RuntimeError):
        pass

    env_password = os.getenv("APP_PASSWORD", "").strip()
    return env_password or None


def is_authenticated() -> bool:
    return bool(st.session_state.get("authenticated"))


def logout() -> None:
    st.session_state.authenticated = False


def verify_password(candidate: str) -> bool:
    expected = get_app_password()
    if not expected:
        return False
    return hmac.compare_digest(candidate.strip(), expected)


def render_login_gate() -> None:
    """
    인증되지 않았으면 로그인 화면만 표시하고 st.stop()으로 앱 진입을 차단.
    인증됐으면 즉시 반환.
    """
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if is_authenticated():
        return

    expected = get_app_password()
    if not expected:
        st.error(
            "접근 비밀번호(APP_PASSWORD)가 설정되지 않았습니다.\n\n"
            "Streamlit Cloud **Secrets** 또는 `.env`에 `APP_PASSWORD`를 추가해 주세요."
        )
        st.stop()

    st.markdown(
        """
        <style>
        .login-wrap {
            max-width: 420px;
            margin: 6rem auto 0;
            padding: 2rem 2.25rem;
            border: 1px solid #e3e3e3;
            border-radius: 16px;
            background: #fff;
            box-shadow: 0 2px 12px rgba(0,0,0,0.06);
        }
        .login-title {
            text-align: center;
            font-size: 1.5rem;
            font-weight: 600;
            color: #202124;
            margin-bottom: 0.35rem;
        }
        .login-desc {
            text-align: center;
            color: #5f6368;
            font-size: 0.92rem;
            margin-bottom: 1.5rem;
        }
        </style>
        <div class="login-wrap">
            <div class="login-title">🛒 쇼핑 커넥트 리뷰 챗봇</div>
            <div class="login-desc">접속하려면 비밀번호를 입력하세요</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, col, _ = st.columns([1, 1.2, 1])
    with col:
        with st.form("login_form", clear_on_submit=False):
            password = st.text_input("비밀번호", type="password", placeholder="접근 비밀번호")
            submitted = st.form_submit_button("로그인", type="primary", use_container_width=True)

        if submitted:
            if verify_password(password):
                st.session_state.authenticated = True
                st.rerun()
            else:
                st.error("비밀번호가 올바르지 않습니다.")

    st.stop()
