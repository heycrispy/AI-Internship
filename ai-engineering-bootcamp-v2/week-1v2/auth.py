"""Optional password gate shared by every Streamlit page (set APP_PASSWORD; unset = open)."""

import os

import streamlit as st


def require_password() -> None:
    if not os.getenv("APP_PASSWORD") or st.session_state.get("authed"):
        return
    st.title("☕ Golden Hour Coffee Co. Agent")
    pw = st.text_input("Demo password", type="password")
    if pw and pw == os.getenv("APP_PASSWORD"):
        st.session_state.authed = True
        st.rerun()
    elif pw:
        st.error("Wrong password.")
    st.stop()
