import os
import streamlit as st
from ui.style import apply_custom_styles
from ui.sidebar import render_sidebar
from ui.chat import render_chat_interface

os.environ["STREAMLIT_SERVER_ENABLE_FILE_WATCHER"] = "false"

st.set_page_config(
    page_title="Personal Document & Study Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_styles()
render_sidebar()
render_chat_interface()
