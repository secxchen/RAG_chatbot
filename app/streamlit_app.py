import streamlit as st
from sidebar import display_sidebar
from chat_interface import display_chat_interface

st.title("Langchain RAG Chatbot")

# Initialize session state variables
if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "model" not in st.session_state:
    st.session_state.model = "deepseek-chat"

if "chat_mode" not in st.session_state:
    st.session_state.chat_mode = "知识库问答"  # Default mode

if "rerank_mode" not in st.session_state:
    st.session_state.rerank_mode = "CrossEncoder模式"  # Default rerank mode

if "reliable_verification" not in st.session_state:
    st.session_state.reliable_verification = False  # Default reliable verification mode


# Display the sidebar
display_sidebar()

# Display the chat interface
display_chat_interface()