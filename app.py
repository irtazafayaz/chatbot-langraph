import uuid

import streamlit as st
from src.config import load_config
from src.agent import ChatbotAgent
from src.rag import load_and_split, build_vectorstore


# Page configuration
st.set_page_config(
    page_title="LangGraph Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Global styling ----
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        max-width: 900px;
    }
    [data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
    }
    .app-header {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin-bottom: 0.2rem;
    }
    .app-header h1 {
        font-size: 1.9rem;
        margin: 0;
    }
    .app-subtitle {
        color: var(--text-color, #8a8a8a);
        opacity: 0.7;
        font-size: 0.95rem;
        margin-bottom: 1.2rem;
    }
    .doc-card {
        border: 1px solid rgba(120,120,120,0.25);
        border-radius: 10px;
        padding: 0.6rem 0.8rem;
        margin-top: 0.5rem;
        font-size: 0.85rem;
    }
    section[data-testid="stSidebar"] .stButton button {
        text-align: left;
        justify-content: flex-start;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="app-header"><h1>🤖 LangGraph Chatbot</h1></div>'
    '<div class="app-subtitle">Chat, do math, explore GitHub, or ask questions about a document you upload.</div>',
    unsafe_allow_html=True,
)


@st.cache_resource
def get_config():
    return load_config()


@st.cache_resource
def get_chatbot(thread_id: str):
    return ChatbotAgent(get_config(), thread_id)


if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_docs" not in st.session_state:
    st.session_state.uploaded_docs = {}  # thread_id -> list of filenames

# Get chatbot instance (cached per thread_id so it's built once, not on every rerun)
chatbot = get_chatbot(st.session_state.thread_id)

if not st.session_state.messages:
    st.session_state.messages = chatbot.get_conversation_history()

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("### 💬 Conversations")

    if st.button("➕  New Chat", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    threads = chatbot.get_all_threads()
    if threads:
        st.caption("Recent threads")
        for thread in threads:
            label = f"🧵 {thread[:8]}"
            if thread == st.session_state.thread_id:
                label = f"🟢 {thread[:8]} (current)"
            col1, col2 = st.columns([5, 1])
            with col1:
                if st.button(label, key=f"thread_{thread}", use_container_width=True):
                    st.session_state.thread_id = thread
                    st.session_state.messages = []
                    st.rerun()
            with col2:
                if st.button("🗑️", key=f"delete_{thread}"):
                    chatbot.delete_thread(thread)
                    if thread == st.session_state.thread_id:
                        st.session_state.thread_id = str(uuid.uuid4())
                        st.session_state.messages = []
                    st.rerun()

    st.markdown("---")
    st.markdown("### 📄 Document")

    uploaded_file = st.file_uploader(
        "Upload a PDF or text file",
        type=["pdf", "txt"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        already_loaded = uploaded_file.name in st.session_state.uploaded_docs.get(
            st.session_state.thread_id, []
        )
        if not already_loaded:
            with st.spinner(f"Reading {uploaded_file.name}..."):
                chunks = load_and_split(uploaded_file)
                build_vectorstore(chunks, st.session_state.thread_id)
            st.session_state.uploaded_docs.setdefault(st.session_state.thread_id, []).append(
                uploaded_file.name
            )
            st.toast(f"{uploaded_file.name} is ready to chat about!", icon="✅")

    docs_for_thread = st.session_state.uploaded_docs.get(st.session_state.thread_id, [])
    if docs_for_thread:
        for doc_name in docs_for_thread:
            st.markdown(
                f'<div class="doc-card">📎 <b>{doc_name}</b><br>'
                f'<span style="opacity:0.7;">Ask me anything about this file</span></div>',
                unsafe_allow_html=True,
            )
    else:
        st.caption("No document loaded for this chat yet.")

    st.markdown("---")
    st.caption("Powered by LangGraph + Groq")

# ---------------- Chat area ----------------
for message in st.session_state.messages:
    avatar = "🧑" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

if user_input := st.chat_input("Type your message..."):
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar="🤖"):
        response = st.write_stream(chatbot.stream_chat(user_input))

    st.session_state.messages.append({"role": "assistant", "content": response})
