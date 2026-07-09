import uuid

import streamlit as st
from src.config import load_config
from src.agent import ChatbotAgent
from src.rag import load_and_split, build_vectorstore


# Page configuration
st.set_page_config(
    page_title="LangGraph Chatbot",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Global styling (Neo-Brutalism) ----
st.markdown(
    """
    <style>
    :root {
        --bg: #F2EFE7;
        --surface: #FFFFFF;
        --ink: #111111;
        --accent: #FFE14D;
        --accent-2: #FF5C8A;
        --accent-3: #7CFFCB;
        --border: 3px solid var(--ink);
        --shadow: 5px 5px 0 var(--ink);
        --shadow-sm: 3px 3px 0 var(--ink);
    }

    html, body, .stApp {
        background: var(--bg) !important;
        color: var(--ink) !important;
    }
    .stApp, .stApp p, .stApp span, .stApp label, .stApp li {
        color: var(--ink) !important;
    }
    * { border-radius: 0 !important; }

    /* ---- Top toolbar ---- */
    [data-testid="stHeader"] {
        background: var(--bg) !important;
        border-bottom: var(--border);
    }
    [data-testid="stHeader"] * {
        color: var(--ink) !important;
        fill: var(--ink) !important;
    }
    [data-testid="stToolbarActions"] button:hover {
        background: var(--accent) !important;
    }

    .block-container {
        padding-top: 4.5rem;
        max-width: 860px;
    }

    /* ---- Header ---- */
    .app-header {
        display: inline-flex;
        align-items: center;
        gap: 0.6rem;
        background: var(--accent);
        border: var(--border);
        box-shadow: var(--shadow);
        padding: 0.6rem 1.1rem;
        margin-bottom: 1rem;
    }
    .app-header .mark {
        font-size: 1.3rem;
    }
    .app-header h1 {
        font-size: 1.4rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.02em;
        margin: 0;
        color: var(--ink);
    }
    .app-subtitle {
        color: var(--ink);
        font-size: 0.9rem;
        font-weight: 600;
        margin-bottom: 2rem;
        opacity: 0.75;
    }

    /* ---- Chat messages ---- */
    [data-testid="stChatMessage"] {
        border: var(--border);
        box-shadow: var(--shadow-sm);
        padding: 0.75rem 1rem;
        margin-bottom: 1rem;
        gap: 0.6rem;
        background: var(--surface);
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: var(--accent-3);
        flex-direction: row-reverse;
        text-align: right;
        margin-left: 12%;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
        text-align: right;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        background: var(--surface);
        margin-right: 8%;
    }
    [data-testid="stChatMessageAvatarUser"],
    [data-testid="stChatMessageAvatarAssistant"] {
        background: var(--accent) !important;
        border: 2px solid var(--ink) !important;
        font-size: 0.8rem;
    }

    /* ---- Empty state ---- */
    .empty-state {
        border: var(--border);
        box-shadow: var(--shadow);
        background: var(--surface);
        padding: 2.5rem 1.5rem;
        text-align: center;
        margin-top: 1.5rem;
    }
    .empty-state .mark {
        font-size: 1.6rem;
        display: block;
        margin-bottom: 0.5rem;
    }
    .empty-state h3 {
        font-size: 1.1rem;
        font-weight: 800;
        text-transform: uppercase;
        margin: 0 0 0.4rem 0;
        color: inherit;
    }
    .empty-state p {
        font-size: 0.88rem;
        font-weight: 500;
        margin: 0;
        opacity: 0.75;
    }

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {
        background: var(--surface) !important;
        border-right: var(--border);
    }
    section[data-testid="stSidebar"] h3 {
        font-size: 0.8rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--ink) !important;
        margin-bottom: 0.7rem;
    }
    section[data-testid="stSidebar"] .stButton button {
        text-align: left;
        justify-content: flex-start;
        font-size: 0.85rem;
        font-weight: 700;
        border: var(--border) !important;
        box-shadow: var(--shadow-sm);
        background: var(--surface) !important;
        color: var(--ink) !important;
        transition: transform 0.05s, box-shadow 0.05s;
    }
    section[data-testid="stSidebar"] .stButton button:hover {
        background: var(--accent) !important;
    }
    section[data-testid="stSidebar"] .stButton button:active {
        box-shadow: none;
        transform: translate(3px, 3px);
    }
    section[data-testid="stSidebar"] [data-testid="stElementContainer"] {
        margin-bottom: 0.5rem;
    }
    section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
        align-items: center;
    }
    [data-testid="stFileUploaderDropzone"] button {
        border: 2px solid var(--ink) !important;
        box-shadow: var(--shadow-sm);
        background: var(--surface) !important;
        color: var(--ink) !important;
        font-weight: 700;
    }
    .doc-card {
        border: var(--border);
        box-shadow: var(--shadow-sm);
        background: var(--accent-3);
        padding: 0.6rem 0.8rem;
        margin-top: 0.6rem;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .sidebar-footer {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        color: var(--ink);
        opacity: 0.6;
    }

    /* ---- Chat input ---- */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {
        background: var(--bg) !important;
    }
    [data-testid="stChatInput"] {
        border: var(--border) !important;
        box-shadow: var(--shadow);
        background: var(--surface) !important;
    }
    [data-testid="stChatInput"] div {
        background: transparent !important;
    }
    [data-testid="stChatInput"] textarea {
        color: var(--ink) !important;
        font-weight: 600;
        background: transparent !important;
    }
    [data-testid="stChatInputSubmitButton"] {
        border: 2px solid var(--ink) !important;
        background: var(--accent) !important;
    }

    /* ---- Misc form controls ---- */
    [data-testid="stFileUploaderDropzone"] {
        border: var(--border) !important;
        box-shadow: var(--shadow-sm);
        background: var(--surface) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="app-header"><span class="mark">◆</span><h1>LangGraph Chatbot</h1></div>'
    '<div class="app-subtitle">Chat, run calculations, explore GitHub, or ask questions about an uploaded document.</div>',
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
    st.markdown("### Conversations")

    if st.button("+  New chat", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    threads = chatbot.get_all_threads()
    if threads:
        for thread in threads:
            is_active = thread == st.session_state.thread_id
            label = f"{'●' if is_active else '○'}  {thread[:8]}"
            col1, col2 = st.columns([5, 1], vertical_alignment="center")
            with col1:
                if st.button(label, key=f"thread_{thread}", use_container_width=True):
                    st.session_state.thread_id = thread
                    st.session_state.messages = []
                    st.rerun()
            with col2:
                if st.button("×", key=f"delete_{thread}", use_container_width=True):
                    chatbot.delete_thread(thread)
                    if thread == st.session_state.thread_id:
                        st.session_state.thread_id = str(uuid.uuid4())
                        st.session_state.messages = []
                    st.rerun()

    st.markdown("---")
    st.markdown("### Document")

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
                f'<div class="doc-card"><b>{doc_name}</b><br>'
                f'<span style="opacity:0.7;">Ask me anything about this file</span></div>',
                unsafe_allow_html=True,
            )
    else:
        st.caption("No document loaded for this chat yet.")

    st.markdown("---")
    st.markdown('<div class="sidebar-footer">LangGraph · Groq · Cerebras fallback</div>', unsafe_allow_html=True)

# ---------------- Chat area ----------------
if not st.session_state.messages:
    st.markdown(
        '<div class="empty-state">'
        '<span class="mark">◆</span>'
        '<h3>Start a conversation</h3>'
        '<p>Ask a question, run a calculation, look up a GitHub repo, or upload a document to chat about it.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

USER_AVATAR = "user"
ASSISTANT_AVATAR = "assistant"

for message in st.session_state.messages:
    avatar = USER_AVATAR if message["role"] == "user" else ASSISTANT_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

if user_input := st.chat_input("Type your message..."):
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        response = st.write_stream(chatbot.stream_chat(user_input))

    st.session_state.messages.append({"role": "assistant", "content": response})
