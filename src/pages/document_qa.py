import uuid

import streamlit as st

from src.ui_common import get_config, apply_shared_styling, render_header
from src.agent_factory import build_doc_qa_agent
from src.rag import load_and_split, build_vectorstore
from src.logger import logger

apply_shared_styling()
render_header("Document Q&A", "Upload a document and ask questions about its content.")


@st.cache_resource
def get_doc_qa_agent(thread_id: str):
    return build_doc_qa_agent(get_config(), thread_id)


if "docqa_thread_id" not in st.session_state:
    st.session_state.docqa_thread_id = str(uuid.uuid4())

if "docqa_messages" not in st.session_state:
    st.session_state.docqa_messages = []

if "docqa_uploaded_docs" not in st.session_state:
    st.session_state.docqa_uploaded_docs = {}

chatbot = get_doc_qa_agent(st.session_state.docqa_thread_id)

if not st.session_state.docqa_messages:
    st.session_state.docqa_messages = chatbot.get_conversation_history()

with st.sidebar:
    st.markdown("### Conversations")

    if st.button("+  New document chat", use_container_width=True, key="docqa_new"):
        st.session_state.docqa_thread_id = str(uuid.uuid4())
        st.session_state.docqa_messages = []
        st.rerun()

    threads = chatbot.get_all_threads()
    if threads:
        for thread in threads:
            is_active = thread == st.session_state.docqa_thread_id
            label = f"{'●' if is_active else '○'}  {thread[:8]}"
            col1, col2 = st.columns([5, 1], vertical_alignment="center")
            with col1:
                if st.button(label, key=f"docqa_thread_{thread}", use_container_width=True):
                    st.session_state.docqa_thread_id = thread
                    st.session_state.docqa_messages = []
                    st.rerun()
            with col2:
                if st.button("×", key=f"docqa_delete_{thread}", use_container_width=True):
                    chatbot.delete_thread(thread)
                    st.session_state.docqa_uploaded_docs.pop(thread, None)
                    if thread == st.session_state.docqa_thread_id:
                        st.session_state.docqa_thread_id = str(uuid.uuid4())
                        st.session_state.docqa_messages = []
                    st.rerun()

    st.markdown("---")
    st.markdown("### Document")

    uploaded_file = st.file_uploader(
        "Upload a PDF or text file",
        type=["pdf", "txt"],
        label_visibility="collapsed",
        key="docqa_uploader",
    )

    if uploaded_file is not None:
        already_loaded = uploaded_file.name in st.session_state.docqa_uploaded_docs.get(
            st.session_state.docqa_thread_id, []
        )
        if not already_loaded:
            try:
                with st.spinner(f"Reading {uploaded_file.name}..."):
                    chunks = load_and_split(uploaded_file)
                    build_vectorstore(chunks, st.session_state.docqa_thread_id)
            except Exception as e:
                logger.exception(f"Failed to process uploaded document: {uploaded_file.name}")
                st.error(f"Could not process {uploaded_file.name}: {e}")
            else:
                st.session_state.docqa_uploaded_docs.setdefault(
                    st.session_state.docqa_thread_id, []
                ).append(uploaded_file.name)
                st.toast(f"{uploaded_file.name} is ready to chat about!", icon="✅")

    docs_for_thread = st.session_state.docqa_uploaded_docs.get(st.session_state.docqa_thread_id, [])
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

if not st.session_state.docqa_messages:
    st.markdown(
        '<div class="empty-state">'
        '<span class="mark">◆</span>'
        '<h3>Upload a document to start asking questions about it</h3>'
        '<p>PDF or plain text files are supported.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

USER_AVATAR = "user"
ASSISTANT_AVATAR = "assistant"

for message in st.session_state.docqa_messages:
    avatar = USER_AVATAR if message["role"] == "user" else ASSISTANT_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

if user_input := st.chat_input("Ask about the document...", key="docqa_input"):
    st.session_state.docqa_messages.append({"role": "user", "content": user_input})

    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        response = st.write_stream(chatbot.stream_chat(user_input))

    st.session_state.docqa_messages.append({"role": "assistant", "content": response})
