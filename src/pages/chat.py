import uuid

import streamlit as st

from src.ui_common import get_config, apply_shared_styling, render_header
from src.agent_factory import build_chat_agent

apply_shared_styling()
render_header("Chat", "Chat, run calculations, or explore GitHub repositories.")


@st.cache_resource
def get_chat_agent(thread_id: str):
    return build_chat_agent(get_config(), thread_id)


if "chat_thread_id" not in st.session_state:
    st.session_state.chat_thread_id = str(uuid.uuid4())

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

chatbot = get_chat_agent(st.session_state.chat_thread_id)

if not st.session_state.chat_messages:
    st.session_state.chat_messages = chatbot.get_conversation_history()

with st.sidebar:
    st.markdown("### Conversations")

    if st.button("+  New chat", use_container_width=True, key="chat_new"):
        st.session_state.chat_thread_id = str(uuid.uuid4())
        st.session_state.chat_messages = []
        st.rerun()

    threads = chatbot.get_all_threads()
    if threads:
        for thread in threads:
            is_active = thread == st.session_state.chat_thread_id
            label = f"{'●' if is_active else '○'}  {thread[:8]}"
            col1, col2 = st.columns([5, 1], vertical_alignment="center")
            with col1:
                if st.button(label, key=f"chat_thread_{thread}", use_container_width=True):
                    st.session_state.chat_thread_id = thread
                    st.session_state.chat_messages = []
                    st.rerun()
            with col2:
                if st.button("×", key=f"chat_delete_{thread}", use_container_width=True):
                    chatbot.delete_thread(thread)
                    if thread == st.session_state.chat_thread_id:
                        st.session_state.chat_thread_id = str(uuid.uuid4())
                        st.session_state.chat_messages = []
                    st.rerun()

    st.markdown("---")
    st.markdown('<div class="sidebar-footer">LangGraph · Groq · Cerebras fallback</div>', unsafe_allow_html=True)

if not st.session_state.chat_messages:
    st.markdown(
        '<div class="empty-state">'
        '<span class="mark">◆</span>'
        '<h3>Start a conversation</h3>'
        '<p>Ask a question, run a calculation, or look up a GitHub repo.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

USER_AVATAR = "user"
ASSISTANT_AVATAR = "assistant"

for message in st.session_state.chat_messages:
    avatar = USER_AVATAR if message["role"] == "user" else ASSISTANT_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

if user_input := st.chat_input("Type your message...", key="chat_input"):
    st.session_state.chat_messages.append({"role": "user", "content": user_input})

    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        response = st.write_stream(chatbot.stream_chat(user_input))

    st.session_state.chat_messages.append({"role": "assistant", "content": response})
