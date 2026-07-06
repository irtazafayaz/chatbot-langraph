import uuid

import streamlit as st
from src.config import load_config
from src.agent import ChatbotAgent


# Page configuration
st.set_page_config(
    page_title="LangGraph Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 LangGraph Chatbot")
st.markdown("---")

@st.cache_resource
def get_config():
    return load_config()

@st.cache_resource
def get_chatbot(thread_id: str):
    return ChatbotAgent(get_config(), thread_id)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# Initialize session state for conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Get chatbot instance (cached per thread_id so it's built once, not on every rerun)
chatbot = get_chatbot(st.session_state.thread_id)

# After creating chatbot, load history if messages is empty
if not st.session_state.messages:
    st.session_state.messages = chatbot.get_conversation_history()
    
# New Chat button
if st.sidebar.button("New Chat"):
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.rerun() 
    
# Load past threads in sidebar
threads = chatbot.get_all_threads()
for thread in threads:
    if st.sidebar.button(thread):
        st.session_state.thread_id = thread
        st.session_state.messages = []
        st.rerun() 
        
# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input form
if user_input := st.chat_input("Type your message..."):
    # Add user message to session state
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)

    # Get AI response
    with st.chat_message("assistant"):
        response = st.write_stream(chatbot.stream_chat(user_input))

    # Add AI response to session state
    st.session_state.messages.append({"role": "assistant", "content": response})
