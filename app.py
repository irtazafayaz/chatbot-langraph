import streamlit as st

st.set_page_config(
    page_title="LangGraph Chatbot",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page("src/pages/chat.py", title="Chat", icon="💬", default=True),
    st.Page("src/pages/document_qa.py", title="Document Q&A", icon="📄"),
    st.Page("src/pages/blog_generator.py", title="Blog Generator", icon="📝"),
]

st.navigation(pages).run()
