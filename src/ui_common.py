import streamlit as st
from src.config import ChatbotConfig, load_config


@st.cache_resource
def get_config() -> ChatbotConfig:
    return load_config()


def apply_shared_styling() -> None:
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
        .stApp, .stApp p, .stApp label, .stApp li {
            color: var(--ink) !important;
        }
        .stApp span:not(pre span) {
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

        /* ---- Sidebar page navigation (st.navigation) ---- */
        [data-testid="stSidebarNav"] {
            padding: 1rem 1rem 0.5rem 1rem;
        }
        [data-testid="stSidebarNavItems"] {
            gap: 0.5rem;
            display: flex;
            flex-direction: column;
        }
        [data-testid="stSidebarNavLink"] {
            border: var(--border) !important;
            box-shadow: var(--shadow-sm);
            background: var(--surface) !important;
            padding: 0.55rem 0.8rem !important;
            font-weight: 700;
            transition: transform 0.05s, box-shadow 0.05s;
        }
        [data-testid="stSidebarNavLink"] span {
            color: var(--ink) !important;
        }
        [data-testid="stSidebarNavLink"]:hover {
            background: var(--accent) !important;
        }
        [data-testid="stSidebarNavLink"][aria-current="page"] {
            background: var(--accent) !important;
            box-shadow: none;
            transform: translate(3px, 3px);
        }
        [data-testid="stSidebarNavSeparator"] {
            border-bottom: var(--border);
            margin: 0.5rem 1rem 1rem 1rem;
        }

        /* ---- Text inputs ---- */
        [data-testid="stTextInputRootElement"] {
            border: var(--border) !important;
            box-shadow: var(--shadow-sm);
            background: var(--surface) !important;
            border-radius: 0 !important;
        }
        [data-testid="stTextInputRootElement"] [data-baseweb="base-input"] {
            background: transparent !important;
        }
        [data-testid="stTextInputRootElement"] input {
            color: var(--ink) !important;
            font-weight: 600;
            background: transparent !important;
        }

        /* ---- Buttons outside the sidebar (Generate, Download, etc.) ---- */
        [data-testid="stBaseButton-primary"] {
            border: var(--border) !important;
            box-shadow: var(--shadow-sm);
            background: var(--accent) !important;
            color: var(--ink) !important;
            font-weight: 700;
        }
        [data-testid="stBaseButton-secondary"] {
            border: var(--border) !important;
            box-shadow: var(--shadow-sm);
            background: var(--surface) !important;
            color: var(--ink) !important;
            font-weight: 700;
        }
        [data-testid="stBaseButton-primary"]:hover,
        [data-testid="stBaseButton-secondary"]:hover {
            background: var(--accent-3) !important;
        }
        [data-testid="stBaseButton-primary"]:active,
        [data-testid="stBaseButton-secondary"]:active {
            box-shadow: none;
            transform: translate(3px, 3px);
        }

        /* ---- Status / expander (st.status) ---- */
        [data-testid="stExpander"] {
            border: var(--border) !important;
            box-shadow: var(--shadow-sm);
            background: var(--surface) !important;
        }
        [data-testid="stExpanderDetails"] {
            padding: 0.5rem 1rem 1rem 1rem;
        }

        /* ---- Code blocks in rendered markdown ---- */
        [data-testid="stCode"] {
            border: var(--border) !important;
            box-shadow: var(--shadow-sm);
            margin: 0.75rem 0;
        }
        [data-testid="stCode"] pre {
            margin: 0 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="app-header"><span class="mark">◆</span><h1>{title}</h1></div>'
        f'<div class="app-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )
