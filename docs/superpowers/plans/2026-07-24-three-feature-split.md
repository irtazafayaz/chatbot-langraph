# Three-Feature Split Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split the single-page Streamlit chatbot into three independent pages — Chat, Document Q&A, and Blog Generator — per the approved design at `docs/superpowers/specs/2026-07-24-three-feature-split-design.md`.

**Architecture:** A thin `app.py` entrypoint wires three page files together via `st.navigation()`. A generalized `_SharedEngine`/`ChatbotAgent` (now parameterized by `tools`/`system_prompt` instead of hardcoding them) is reused by both Chat and Document Q&A through a new `agent_factory.py`. The blog-writing graph is extracted from a notebook into an importable `blog_agent.py` module. Shared CSS/config live in `ui_common.py`.

**Tech Stack:** Python 3.13, Streamlit 1.58.0, LangGraph, LangChain (Groq primary / Cerebras fallback), Pydantic.

## Global Constraints

- Use `st.navigation()` + `st.Page()` (Streamlit 1.58 supports this) — not the legacy `pages/` auto-discovery folder convention.
- No automated test suite exists in this repo and none is being introduced (confirmed: no pytest dependency, no `tests/` directory). Every task's verification step is a manual/scripted check (plain Python scripts or the Browser tool), not pytest.
- `_SharedEngine`'s cache key **must** include the tool-set identity — this is correctness-critical (prevents Chat and Document Q&A engines from colliding when other config values match), not a style choice.
- No changes to `rag.py`, `tools.py`, `mcp_client.py`, `model_providers.py`, `config.py`, or `logger.py` beyond what's already committed.
- `src/blog_writing/` (the notebooks) stays untouched and is not imported by the app.
- Generated blog posts save to `blog_posts/` at the repo root (not `src/blog_writing/`).
- Docker must be running locally for GitHub MCP tool loading (pre-existing requirement, unchanged).

---

### Task 1: Generalize `_SharedEngine` / `ChatbotAgent` in `src/agent.py`

**Files:**
- Modify: `src/agent.py` (full rewrite of the parts described below; `_run_async_gen_sync`, `ChatState`, and every `ChatbotAgent` method body except `__init__` stay byte-for-byte identical)

**Interfaces:**
- Consumes: nothing new (still uses `get_llm` from `src/model_providers.py`, `set_active_thread`/`delete_vectorstore` from `src/rag.py`)
- Produces: `ChatbotAgent(config: ChatbotConfig, tools: list, system_prompt: SystemMessage, thread_id: str = "thread_1")` — the `tools`/`system_prompt` params are new and required (no default), inserted before `thread_id`. `_SharedEngine.get(config, tools, system_prompt)` — same new params.

- [ ] **Step 1: Write a verification script that fails against the current code**

Create `scripts/verify_engine_cache.py`:

```python
import sys
sys.path.insert(0, ".")

from langchain_core.messages import SystemMessage
from src.config import load_config
from src.agent import ChatbotAgent
from src.tools import calculator
from src.rag import search_document

config = load_config()

agent_a = ChatbotAgent(config, [calculator], SystemMessage(content="A"), thread_id="verify-cache-a")
agent_b = ChatbotAgent(config, [calculator], SystemMessage(content="B"), thread_id="verify-cache-b")
assert agent_a._engine is agent_b._engine, "same tool set should share one engine instance"

agent_c = ChatbotAgent(config, [search_document], SystemMessage(content="C"), thread_id="verify-cache-c")
assert agent_c._engine is not agent_a._engine, "different tool set must NOT share an engine instance"

for a in (agent_a, agent_b, agent_c):
    a.delete_thread(a.thread_id)

print("OK - engine cache correctly keyed by tool set")
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `.venv/bin/python scripts/verify_engine_cache.py`
Expected: `TypeError: ChatbotAgent.__init__() missing 2 required positional arguments: 'tools' and 'system_prompt'` (or similar — the current signature is `ChatbotAgent(config, thread_id="thread_1")` and doesn't accept `tools`/`system_prompt` at all).

- [ ] **Step 3: Rewrite `src/agent.py`**

Replace the entire file with:

```python
import asyncio
import aiosqlite
from src.config import ChatbotConfig

from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from langgraph.prebuilt import ToolNode, tools_condition
from src.rag import set_active_thread, delete_vectorstore
from src.logger import logger
from src.model_providers import get_llm


def _run_async_gen_sync(loop, agen):
    try:
        while True:
            try:
                item = loop.run_until_complete(agen.__anext__())
            except StopAsyncIteration:
                break
            yield item
    except Exception:
        logger.exception("Error while draining async generator")
        raise

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


class _SharedEngine:
    """Holds everything expensive to build (LLM clients, the compiled graph, the
    checkpointer connection, and the event loop that runs them). One instance is
    shared by every thread that uses the same config and tool set, so opening a
    new chat thread doesn't rebuild the graph or leak a new event loop / sqlite
    connection.
    """

    _instances: dict = {}

    def __init__(self, config: ChatbotConfig, tools: list, system_prompt: SystemMessage):
        self.config = config
        self.tools = tools
        self.system_prompt = system_prompt
        logger.info(f"Initializing shared chatbot engine | model={config.model} | tools={[t.name for t in tools]}")

        self.llm = get_llm(
            tools=self.tools,
            model=config.model,
            cerebras_model=config.cerebras_model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )

        self.loop = asyncio.new_event_loop()
        checkpointer = self.loop.run_until_complete(self._create_checkpointer())

        graph = StateGraph(ChatState)
        graph.add_node("chatbot", self.call_llm)
        graph.add_node("tools", ToolNode(self.tools))

        graph.add_edge(START, "chatbot")
        graph.add_conditional_edges("chatbot", tools_condition)
        graph.add_edge("tools", "chatbot")

        self.graph = graph.compile(checkpointer=checkpointer)
        logger.debug("Graph structure:\n" + self.graph.get_graph().draw_ascii())
        logger.info("Shared chatbot engine initialized successfully")

    @classmethod
    def get(cls, config: ChatbotConfig, tools: list, system_prompt: SystemMessage) -> "_SharedEngine":
        tool_key = tuple(sorted(t.name for t in tools))
        key = (config.github_token, config.model, config.cerebras_model, config.temperature, config.max_tokens, tool_key)
        if key not in cls._instances:
            cls._instances[key] = cls(config, tools, system_prompt)
        return cls._instances[key]

    async def _create_checkpointer(self):
        logger.debug("Creating AsyncSqliteSaver checkpointer")
        conn = await aiosqlite.connect("conversations.db")
        return AsyncSqliteSaver(conn)

    def call_llm(self, state: ChatState) -> ChatState:
        logger.debug(f"call_llm invoked | messages_count={len(state['messages'])}")
        trimmed = trim_messages(
            state["messages"],
            max_tokens=self.config.context_window_tokens,
            token_counter=count_tokens_approximately,
            strategy="last",
            start_on="human",
            include_system=False,
        )
        logger.debug(f"Trimmed to {len(trimmed)} messages before sending to LLM")
        messages = [self.system_prompt] + trimmed
        try:
            response = self.llm.invoke(messages)
        except Exception as exc:
            logger.exception("LLM invocation failed (likely an invalid tool call generated by the model)")
            return {"messages": [AIMessage(content=(
                "Sorry, I ran into an error trying to use a tool for that request "
                f"({exc.__class__.__name__}). Could you try rephrasing it?"
            ))]}
        provider = (response.response_metadata or {}).get("model_name", "unknown")
        logger.debug(f"Response served by model={provider}")
        if getattr(response, "tool_calls", None):
            logger.info(f"LLM requested tool call(s): {[tc['name'] for tc in response.tool_calls]}")
        else:
            logger.debug("LLM returned a direct response (no tool calls)")
        return {"messages": [response]}


class ChatbotAgent:
    def __init__(self, config: ChatbotConfig, tools: list, system_prompt: SystemMessage, thread_id: str = "thread_1"):
        self.config = config
        self.thread_id = thread_id
        engine = _SharedEngine.get(config, tools, system_prompt)
        self._engine = engine
        self._loop = engine.loop
        self.graph = engine.graph
        self.tools = engine.tools
        self.llm = engine.llm
        logger.info(f"ChatbotAgent ready | thread_id={thread_id} | model={config.model}")

    def chat(self, prompt: str) -> str:
        logger.info(f"chat() called | thread={self.thread_id} | prompt={prompt!r}")
        set_active_thread(self.thread_id)
        config = {
            "configurable": {"thread_id": self.thread_id},
            "run_name": "chatbot-response",
            "metadata": {
                "thread_id": self.thread_id,
                "model": self.config.model,
            },
            "tags": ["chatbot", "streamlit"]
        }
        try:
            result = self._loop.run_until_complete(
                self.graph.ainvoke({"messages": [HumanMessage(content=prompt)]}, config=config)
            )
            logger.info("chat() completed successfully")
            return result["messages"][-1].content
        except Exception:
            logger.exception("chat() failed")
            raise

    def stream_chat(self, prompt: str):
        logger.info(f"stream_chat() called | thread={self.thread_id} | prompt={prompt!r}")
        set_active_thread(self.thread_id)
        config = {
            "configurable": {"thread_id": self.thread_id},
            "run_name": "chatbot-stream",
            "metadata": {
                "thread_id": self.thread_id,
                "model": self.config.model,
            },
            "tags": ["chatbot", "streamlit", "streaming"]
        }
        agen = self.graph.astream(
            {"messages": [HumanMessage(content=prompt)]},
            config=config,
            stream_mode="messages"
        )
        try:
            for chunk, metadata in _run_async_gen_sync(self._loop, agen):
                node = metadata.get("langgraph_node")
                logger.debug(f"stream chunk | node={node} | content={chunk.content!r}")
                if node == "chatbot" and chunk.content:
                    yield chunk.content
            logger.info("stream_chat() completed successfully")
        except Exception:
            logger.exception("stream_chat() failed")
            raise

    def get_conversation_history(self):
        logger.debug(f"get_conversation_history() called | thread={self.thread_id}")
        config = {"configurable": {"thread_id": self.thread_id}}
        state = self._loop.run_until_complete(self.graph.aget_state(config))
        history = []
        for message in state.values.get("messages", []):
            if isinstance(message, HumanMessage):
                history.append({"role": "user", "content": message.content})
            elif isinstance(message, AIMessage) and message.content:
                history.append({"role": "assistant", "content": message.content})
        logger.debug(f"Retrieved {len(history)} messages from history")
        return history

    def get_all_threads(self) -> list:
        logger.debug("get_all_threads() called")
        async def _collect():
            threads = []
            async for entry in self.graph.checkpointer.alist(None):
                thread_id = entry.config["configurable"]["thread_id"]
                if thread_id not in threads:
                    threads.append(thread_id)
            return threads
        threads = self._loop.run_until_complete(_collect())
        logger.debug(f"Found {len(threads)} threads")
        return threads

    def delete_thread(self, thread_id: str) -> None:
        logger.info(f"Deleting thread={thread_id}")
        self._loop.run_until_complete(self.graph.checkpointer.adelete_thread(thread_id))
        delete_vectorstore(thread_id)
```

Note what changed vs. the current file: the `SYSTEM_PROMPT` module-level constant is gone (moves to Task 3), `from src.tools import calculator` and `from src.mcp_client import load_github_tools` are gone (tool-building moves to Task 3), `from src.rag import search_document` is dropped from the import (only `set_active_thread`/`delete_vectorstore` remain — those two are still called unconditionally regardless of tool set, matching current behavior exactly and out of scope to change here).

- [ ] **Step 4: Run the verification script again to confirm it passes**

Run: `.venv/bin/python scripts/verify_engine_cache.py`
Expected: `OK - engine cache correctly keyed by tool set`

- [ ] **Step 5: Delete the scratch verification script and commit**

```bash
rm scripts/verify_engine_cache.py
git add src/agent.py
git commit -m "Generalize ChatbotAgent/_SharedEngine to accept tools and system_prompt"
```

---

### Task 2: Create `src/ui_common.py`

**Files:**
- Create: `src/ui_common.py`

**Interfaces:**
- Consumes: `load_config` from `src/config.py`
- Produces: `get_config() -> ChatbotConfig` (cached), `apply_shared_styling() -> None`, `render_header(title: str, subtitle: str) -> None`

- [ ] **Step 1: Create the file**

```python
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


def render_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="app-header"><span class="mark">◆</span><h1>{title}</h1></div>'
        f'<div class="app-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )
```

This CSS is copied verbatim from the current `app.py` (lines 21-239) — no styling changes, only relocation.

- [ ] **Step 2: Verify the module imports cleanly**

Run: `.venv/bin/python -c "from src.ui_common import get_config, apply_shared_styling, render_header; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add src/ui_common.py
git commit -m "Add shared CSS/config module (src/ui_common.py)"
```

---

### Task 3: Create `src/agent_factory.py`

**Files:**
- Create: `src/agent_factory.py`

**Interfaces:**
- Consumes: `ChatbotAgent(config, tools, system_prompt, thread_id)` from Task 1 (`src/agent.py`); `calculator` from `src/tools.py`; `load_github_tools` from `src/mcp_client.py`; `search_document` from `src/rag.py`
- Produces: `build_chat_agent(config: ChatbotConfig, thread_id: str) -> ChatbotAgent`, `build_doc_qa_agent(config: ChatbotConfig, thread_id: str) -> ChatbotAgent`

- [ ] **Step 1: Create the file**

```python
from langchain_core.messages import SystemMessage
from src.agent import ChatbotAgent
from src.config import ChatbotConfig
from src.tools import calculator
from src.mcp_client import load_github_tools
from src.rag import search_document

CHAT_SYSTEM_PROMPT = SystemMessage(content=(
    "You are a helpful assistant with access to tools for math calculations and GitHub lookups. "
    "Only call a tool when the user's request clearly requires it (e.g. asking about a repository, "
    "a GitHub user, commits, issues, code search, or a math expression). "
    "For greetings, small talk, or general questions, respond directly without calling any tool.\n\n"
    "When using search_repositories to find a specific user's or org's repositories, the query string "
    "must include a 'user:<username>' or 'org:<name>' qualifier (e.g. 'user:octocat') - a bare username "
    "will not match by owner and will incorrectly return zero results. Use the separate 'sort' and 'order' "
    "parameters for sorting; never put sort instructions inside the query string, and only use 'asc' or "
    "'desc' for 'order'. If a search returns no results, don't assume the entity has none of that item - "
    "double check the query syntax before reporting a negative result."
))

DOC_QA_SYSTEM_PROMPT = SystemMessage(content=(
    "You are a document Q&A assistant. Always call the search_document tool first to look up content "
    "relevant to the user's question before answering. Answer using only what search_document returns - "
    "if the answer isn't found in the document, say so plainly instead of guessing."
))


def build_chat_agent(config: ChatbotConfig, thread_id: str) -> ChatbotAgent:
    github_tools = load_github_tools(config.github_token)
    tools = [calculator] + github_tools
    return ChatbotAgent(config, tools, CHAT_SYSTEM_PROMPT, thread_id)


def build_doc_qa_agent(config: ChatbotConfig, thread_id: str) -> ChatbotAgent:
    tools = [search_document]
    return ChatbotAgent(config, tools, DOC_QA_SYSTEM_PROMPT, thread_id)
```

- [ ] **Step 2: Write a verification script**

Create `scripts/verify_agent_factory.py`:

```python
import sys
sys.path.insert(0, ".")

from src.ui_common import get_config
from src.agent_factory import build_chat_agent, build_doc_qa_agent

config = get_config()

chat_agent = build_chat_agent(config, "verify-factory-chat")
chat_tool_names = {t.name for t in chat_agent.tools}
assert "calculator" in chat_tool_names, f"expected calculator in chat tools, got {chat_tool_names}"
assert "search_document" not in chat_tool_names, f"chat agent must not have search_document, got {chat_tool_names}"

doc_qa_agent = build_doc_qa_agent(config, "verify-factory-docqa")
assert {t.name for t in doc_qa_agent.tools} == {"search_document"}, \
    f"doc_qa agent should only have search_document, got {[t.name for t in doc_qa_agent.tools]}"

chat_agent.delete_thread("verify-factory-chat")
doc_qa_agent.delete_thread("verify-factory-docqa")

print("OK - build_chat_agent and build_doc_qa_agent produce correctly-scoped tool sets")
```

- [ ] **Step 3: Run it to confirm it fails**

Run: `.venv/bin/python scripts/verify_agent_factory.py`
Expected: `ModuleNotFoundError: No module named 'src.agent_factory'`

- [ ] **Step 4: Create `src/agent_factory.py` with the content from Step 1, then re-run**

Run: `.venv/bin/python scripts/verify_agent_factory.py`
Expected: `OK - build_chat_agent and build_doc_qa_agent produce correctly-scoped tool sets`

(This step requires Docker running locally, since `build_chat_agent` loads GitHub MCP tools via a Docker container — same pre-existing requirement as today's app.)

- [ ] **Step 5: Delete the scratch script and commit**

```bash
rm scripts/verify_agent_factory.py
git add src/agent_factory.py
git commit -m "Add agent_factory.py with build_chat_agent/build_doc_qa_agent"
```

---

### Task 4: Create `src/blog_agent.py`

**Files:**
- Create: `src/blog_agent.py`

**Interfaces:**
- Consumes: `get_llm` from `src/model_providers.py`
- Produces: `BLOG_POSTS_DIR: Path`, `generate_blog_post(topic: str) -> Iterator[dict]` (each yielded dict is `{"orchestrator": dict}` or `{"worker": dict}` or `{"reducer": dict}`; the `"reducer"` dict has keys `final: str` and `filepath: str`), `list_blog_posts() -> list[Path]` (newest first)

- [ ] **Step 1: Create the file**

```python
from __future__ import annotations

import operator
from pathlib import Path
from typing import TypedDict, List, Annotated, Literal

import streamlit as st
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.types import Send
from langgraph.graph import StateGraph, START, END

from src.model_providers import get_llm

BLOG_POSTS_DIR = Path(__file__).resolve().parent.parent / "blog_posts"


class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence describing what the reader should be able to do/understand after this section.")
    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=5,
        description="3-5 concrete, non overlapping subpoints to cover in this section."
    )
    target_words: int = Field(..., description="Target word count for this section (120-450).")
    section_type: Literal[
        "intro", "core", "examples", "checklist", "common_mistakes", "conclusion"
    ] = Field(
        ...,
        description="Use 'common_mistakes' exactly once in the plan."
    )


class Plan(BaseModel):
    blog_title: str
    audience: str = Field(..., description="Who this blog is for.")
    tone: str = Field(..., description="Writing tone (e.g., practical, crisp).")
    tasks: List[Task]


class State(TypedDict):
    topic: str
    plan: Plan
    sections: Annotated[List[str], operator.add]
    final: str
    filepath: str


def orchestrator(state: State) -> State:
    model = get_llm(model="llama-3.3-70b-versatile", max_tokens=2048, temperature=0.2)
    planner = model.with_structured_output(Plan).with_retry(stop_after_attempt=3)

    plan = planner.invoke(
        [
            SystemMessage(
                content=(
                    "You are a senior technical writer and developer advocate. Your job is to produce a "
                    "highly actionable outline for a technical blog post.\n\n"
                    "Hard requirements:\n"
                    "- Create 5-7 sections (tasks) that fit a technical blog.\n"
                    "- Each section must include:\n"
                    "  1) goal (1 sentence: what the reader can do/understand after the section)\n"
                    "  2) 3-5 bullets that are concrete, specific, and non-overlapping\n"
                    "  3) target word count (120-450)\n"
                    "- Include EXACTLY ONE section with section_type='common_mistakes'.\n\n"
                    "Make it technical (not generic):\n"
                    "- Assume the reader is a developer; use correct terminology.\n"
                    "- Prefer design/engineering structure: problem → intuition → approach → implementation → "
                    "trade-offs → testing/observability → conclusion.\n"
                    "- Bullets must be actionable and testable (e.g., 'Show a minimal code snippet for X', "
                    "'Explain why Y fails under Z condition', 'Add a checklist for production readiness').\n"
                    "- Explicitly include at least ONE of the following somewhere in the plan (as bullets):\n"
                    "  * a minimal working example (MWE) or code sketch\n"
                    "  * edge cases / failure modes\n"
                    "  * performance/cost considerations\n"
                    "  * security/privacy considerations (if relevant)\n"
                    "  * debugging tips / observability (logs, metrics, traces)\n"
                    "- Avoid vague bullets like 'Explain X' or 'Discuss Y'. Every bullet should state what "
                    "to build/compare/measure/verify.\n\n"
                    "Ordering guidance:\n"
                    "- Start with a crisp intro and problem framing.\n"
                    "- Build core concepts before advanced details.\n"
                    "- Include one section for common mistakes and how to avoid them.\n"
                    "- End with a practical summary/checklist and next steps.\n\n"
                    "Output must strictly match the Plan schema. Output plain ASCII text only - do not use "
                    "apostrophes, curly quotes, or contractions in any string value.\n"
                )
            ),
            HumanMessage(content=f"Topic: {state['topic']}"),
        ]
    )

    return {"plan": plan}


def fanout(state: State):
    return [
        Send(
            "worker",
            {"topic": state["topic"], "task": task, "plan": state["plan"]},
        )
        for task in state["plan"].tasks
    ]


def worker(payload: dict) -> State:
    model = get_llm(model="llama-3.3-70b-versatile")

    task = payload["task"]
    topic = payload["topic"]
    plan = payload["plan"]

    bullets_text = "\n- " + "\n- ".join(task.bullets)

    section_md = model.invoke([
        SystemMessage(
            content=(
                "You are a senior technical writer and developer advocate. Write ONE section of a technical blog post in Markdown.\n\n"
                "Hard constraints:\n"
                "- Follow the provided Goal and cover ALL Bullets in order (do not skip or merge bullets).\n"
                "- Stay close to the Target words (±15%).\n"
                "- Output ONLY the section content in Markdown (no blog title H1, no extra commentary).\n\n"
                "Technical quality bar:\n"
                "- Be precise and implementation-oriented (developers should be able to apply it).\n"
                "- Prefer concrete details over abstractions: APIs, data structures, protocols, and exact terms.\n"
                "- When relevant, include at least one of:\n"
                "  * a small code snippet (minimal, correct, and idiomatic)\n"
                "  * a tiny example input/output\n"
                "  * a checklist of steps\n"
                "  * a diagram described in text (e.g., 'Flow: A -> B -> C')\n"
                "- Explain trade-offs briefly (performance, cost, complexity, reliability).\n"
                "- Call out edge cases / failure modes and what to do about them.\n"
                "- If you mention a best practice, add the 'why' in one sentence.\n\n"
                "Markdown style:\n"
                "- Start with a '## <Section Title>' heading.\n"
                "- Use short paragraphs, bullet lists where helpful, and code fences for code.\n"
                "- Avoid fluff. Avoid marketing language.\n"
                "- If you include code, keep it focused on the bullet being addressed.\n"
            )
        ),
        HumanMessage(
            content=(
                f"Blog: {plan.blog_title}\n"
                f"Audience: {plan.audience}\n"
                f"Tone: {plan.tone}\n"
                f"Topic: {topic}\n\n"
                f"Section: {task.title}\n"
                f"Section type: {task.section_type}\n"
                f"Goal: {task.goal}\n"
                f"Target words: {task.target_words}\n"
                f"Bullets:{bullets_text}\n"
            )
        ),
    ]).content.strip()

    return {"sections": [section_md]}


def reducer(state: State) -> dict:
    title = state["plan"].blog_title
    body = "\n\n".join(state["sections"]).strip()

    final_md = f"# {title}\n\n{body}\n"

    BLOG_POSTS_DIR.mkdir(parents=True, exist_ok=True)
    filename = "".join(c if c.isalnum() or c in (" ", "_", "-") else "" for c in title)
    filename = filename.strip().lower().replace(" ", "_") + ".md"
    filepath = BLOG_POSTS_DIR / filename
    filepath.write_text(final_md, encoding="utf-8")

    return {"final": final_md, "filepath": str(filepath)}


@st.cache_resource
def _get_graph():
    graph = StateGraph(State)

    graph.add_node("orchestrator", orchestrator)
    graph.add_node("worker", worker)
    graph.add_node("reducer", reducer)

    graph.add_edge(START, "orchestrator")
    graph.add_conditional_edges("orchestrator", fanout, ["worker"])
    graph.add_edge("worker", "reducer")
    graph.add_edge("reducer", END)

    return graph.compile()


def generate_blog_post(topic: str):
    """Yields one LangGraph node-update dict per completed step; the 'reducer'
    update carries the final markdown ('final') and saved file path ('filepath')."""
    graph = _get_graph()
    for update in graph.stream({"topic": topic, "sections": []}, stream_mode="updates"):
        yield update


def list_blog_posts() -> List[Path]:
    """Return saved posts sorted newest first."""
    if not BLOG_POSTS_DIR.exists():
        return []
    return sorted(BLOG_POSTS_DIR.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
```

- [ ] **Step 2: Write a verification script that exercises the real graph end-to-end**

Create `scripts/verify_blog_agent.py`:

```python
import sys
sys.path.insert(0, ".")

from pathlib import Path
from src.blog_agent import generate_blog_post, list_blog_posts, BLOG_POSTS_DIR

before = set(list_blog_posts())

reducer_update = None
for update in generate_blog_post("Write a short note on Python decorators"):
    print("event:", list(update.keys()))
    if "reducer" in update:
        reducer_update = update["reducer"]

assert reducer_update is not None, "graph did not reach the reducer node"
assert "filepath" in reducer_update, f"reducer update missing filepath: {reducer_update.keys()}"
saved_path = Path(reducer_update["filepath"])
assert saved_path.exists(), f"saved file does not exist: {saved_path}"
assert saved_path.parent == BLOG_POSTS_DIR, f"post saved outside BLOG_POSTS_DIR: {saved_path}"

after = set(list_blog_posts())
assert saved_path in after and saved_path not in before, "list_blog_posts did not pick up the new post"

print(f"OK - generated and saved: {saved_path}")
```

- [ ] **Step 3: Run it to confirm it fails**

Run: `.venv/bin/python scripts/verify_blog_agent.py`
Expected: `ModuleNotFoundError: No module named 'src.blog_agent'`

- [ ] **Step 4: Create `src/blog_agent.py` with the content from Step 1, then re-run**

Run: `.venv/bin/python scripts/verify_blog_agent.py`
Expected: `OK - generated and saved: blog_posts/write_a_short_note_on_python_decorators.md` (exact filename depends on the model's chosen title). This makes real Groq/Cerebras API calls and takes roughly 30-90 seconds.

- [ ] **Step 5: Delete the scratch script and commit**

```bash
rm scripts/verify_blog_agent.py
echo "blog_posts/" >> .gitignore
git add src/blog_agent.py .gitignore
git commit -m "Add blog_agent.py - blog-writing graph extracted from the notebook"
```

Note: `blog_posts/` is added to `.gitignore` since generated posts are runtime output, not source — consistent with how `chroma_db/` and `conversations.db` are already ignored.

---

### Task 5: Create `src/pages/chat.py`

**Files:**
- Create: `src/pages/__init__.py` (empty, makes it a package)
- Create: `src/pages/chat.py`

**Interfaces:**
- Consumes: `get_config`, `apply_shared_styling`, `render_header` from `src/ui_common.py` (Task 2); `build_chat_agent` from `src/agent_factory.py` (Task 3)
- Produces: a runnable Streamlit page (no importable functions consumed by later tasks)

- [ ] **Step 1: Create the package marker**

```bash
touch src/pages/__init__.py
```

- [ ] **Step 2: Create `src/pages/chat.py`**

```python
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
```

- [ ] **Step 3: Verify it parses (full behavioral check happens in Task 9, once `app.py` wires all pages together)**

Run: `.venv/bin/python -m py_compile src/pages/chat.py`
Expected: no output, exit code 0

- [ ] **Step 4: Commit**

```bash
git add src/pages/__init__.py src/pages/chat.py
git commit -m "Add Chat page (src/pages/chat.py)"
```

---

### Task 6: Create `src/pages/document_qa.py`

**Files:**
- Create: `src/pages/document_qa.py`

**Interfaces:**
- Consumes: `get_config`, `apply_shared_styling`, `render_header` from `src/ui_common.py` (Task 2); `build_doc_qa_agent` from `src/agent_factory.py` (Task 3); `load_and_split`, `build_vectorstore` from `src/rag.py` (unchanged); `logger` from `src/logger.py` (unchanged)
- Produces: a runnable Streamlit page

- [ ] **Step 1: Create `src/pages/document_qa.py`**

```python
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
```

- [ ] **Step 2: Verify it parses**

Run: `.venv/bin/python -m py_compile src/pages/document_qa.py`
Expected: no output, exit code 0

- [ ] **Step 3: Commit**

```bash
git add src/pages/document_qa.py
git commit -m "Add Document Q&A page (src/pages/document_qa.py)"
```

---

### Task 7: Create `src/pages/blog_generator.py`

**Files:**
- Create: `src/pages/blog_generator.py`

**Interfaces:**
- Consumes: `apply_shared_styling`, `render_header` from `src/ui_common.py` (Task 2); `generate_blog_post`, `list_blog_posts` from `src/blog_agent.py` (Task 4); `logger` from `src/logger.py` (unchanged)
- Produces: a runnable Streamlit page

- [ ] **Step 1: Create `src/pages/blog_generator.py`**

```python
from pathlib import Path

import streamlit as st

from src.ui_common import apply_shared_styling, render_header
from src.blog_agent import generate_blog_post, list_blog_posts
from src.logger import logger

apply_shared_styling()
render_header("Blog Generator", "Generate a technical blog post from a topic.")

if "blog_current_result" not in st.session_state:
    st.session_state.blog_current_result = None  # {"title": str, "content": str, "path": str}

with st.sidebar:
    st.markdown("### Past Posts")

    posts = list_blog_posts()
    if posts:
        for post_path in posts:
            label = post_path.stem.replace("_", " ").title()
            if st.button(label, key=f"blog_open_{post_path.name}", use_container_width=True):
                st.session_state.blog_current_result = {
                    "title": label,
                    "content": post_path.read_text(encoding="utf-8"),
                    "path": str(post_path),
                }
                st.rerun()
    else:
        st.caption("No posts generated yet.")

    st.markdown("---")
    st.markdown('<div class="sidebar-footer">LangGraph · Groq · Cerebras fallback</div>', unsafe_allow_html=True)

topic = st.text_input("Blog topic", placeholder="e.g. Write a blog on Self Attention", key="blog_topic")
generate_clicked = st.button("Generate", type="primary", key="blog_generate")

if generate_clicked and topic.strip():
    total_sections = None
    sections_done = 0
    final_md = None
    filepath = None

    with st.status("Generating blog post...", expanded=True) as status:
        try:
            for update in generate_blog_post(topic.strip()):
                if "orchestrator" in update:
                    total_sections = len(update["orchestrator"]["plan"].tasks)
                    status.write(f"Outline ready - {total_sections} sections planned.")
                elif "worker" in update:
                    sections_done += 1
                    label = f"Writing section {sections_done}"
                    if total_sections:
                        label += f" of {total_sections}"
                    status.write(f"{label}...")
                elif "reducer" in update:
                    final_md = update["reducer"]["final"]
                    filepath = update["reducer"]["filepath"]
                    status.write("Assembling post...")
        except Exception as e:
            logger.exception("Blog generation failed")
            status.update(label="Failed", state="error")
            st.error(f"Blog generation failed: {e}")
        else:
            if filepath:
                status.update(label="Done!", state="complete")
                st.session_state.blog_current_result = {
                    "title": topic.strip(),
                    "content": final_md,
                    "path": filepath,
                }

result = st.session_state.blog_current_result
if result:
    st.markdown("---")
    st.markdown(result["content"])
    st.download_button(
        "Download as Markdown",
        data=result["content"],
        file_name=Path(result["path"]).name,
        mime="text/markdown",
        key="blog_download",
    )
```

- [ ] **Step 2: Verify it parses**

Run: `.venv/bin/python -m py_compile src/pages/blog_generator.py`
Expected: no output, exit code 0

- [ ] **Step 3: Commit**

```bash
git add src/pages/blog_generator.py
git commit -m "Add Blog Generator page (src/pages/blog_generator.py)"
```

---

### Task 8: Rewrite `app.py` as the multipage entrypoint

**Files:**
- Modify: `app.py` (full rewrite — replaces the entire current file, whose content has moved into `src/ui_common.py` and `src/pages/*.py` across Tasks 2, 5, 6)

**Interfaces:**
- Consumes: `src/pages/chat.py`, `src/pages/document_qa.py`, `src/pages/blog_generator.py` (Tasks 5-7) as file paths passed to `st.Page`
- Produces: the running application entrypoint (nothing importable by other code)

- [ ] **Step 1: Replace `app.py`**

```python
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
```

- [ ] **Step 2: Verify it parses**

Run: `.venv/bin/python -m py_compile app.py`
Expected: no output, exit code 0

- [ ] **Step 3: Commit**

```bash
git add app.py
git commit -m "Rewrite app.py as a thin st.navigation entrypoint for the three pages"
```

---

### Task 9: End-to-end verification across all three pages

**Files:** none (verification only)

**Interfaces:** none

- [ ] **Step 1: Start the app**

Use the project's Browser tool with the existing `.claude/launch.json` config named `"streamlit"` (already points at `app.py` on port 8501 — no changes needed there) to launch and open the app.

- [ ] **Step 2: Verify Chat page**

- Confirm the sidebar shows "Conversations" (no document uploader).
- Send a general message (e.g. "hello") — confirm a direct reply with no tool call.
- Send a calculator question (e.g. "what is 12 * 7?") — confirm it uses the calculator tool and returns 84.
- Send a GitHub question (e.g. "look up the octocat GitHub user") — confirm a GitHub tool call succeeds.
- Click "New chat", confirm a fresh empty thread; switch back to the previous thread via the sidebar list, confirm history reloads; delete a thread, confirm it disappears from the list.

- [ ] **Step 3: Verify Document Q&A page**

- Navigate to the "Document Q&A" page.
- Upload a small `.txt` file with distinctive content (e.g. a paragraph containing an invented fact like "Project Zephyr launched in 1994").
- Ask a question grounded in that content (e.g. "when did Project Zephyr launch?") — confirm the answer reflects the document.
- Ask an unrelated question (e.g. "what's 2+2?") — confirm the agent does not use the calculator tool (it has none) and either declines or attempts document search and reports the answer isn't in the document.
- Switch back to the Chat page and ask "what's in the document I uploaded?" — confirm the Chat agent has no awareness of it (proves the engine-cache-key fix from Task 1 is working: Chat and Document Q&A are genuinely separate engines).

- [ ] **Step 4: Verify Blog Generator page**

- Navigate to the "Blog Generator" page.
- Enter a topic (e.g. "Write a blog on binary search trees") and click "Generate".
- Confirm the status panel updates through "Outline ready - N sections planned", then "Writing section X of N..." for each section, then completes.
- Confirm the generated post renders below and a "Download as Markdown" button appears.
- Confirm the post now appears under "Past Posts" in the sidebar; click it and confirm it reloads the same content.

- [ ] **Step 5: Verify the Blog Generator's forced-failure path**

- Temporarily set an invalid value for `GROQ_API_KEY` in `.env` (e.g. append `_INVALID` to the real key), restart the app, and click "Generate" again.
- Confirm the status panel shows `state="error"` and the page displays `st.error("Blog generation failed: ...")` rather than an unhandled traceback.
- Restore the original `GROQ_API_KEY` value in `.env` and restart the app afterward.

- [ ] **Step 6: Take a screenshot of each page as proof, then report results to the user**

No commit needed for this task (verification only) unless issues are found and fixed, in which case commit those fixes with a message describing what was wrong.

---

## Addendum (discovered during Task 5 review): thread storage isolation

Task 5's task reviewer flagged, and the controller confirmed, a gap this plan's original design missed: `_SharedEngine._create_checkpointer` (Task 1) connects to a single hardcoded `"conversations.db"` file regardless of tool set, and `get_all_threads()` lists every thread in that shared file with no filtering. Since Chat and Document Q&A are separate `_SharedEngine` instances (correctly, per Task 1's tool-set cache key) but would share this one file, Chat's sidebar would show Document Q&A's threads and vice versa, and opening a thread from the wrong page would continue that conversation under the wrong tool set.

**Fix (applied as Task 1b, between Task 5 and Task 6):** `ChatbotAgent`/`_SharedEngine` gained a required `namespace: str` parameter (positioned after `system_prompt`, before `thread_id`), used to pick a namespaced sqlite filename (`conversations_{namespace}.db`) and folded into the engine cache key. `agent_factory.py`'s `build_chat_agent`/`build_doc_qa_agent` absorb this internally (`namespace="chat"` / `namespace="docqa"`) — their own public signatures are unchanged, so no page file (Task 5, or the not-yet-built Tasks 6-8) needed any change. See `.superpowers/sdd/task-1b-brief.md` in the implementation worktree for the exact diff.
