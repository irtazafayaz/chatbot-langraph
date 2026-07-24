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
from src.tools import calculator
from src.mcp_client import load_github_tools
from src.rag import search_document, set_active_thread, delete_vectorstore
from src.logger import logger
from src.model_providers import get_llm

SYSTEM_PROMPT = SystemMessage(content=(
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
    """Holds everything expensive to build (LLM clients, GitHub MCP/Docker tools,
    the compiled graph, the checkpointer connection, and the event loop that runs
    them). One instance is shared by every thread that uses the same config, so
    opening a new chat thread doesn't spin up a new Docker container or leak a
    new event loop / sqlite connection.
    """

    _instances: dict = {}

    def __init__(self, config: ChatbotConfig):
        self.config = config
        logger.info(f"Initializing shared chatbot engine | model={config.model}")

        github_tools = load_github_tools(config.github_token)
        self.tools = [calculator, search_document] + github_tools
        logger.info(f"Loaded {len(self.tools)} total tools: {[t.name for t in self.tools]}")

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
    def get(cls, config: ChatbotConfig) -> "_SharedEngine":
        key = (config.github_token, config.model, config.cerebras_model, config.temperature, config.max_tokens)
        if key not in cls._instances:
            cls._instances[key] = cls(config)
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
        messages = [SYSTEM_PROMPT] + trimmed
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
    def __init__(self, config: ChatbotConfig, thread_id: str = "thread_1"):
        self.config = config
        self.thread_id = thread_id
        engine = _SharedEngine.get(config)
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
                # Skip AIMessages that only carry tool_calls with no visible text,
                # and skip ToolMessages entirely - they're internal plumbing, not chat turns.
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
