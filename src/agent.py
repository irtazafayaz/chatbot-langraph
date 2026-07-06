import sqlite3
import asyncio
import aiosqlite
from src.config import ChatbotConfig
from langchain_groq import ChatGroq

from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

SYSTEM_PROMPT = SystemMessage(content=(
    "You are a helpful assistant with access to tools for math calculations and GitHub lookups. "
    "Only call a tool when the user's request clearly requires it (e.g. asking about a repository, "
    "a GitHub user, commits, issues, code search, or a math expression). "
    "For greetings, small talk, or general questions, respond directly without calling any tool."
))

from langgraph.prebuilt import ToolNode, tools_condition
from src.tools import calculator
from src.mcp_client import load_github_tools
from src.logger import logger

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

class ChatbotAgent:
    def __init__(self, config: ChatbotConfig, thread_id: str = "thread_1"):
        logger.info(f"Initializing ChatbotAgent | thread_id={thread_id} | model={config.model}")
        self.config = config
        github_tools = load_github_tools(self.config.github_token)
        self.tools = [calculator] + github_tools
        logger.info(f"Loaded {len(self.tools)} total tools: {[t.name for t in self.tools]}")

        self.llm = ChatGroq(
            model=self.config.model,
            groq_api_key=self.config.groq_api_key,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        )
        self.llm = self.llm.bind_tools(self.tools)

        conn = sqlite3.connect("conversations.db", check_same_thread=False)
        self._loop = asyncio.new_event_loop()
        memory = self._loop.run_until_complete(self._create_checkpointer())

        graph = StateGraph(ChatState)
        graph.add_node("chatbot", self.call_llm)
        graph.add_node("tools", ToolNode(self.tools))

        graph.add_edge(START, "chatbot")
        graph.add_conditional_edges("chatbot", tools_condition)
        graph.add_edge("tools", "chatbot")

        self.graph = graph.compile(checkpointer=memory)
        logger.debug("Graph structure:\n" + self.graph.get_graph().draw_ascii())
        self.thread_id = thread_id
        logger.info("ChatbotAgent initialized successfully")

    def chat(self, prompt: str) -> str:
        logger.info(f"chat() called | thread={self.thread_id} | prompt={prompt!r}")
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
            role = "user" if isinstance(message, HumanMessage) else "assistant"
            history.append({"role": role, "content": message.content})
        logger.debug(f"Retrieved {len(history)} messages from history")
        return history

    def call_llm(self, state: ChatState) -> ChatState:
        logger.debug(f"call_llm invoked | messages_count={len(state['messages'])}")
        messages = [SYSTEM_PROMPT] + state["messages"]
        response = self.llm.invoke(messages)
        if getattr(response, "tool_calls", None):
            logger.info(f"LLM requested tool call(s): {[tc['name'] for tc in response.tool_calls]}")
        else:
            logger.debug("LLM returned a direct response (no tool calls)")
        return {"messages": [response]}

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

    async def _create_checkpointer(self):
        logger.debug("Creating AsyncSqliteSaver checkpointer")
        conn = await aiosqlite.connect("conversations.db")
        return AsyncSqliteSaver(conn)
           