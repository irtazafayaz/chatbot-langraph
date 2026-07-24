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
    return ChatbotAgent(config, tools, CHAT_SYSTEM_PROMPT, "chat", thread_id)


def build_doc_qa_agent(config: ChatbotConfig, thread_id: str) -> ChatbotAgent:
    tools = [search_document]
    return ChatbotAgent(config, tools, DOC_QA_SYSTEM_PROMPT, "docqa", thread_id)
