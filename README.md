# LangGraph Chatbot

A Streamlit chatbot built on [LangGraph](https://github.com/langchain-ai/langgraph), powered by Groq for inference (with automatic fallback to Cerebras if Groq errors or hits a rate limit), with tool-calling support for math calculations, GitHub lookups (via the official [GitHub MCP server](https://github.com/github/github-mcp-server)), and Q&A over uploaded documents (RAG).

## Features

- Conversational chat UI (Streamlit) with streaming responses
- Persistent conversation history per thread, stored in SQLite
- Automatic LLM fallback: Groq is primary, Cerebras is used transparently if Groq errors (e.g. rate limit)
- Tool calling:
  - `calculator` — evaluates math expressions
  - GitHub tools (via MCP) — search repositories, search code, list commits/issues, get file contents, get authenticated user info
  - `search_document` — answers questions about a document you upload (RAG via Chroma + local embeddings)
- Multiple conversation threads, switchable from the sidebar, with per-thread delete

## Prerequisites

- Python 3.13+
- [Docker](https://www.docker.com/) (running) — required to launch the GitHub MCP server
- A [Groq API key](https://console.groq.com/keys)
- A [Cerebras API key](https://cerebras.ai/cloud) (used as fallback if Groq fails)
- A [GitHub personal access token](https://github.com/settings/tokens) (classic, scopes: `repo`, `read:org`)

## Setup

1. **Clone and create a virtual environment**

   ```bash
   git clone https://github.com/irtazafayaz/chatbot-langraph.git
   cd chatbot-langraph
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Pull the GitHub MCP server Docker image**

   ```bash
   docker pull ghcr.io/github/github-mcp-server
   ```

4. **Configure environment variables**

   Create a `.env` file in the project root:

   ```
   GROQ_API_KEY=your_groq_api_key
   GITHUB_PERSONAL_ACCESS_TOKEN=your_github_token
   CEREBRAS_API_KEY=your_cerebras_api_key
   GROQ_API_MODEL=llama-3.3-70b-versatile
   CEREBRAS_MODEL=llama-3.3-70b
   GROQ_API_TEMPERATURE=0.7
   GROQ_API_MAX_TOKENS=2048
   ```

## Usage

Start the app:

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

- Type a message in the chat box to talk to the bot.
- Ask math questions (e.g. "what is 25 * 48?") to trigger the calculator tool.
- Ask GitHub questions (e.g. "search for repositories about langgraph", "who am I on GitHub?") to trigger the GitHub MCP tools.
- Use **New Chat** in the sidebar to start a fresh conversation thread.
- Past threads are listed in the sidebar and can be reopened at any time.

## Project structure

```
app.py                 # Streamlit UI
src/
  agent.py             # LangGraph graph definition, chat/stream logic, LLM fallback chain
  config.py            # Loads configuration from environment variables
  tools.py             # Local tools (e.g. calculator)
  mcp_client.py         # Connects to the GitHub MCP server, exposes its tools
  rag.py               # Document ingestion, Chroma vector store, search_document tool
  logger.py            # Shared logging setup
```

## Notes

- The agent runs on Groq's `llama-3.3-70b-versatile` model by default. Groq's function-calling is less robust with large tool sets, so only a curated subset of GitHub MCP tools is loaded (see `ALLOWED_GITHUB_TOOLS` in `src/mcp_client.py`).
- If Groq errors (e.g. daily/per-minute rate limit), the agent automatically retries the same request against Cerebras via LangChain's `Runnable.with_fallbacks()` — see `_build_llm_with_fallback` in `src/agent.py`. No user-facing interruption.
- Conversation history sent to the LLM is trimmed to a ~4000-token budget per request (`trim_messages` in `call_llm`) so long threads don't blow past provider rate limits.
- Conversation state is persisted to `conversations.db` (SQLite) via LangGraph's checkpointer, so history survives app restarts.
- Uploaded documents are chunked, embedded locally (`sentence-transformers`), and stored per-thread in `./chroma_db/<thread_id>` via Chroma.
