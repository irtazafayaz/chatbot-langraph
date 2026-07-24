# Three-Feature Split — Design

## Context

The app is currently a single-page Streamlit chatbot (`app.py`) backed by one LangGraph
agent (`src/agent.py`) whose tool list bundles GitHub tools, a calculator, and a
`search_document` RAG tool together. A separate, unrelated capability — a multi-agent
blog-writing graph (planner → parallel section writers → assembler) — exists only as
notebook cells in `src/blog_writing/improved_prompting.ipynb` and isn't reachable from
the app at all.

The goal is to split the app into three independent features, each on its own page:

1. **Chat** — general chat + GitHub tools + calculator.
2. **Document Q&A** — upload a document, ask questions grounded in it.
3. **Blog Generator** — generate a blog post from a topic and view/browse past posts.

## Navigation

Streamlit multipage app using `st.navigation()` + `st.Page()` (available in the
project's Streamlit 1.58). A thin `app.py` entrypoint runs shared setup exactly once
(`st.set_page_config()`, the CSS block) and then routes to three page modules. This was
chosen over the classic `pages/` auto-discovery folder because `st.set_page_config()`
and the shared CSS have one clear home instead of being duplicated/imported into three
separate top-level page files.

## File layout

```
app.py                          # entrypoint: page_config, shared CSS, st.navigation([...])
src/
  ui_common.py                  # shared CSS block + get_config() cached resource
  agent_factory.py              # build_chat_agent(thread_id), build_doc_qa_agent(thread_id)
  blog_agent.py                 # NEW - blog graph extracted from the notebook
  pages/
    chat.py                     # Feature 1
    document_qa.py              # Feature 2
    blog_generator.py           # Feature 3
  agent.py                      # ChatState, _SharedEngine, ChatbotAgent - generalized
  rag.py, tools.py, model_providers.py, config.py, logger.py, mcp_client.py  # unchanged
  blog_writing/                 # unchanged - notebook-only experimentation, not imported by the app
blog_posts/                     # NEW - output dir for generated posts
```

`src/blog_writing/` (the notebooks) remains as-is — notebook-only experimentation
space, not imported by the app.

## Shared foundation

**`src/ui_common.py`** holds the CSS `st.markdown(...)` block (relocated verbatim from
today's `app.py`) behind a small `apply_shared_styling()` function, plus the existing
`get_config()` `@st.cache_resource` function. Each page calls
`apply_shared_styling()` at the top.

**`agent.py` generalization.** `_SharedEngine.__init__` and `_SharedEngine.get()`
currently hardcode `tools = [calculator, search_document] + github_tools` and a single
module-level `SYSTEM_PROMPT`. These become parameters:

```python
class _SharedEngine:
    def __init__(self, config: ChatbotConfig, tools: list, system_prompt: SystemMessage):
        ...

    @classmethod
    def get(cls, config: ChatbotConfig, tools: list, system_prompt: SystemMessage) -> "_SharedEngine":
        tool_key = tuple(sorted(t.name for t in tools))
        key = (config.github_token, config.model, config.cerebras_model,
               config.temperature, config.max_tokens, tool_key)
        ...
```

The cache key **must** include `tool_key`. Without it, Chat's and Document Q&A's
engines could resolve to the same cached instance when their other config values
match, silently giving one page the other's tools — this is a correctness requirement
of the refactor, not a style preference.

`ChatbotAgent.__init__` takes the same `tools`/`system_prompt` and passes them through
to `_SharedEngine.get()`. `chat()`, `stream_chat()`, `get_conversation_history()`,
`get_all_threads()`, and `delete_thread()` are unchanged.

**`src/agent_factory.py`** exposes:

```python
def build_chat_agent(thread_id: str) -> ChatbotAgent:
    # calculator + GitHub tools, existing SYSTEM_PROMPT

def build_doc_qa_agent(thread_id: str) -> ChatbotAgent:
    # search_document only, new focused system prompt:
    # "Answer questions using only the uploaded document's content;
    #  say so if the answer isn't in it."
```

## Feature 1 — Chat (`src/pages/chat.py`)

Near-identical to today's `app.py` chat logic, minus the document uploader:

- Session state: `chat_thread_id`, `chat_messages` (namespaced — `st.navigation` shares
  `st.session_state` across all pages in one Python session, so Chat and Document Q&A
  must not reuse bare `thread_id`/`messages` keys or they'll collide when switching
  pages).
- Sidebar: "Conversations" — New chat / switch thread / delete thread, backed by
  `build_chat_agent(thread_id)`. Same UI as today.

## Feature 2 — Document Q&A (`src/pages/document_qa.py`)

Same skeleton as Chat, with tools swapped and the document uploader retained:

- Session state: `docqa_thread_id`, `docqa_messages`, `docqa_uploaded_docs`.
- Sidebar: file uploader + doc list (moved from today's `app.py`), plus the same New
  chat / switch / delete thread pattern as Chat. This fits naturally because `rag.py`
  already scopes vectorstores per `thread_id` (`chroma_db/{thread_id}`), and
  `ChatbotAgent.delete_thread()` already calls `delete_vectorstore(thread_id)` on
  delete — each thread here is already, functionally, "one document conversation."
- `build_doc_qa_agent(thread_id)` instead of `build_chat_agent`.
- Empty-state copy: "Upload a document to start asking questions about it."
- **Fix while touching this code:** wrap `load_and_split`/`build_vectorstore` in
  try/except → `st.error(...)` + `logger.exception(...)`. Today's `app.py` has no error
  handling here at all, so a bad/corrupt upload currently crashes with a raw traceback;
  since this block is being rewritten anyway, add the same error-surfacing pattern
  already used elsewhere (toast on success, error on failure).

No changes to `rag.py`, `tools.py`, or `mcp_client.py`.

## Feature 3 — Blog Generator

**`src/blog_agent.py`** (new module, extracted from `improved_prompting.ipynb`):

- `Task`, `Plan`, `State` — same schema as the notebook.
- `orchestrator`, `worker`, `fanout`, `reducer` — same logic as the notebook, including
  the fixes already committed: `max_tokens=2048`, `temperature=0.2`,
  `.with_retry(stop_after_attempt=3)`, explicit `model="llama-3.3-70b-versatile"`, and
  the Cerebras fallback (now pointed at `gpt-oss-120b`, which is available on the
  account — see `model_providers.py`).
- Two changes from the notebook version:
  1. `reducer` writes to `blog_posts/` at the repo root (not `src/blog_writing/`), and
     returns the saved path in state: `State.filepath: str`, alongside `final`. This
     lets the page list/reopen posts without re-deriving the slugified filename.
  2. The compiled graph is built once behind `_get_graph()`, cached with
     `@st.cache_resource` — Streamlit reruns the whole script on every interaction, so
     without caching the graph (and its LLM clients) would rebuild on every click.
- Public generator function:

  ```python
  def generate_blog_post(topic: str):
      graph = _get_graph()
      for update in graph.stream({"topic": topic, "sections": []}, stream_mode="updates"):
          yield update   # {"orchestrator": {...}} | {"worker": {...}} | {"reducer": {...}}
  ```

  Because `fanout` dispatches one `worker` call per planned section via `Send`,
  `stream_mode="updates"` emits a separate update per worker completion — the page
  counts these against `len(plan.tasks)` (known once the `orchestrator` update
  arrives) to show "Writing section 3 of 6...".

**`src/pages/blog_generator.py`:**

- Sidebar "Past Posts": lists files in `blog_posts/` sorted by mtime descending (read
  straight off disk, no DB); clicking one loads its content into the main view.
- Main area: topic text input + "Generate" button.
- On click: `st.status("Generating blog post...", expanded=True)` wraps the
  `generate_blog_post()` loop, updating the status label as orchestrator/worker/reducer
  events arrive per the counting scheme above, then `status.update(state="complete")`.
- Result render: `st.markdown(final_md)` + a `st.download_button` for the `.md` file.
- Session state: `blog_current_result` holds the last-generated (or last-opened) post so
  it survives Streamlit's rerun-on-every-interaction behavior without regenerating.
- No thread/conversation model — stateless generate-and-view, unlike the other two
  pages.
- Error handling: the generator loop runs in try/except; on failure (e.g. retries
  exhausted under sustained rate-limiting), show
  `st.error("Blog generation failed: ...")`, log via `logger.exception`, and leave
  whatever progress was already shown in the status panel visible rather than clearing
  it.

## Error handling summary

| Area | Behavior |
|---|---|
| Engine cache key | Must include tool-set identity — prevents Chat/Doc-Q&A engine collision |
| Chat / Doc Q&A LLM call failure | Existing `_SharedEngine.call_llm` try/except → friendly `AIMessage` (unchanged) |
| Document upload failure | New: try/except → `st.error` + `logger.exception` (today has none) |
| Blog generation failure | New: try/except around streaming loop → `st.error` + `logger.exception`, partial progress stays visible |
| Config/startup failure (missing API keys) | Unchanged — still raises at startup; out of scope for this restructure |

## Testing

No test suite or pytest dependency exists in this repo currently, and introducing one
is out of scope for this restructure. Verification is a manual pass through the running
app for each feature:

- **Chat:** send a message, ask a GitHub question, ask a calculator question,
  create/switch/delete threads — confirm no `search_document` tool leakage.
- **Document Q&A:** upload a file, ask a question grounded in it, confirm the Chat
  page's agent has no document awareness (i.e. the engine cache key fix is working).
- **Blog Generator:** generate a post end-to-end, confirm live status updates through
  planning/writing/assembly, confirm it appears in "Past Posts" and reopens correctly,
  and confirm a forced failure path surfaces `st.error` instead of crashing.

## Out of scope

- Any changes to `rag.py`, `tools.py`, `mcp_client.py`, `model_providers.py`,
  `config.py`, or `logger.py` beyond what's already committed.
- Introducing an automated test suite.
- Changing the visual theme/CSS content itself (only its location moves).
- Concurrency limiting or further rate-limit hardening for the blog graph — inherited
  as-is from the already-fixed notebook version.
