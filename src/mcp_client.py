import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from src.logger import logger

ALLOWED_GITHUB_TOOLS = {
    "search_repositories",
    "get_file_contents",
    "list_commits",
    "search_code",
    "list_issues",
    "get_me",
}


async def get_github_tools(github_token: str):
    logger.info("Starting GitHub MCP server container and connecting via stdio...")
    client = MultiServerMCPClient({
        "github": {
            "command": "docker",
            "args": [
                "run", "-i", "--rm",
                "-e", "GITHUB_PERSONAL_ACCESS_TOKEN",
                "ghcr.io/github/github-mcp-server"
            ],
            "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": github_token},
            "transport": "stdio"
        }
    })
    all_tools = await client.get_tools()
    filtered = [t for t in all_tools if t.name in ALLOWED_GITHUB_TOOLS]
    logger.info(f"GitHub MCP server exposed {len(all_tools)} tools, using {len(filtered)}: {[t.name for t in filtered]}")
    return filtered

def load_github_tools(github_token: str):
    try:
        return asyncio.run(get_github_tools(github_token))
    except Exception:
        logger.exception("Failed to load GitHub MCP tools")
        raise