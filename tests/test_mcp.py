import asyncio
import sys
from pathlib import Path
from agents.mcp import MCPServerStdio

PROJECT = Path(__file__).parent.parent

params = {
    "command": sys.executable,
    "args": ["-m", "mcp_server.knowledge_server"],
    "cwd": str(PROJECT),
}


async def main():
    async with MCPServerStdio(params=params, client_session_timeout_seconds=60) as server:
        tools = await server.list_tools()
        print([t.name for t in tools])
        result = await server.call_tool(
            "search_knowledge_base", {"question": "What certifications does he have?"}
        )
        print(result)


asyncio.run(main())