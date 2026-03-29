from datetime import datetime
import asyncio
from mcp.server.fastmcp import FastMCP  # correct import

mcp = FastMCP("date_server")

@mcp.tool()  # correct decorator
def get_date() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"

if __name__ == "__main__":
    mcp.run(transport="stdio")  # correct launch
