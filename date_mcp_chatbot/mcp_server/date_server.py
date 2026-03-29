# mcp_server/date_server.py  (local stdio mode)
import os
from datetime import datetime
from fastmcp import FastMCP
import pytz  # pip install pytz

mcp = FastMCP("date_server")

@mcp.tool()
def get_date(timezone: str = "UTC") -> str:
    """Return current date/time in the given timezone (ISO8601 seconds)."""
    tz = pytz.timezone(timezone)
    now_local = datetime.now(tz)
    return now_local.isoformat(timespec="seconds")

if __name__ == "__main__":
    mcp.run(
        transport="http",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        path="/mcp"
    )
