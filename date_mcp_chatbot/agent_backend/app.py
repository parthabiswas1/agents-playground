import os
import json
from datetime import datetime
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from dotenv import load_dotenv

from agents import Agent, Runner
from agents.mcp import MCPServerStreamableHttp

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set")

MODEL = os.getenv("MODEL", "gpt-4o-mini")
MCP_URL = os.getenv("MCP_URL", "http://localhost:8000/mcp")

BASE_INSTRUCTIONS = (
    "You can get the date via the MCP tool and answer date questions. "
    "Always call the MCP tool get_date first to fetch 'today'. "
    "If the user has given a timezone, pass it to get_date to convert from UTC. "
    "For 'tomorrow', 'yesterday', or 'N days from now', compute the correct date "
    "based on the MCP tool result. "
    "Do not output the timezone unless the user explicitly asks for it. "
    "Format responses as: 'The current date is Month DD, YYYY.' or similar without bold, quotes, or extra symbols. "
    "If the question is not about dates, reply: 'I have been programmed to answer date related questions only'."
)

app = FastAPI()

# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

def make_agent(user_tz="UTC"):
    mcp = MCPServerStreamableHttp(
        params={"url": MCP_URL},
        client_session_timeout_seconds=30,
    )
    return Agent(
        name="date_manager",
        instructions=BASE_INSTRUCTIONS + f" Assume timezone: {user_tz}.",
        model=MODEL,
        mcp_servers=[mcp],
    )

def clean_text(text: str) -> str:
    """Remove MCP JSON output and fix spacing."""
    # Remove JSON timezone blocks unless explicitly asked
    try:
        parsed = json.loads(text.strip())
        if isinstance(parsed, dict) and "timezone" in parsed:
            return ""
    except Exception:
        pass
    # Normalize spaces
    return " ".join(text.split())

@app.get("/healthz")
async def health():
    return {"ok": True, "time": datetime.utcnow().isoformat() + "Z"}

@app.post("/ask")
async def ask_json(req: Request):
    body = await req.json()
    message = body.get("message", "")
    user_tz = body.get("timezone") or "UTC"
    agent = make_agent(user_tz)
    result = await Runner.run(agent, message)
    return JSONResponse({"output": clean_text(result.final_output)})

@app.post("/ask_stream")
async def ask_stream(req: Request):
    body = await req.json()
    message = body.get("message", "")
    user_tz = body.get("timezone") or "UTC"
    asked_tz = "timezone" in message.lower()

    async def gen():
        buffer = []
        async with MCPServerStreamableHttp(
            params={"url": MCP_URL},
            client_session_timeout_seconds=30,
        ) as mcp:
            agent = Agent(
                name="date_manager",
                instructions=BASE_INSTRUCTIONS + f" Assume timezone: {user_tz}.",
                model=MODEL,
                mcp_servers=[mcp],
            )
            streamed = Runner.run_streamed(agent, message)
            async for event in streamed.stream_events():
                if event.type == "raw_response_event":
                    delta = getattr(event.data, "delta", "")
                    if not delta.strip():
                        continue
                    # Only output timezone JSON if explicitly asked
                    try:
                        parsed = json.loads(delta.strip())
                        if isinstance(parsed, dict) and "timezone" in parsed:
                            if asked_tz:
                                yield f"Your timezone is {parsed['timezone']}."
                            continue
                    except Exception:
                        pass
                    buffer.append(delta)
        # Clean and yield once at end
        final_text = clean_text("".join(buffer))
        if final_text:
            yield final_text

    return StreamingResponse(gen(), media_type="text/plain")


