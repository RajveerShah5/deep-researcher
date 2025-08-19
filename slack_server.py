import os
import asyncio
from fastapi import FastAPI, Request
from slack_bolt.async_app import AsyncApp
from slack_bolt.adapter.fastapi.async_handler import AsyncSlackRequestHandler
from slack_sdk.web.async_client import AsyncWebClient
from dotenv import load_dotenv
from src.ollama_deep_researcher.query_batch_runner import run_batch_query  # Import our backend

# At the top, after FastAPI app creation
main_loop = asyncio.get_event_loop()
load_dotenv()

# ---------- Slack + FastAPI setup ----------
slack_app = AsyncApp(
    token=os.environ["SLACK_BOT_TOKEN"],
    signing_secret=os.environ["SLACK_SIGNING_SECRET"]
)
handler = AsyncSlackRequestHandler(slack_app)
api = FastAPI()

# Map to track which Slack channel/user to send results to
query_channel_map = {}

def slack_callback_factory(client: AsyncWebClient, channel_id: str, user_id: str):
    """
    Returns a callback function to send subquery results to Slack
    """
    def callback(query_id, subquery, result):
        # Schedule the coroutine in the main loop
        asyncio.run_coroutine_threadsafe(
            client.chat_postMessage(
                channel=channel_id,
                text=f"🔹 Subquery result for <@{user_id}>:\n*{subquery}*\n{result}"
            ),
            main_loop  # Use captured loop
        )
    return callback

# ---------- Slack event handlers ----------
@slack_app.event("app_mention")
async def handle_mention(body, client):
    event = body.get("event", {})
    user_query = event.get("text", "").split(">")[-1].strip()
    channel_id = event.get("channel")
    user_id = event.get("user")

    callback = slack_callback_factory(client, channel_id, user_id)
    # Run backend in separate thread
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, lambda: run_batch_query(user_query, callback))

@slack_app.event("message")
async def handle_dm(body, client):
    event = body.get("event", {})
    if event.get("channel_type") == "im" and not event.get("bot_id"):
        user_query = event.get("text", "").strip()
        channel_id = event.get("channel")
        user_id = event.get("user")

        callback = slack_callback_factory(client, channel_id, user_id)
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, lambda: run_batch_query(user_query, callback))

# ---------- FastAPI route for Slack events ----------
@api.post("/slack/events")
async def slack_events_endpoint(req: Request):
    return await handler.handle(req)

# Health check
@api.get("/")
async def root():
    return {"status": "Slack bot running 🚀"}