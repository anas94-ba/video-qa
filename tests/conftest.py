"""Run the whole suite offline: demo mode, no rate limits and no real Gemini key."""
import os

os.environ["DEMO_MODE"] = "1"
os.environ["GEMINI_API_KEY"] = ""
os.environ["RATE_LIMIT_INDEX_PER_HOUR"] = "0"
os.environ["RATE_LIMIT_ASK_PER_MINUTE"] = "0"
