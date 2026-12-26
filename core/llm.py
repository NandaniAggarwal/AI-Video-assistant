import os
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI

# Shared by every call, to stay under the per-minute limit
_limiter = InMemoryRateLimiter(requests_per_second=0.15)

def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        rate_limiter=_limiter,
        max_retries=3,
    )