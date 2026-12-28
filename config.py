import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

load_dotenv()
primary = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
    max_retries=0,
    timeout=30,
)

fallback = ChatOpenAI(
    model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY"),
    temperature=0,
    max_tokens=1024,
    max_retries=1,
    timeout=30,
)
vision_fallback_llm = fallback
def get_llm() -> BaseChatModel:
    llm = primary.with_fallbacks([fallback])
    return llm

def get_vision_llm()->BaseChatModel:
    return primary.with_fallbacks([vision_fallback_llm])

