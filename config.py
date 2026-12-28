import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

load_dotenv()
primary =ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.7,
        max_retries=2,
        timeout=30
    )

fallback = ChatOpenAI(
    model="z-ai/glm-5.3-20260816:free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY"),
    max_retries=2,
    timeout=30
)
vision_fallback_llm = ChatOpenAI(
    model="nvidia/nemotron-3.5-super-vl:free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY"),
    max_retries=2
)
def get_llm() -> BaseChatModel:
    llm = primary.with_fallbacks([fallback])
    return llm

def get_vision_llm()->BaseChatModel:
    llm = ChatGroq(
        model="qwen/qwen3.8-27b",
        temperature=0,
        timeout=30,
        max_retries=2
    )
    return llm.with_fallbacks([vision_fallback_llm])

