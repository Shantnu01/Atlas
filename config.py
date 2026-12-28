import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

load_dotenv()

primary = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0.2,
    max_retries=0,
    timeout=30,
)

mistral_fallback = ChatOpenAI(
    model="mistral-small-latest",
    base_url="https://api.mistral.ai/v1",
    api_key=os.getenv("MISTRAL_API_KEY"),
    temperature=0.2,
    max_retries=0,
    timeout=30,
)

ollama_llm = ChatOpenAI(
    model="qwen2.5:7b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.2,
    max_retries=0,
    timeout=600,
)

ollama_vision = ChatOpenAI(
    model="qwen2.5vl:3b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0,
    max_retries=0,
    timeout=300,
)


def get_llm() -> BaseChatModel:
    return primary.with_fallbacks([mistral_fallback, ollama_llm])


def get_vision_llm() -> BaseChatModel:
    return ollama_vision
