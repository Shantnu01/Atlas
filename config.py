import os
from dotenv import load_dotenv
from google import genai
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

gemini_client = genai.Client(api_key=GOOGLE_API_KEY) if GOOGLE_API_KEY else None

primary = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    temperature=0,
    max_retries=0,
    timeout=30,
)

gemini_vision = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    temperature=0,
    max_retries=0,
    timeout=30,
)

mistral_fallback = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0,
    max_tokens=1024,
    max_retries=0,
    timeout=30,
)

ollama_llm = ChatOpenAI(
    model="qwen2.5:7b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0,
    max_tokens=1024,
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
    return gemini_vision.with_fallbacks([primary])
