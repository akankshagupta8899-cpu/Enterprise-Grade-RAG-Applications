
import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()


class Settings:
    # --- GEMINI EMBEDDINGS ---
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    # --- VECTOR DB (QDRANT) ---
    QDRANT_URL = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_COLLECTION = "enterprise_rag"

    # --- LLM ENGINE (GROQ) ---
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = os.getenv(
        "GROQ_MODEL",
        "qwen/qwen3.8-27b"
    )

    # Fallback Groq account and model
    GROQ_FALLBACK_API_KEY = os.getenv("GROQ_FALLBACK_API_KEY")
    GROQ_FALLBACK_MODEL = os.getenv(
        "GROQ_FALLBACK_MODEL",
        "openai/gpt-oss-20b"
    )

    # Judge Groq
    JUDGE_GROQ = os.getenv("JUDGE_GROQ")

    # --- SECURITY CLASSIFIER ---
    GROQ_SECURITY_MODEL = os.getenv(
        "GROQ_SECURITY_MODEL",
        "openai/gpt-oss-safeguard-20b"
    )

    # --- OBSERVABILITY (LANGSMITH) ---
    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "true")
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_PROJECT = os.getenv(
        "LANGSMITH_PROJECT",
        "rag_scale_test"
    )
    LANGSMITH_ENDPOINT = os.getenv(
        "LANGSMITH_ENDPOINT",
        "https://api.smith.langchain.com"
    )


settings = Settings()


# --- LANGSMITH ENVIRONMENT CONFIGURATION ---
# Current environment variable names
os.environ["LANGSMITH_TRACING"] = settings.LANGSMITH_TRACING
os.environ["LANGSMITH_API_KEY"] = settings.LANGSMITH_API_KEY or ""
os.environ["LANGSMITH_PROJECT"] = settings.LANGSMITH_PROJECT
os.environ["LANGSMITH_ENDPOINT"] = settings.LANGSMITH_ENDPOINT

# Legacy LangChain compatibility
os.environ["LANGCHAIN_TRACING_V2"] = settings.LANGSMITH_TRACING
os.environ["LANGCHAIN_API_KEY"] = settings.LANGSMITH_API_KEY or ""
os.environ["LANGCHAIN_PROJECT"] = settings.LANGSMITH_PROJECT
os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGSMITH_ENDPOINT
