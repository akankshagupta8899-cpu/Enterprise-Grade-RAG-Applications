
import logfire

from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableLambda

from app.config import settings


# Model allocation according to the LLM's responsibility

MODEL_CONFIG = {
    "planner": {
        "primary": "openai/gpt-oss-20b",
        "fallback": "qwen/qwen3.8-27b",
        "temperature": 0.0,
    },
    "conversation": {
        "primary": "openai/gpt-oss-20b",
        "fallback": "qwen/qwen3.8-27b",
        "temperature": 0.3,
    },
    "responder": {
        "primary": "qwen/qwen3.8-27b",
        "fallback": "openai/gpt-oss-20b",
        "temperature": 0.1,
    },
}



def get_model_config(feature: str) -> dict:
    """
    Return model configuration according to the feature.
    Other features continue using the existing settings.
    """

    return MODEL_CONFIG.get(
        feature,
        {
            "primary": settings.GROQ_MODEL,
            "fallback": settings.GROQ_FALLBACK_MODEL,
            "temperature": 0.1,
        },
    )


def create_primary_llm(model: str, temperature: float) -> ChatGroq:
    return ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model=model,
        temperature=temperature,
        max_retries=2,
    )


def create_fallback_llm(model: str, temperature: float) -> ChatGroq:
    return ChatGroq(
        api_key=settings.GROQ_FALLBACK_API_KEY,
        model=model,
        temperature=temperature,
        max_retries=2,
    )


def get_langchain_llm(feature: str = "rag"):
    """
    Select models according to feature and automatically
    switch to the fallback model if the primary fails.
    """

    model_config = get_model_config(feature)

    primary_model = model_config["primary"]
    fallback_model = model_config["fallback"]
    temperature = model_config["temperature"]

    primary_llm = create_primary_llm(
        primary_model,
        temperature,
    )

    fallback_llm = create_fallback_llm(
        fallback_model,
        temperature,
    )

    def invoke_with_fallback(input_data, config=None):
        try:
            logfire.info(
                f"Using {feature.capitalize()} Primary Model",
                model=primary_model,
                feature=feature,
            )

            return primary_llm.invoke(
                input_data,
                config=config,
            )

        except Exception as primary_error:
            logfire.warning(
                f"{feature.capitalize()} Primary Model Failed. Switching to Fallback.",
                primary_model=primary_model,
                feature=feature,
                error=str(primary_error),
            )

            try:
                logfire.info(
                    f"Using {feature.capitalize()} Fallback Model",
                    model=fallback_model,
                    feature=feature,
                )

                return fallback_llm.invoke(
                    input_data,
                    config=config,
                )

            except Exception as fallback_error:
                logfire.error(
                    f"Both {feature.capitalize()} Models Failed.",
                    primary_model=primary_model,
                    fallback_model=fallback_model,
                    primary_error=str(primary_error),
                    fallback_error=str(fallback_error),
                )

                raise fallback_error from primary_error

    return RunnableLambda(invoke_with_fallback)
