
import logfire

from app.agents.state import AgentState
from app.gateway import get_langchain_llm


def generate_node(state: AgentState):
    """
    Generates conversational or technical RAG responses.

    Uses the direct Groq gateway with automatic primary-to-fallback
    model switching.
    """

    query = state["current_query"]

    # Build conversation history
    history_str = ""

    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    user_msg = (
        state["messages"][-1]["content"]
        if state["messages"]
        else ""
    )

    # Build prompt based on intent
    if query == "CONVERSATIONAL":

        logfire.info(
            "Generating conversational response using memory."
        )

        prompt = f"""
You are a friendly and helpful Enterprise AI Assistant.

Answer the user's latest message using the conversation history below.

CONVERSATION HISTORY:
{history_str}

LATEST MESSAGE:
"{user_msg}"
"""

    else:

        logfire.info(
            "Generating technical RAG response."
        )

        max_context_chars = 25000
        full_context = ""

        for doc in state["documents"]:
            if len(full_context) + len(doc) < max_context_chars:
                full_context += doc + "\n\n"
            else:
                logfire.warning(
                    "Context truncated to fit Groq TPM limits."
                )
                break

        prompt = f"""
You are a Senior Technical Architect.

Answer the question using the technical context provided.
If the answer is not available in the context, clearly say so.

TECHNICAL CONTEXT:
{full_context}

CONVERSATION HISTORY:
{history_str}

USER QUESTION:
"{user_msg}"
"""

    # Generate response through automatic fallback gateway
    with logfire.span("LLM Synthesis"):

        try:
            # Select model according to response type
            feature = (
                "conversation"
                if query == "CONVERSATIONAL"
                else "responder"
            )
            llm = get_langchain_llm(feature=feature)

            response = llm.invoke(prompt)

            content = response.content

            if not isinstance(content, str):
                content = str(content)

            logfire.info(
                "Response successfully generated."
            )

            return {
                "final_answer": content,
                "status": "Response generated.",
                "plan": state["plan"],
                "messages": [
                    {
                        "role": "assistant",
                        "content": content,
                    }
                ],
            }

        except Exception as e:
            logfire.error(
                "LLM Generation failed.",
                error=str(e),
            )
            raise
