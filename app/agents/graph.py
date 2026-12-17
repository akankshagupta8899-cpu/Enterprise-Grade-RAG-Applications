
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from app.agents.state import AgentState
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.responder import generate_node


# 1. Initialize the State Graph
workflow = StateGraph(AgentState)


# 2. Identity response node
def identity_node(state: AgentState):
    identity_response = (
        "I'm your Enterprise AI Assistant, focused on Kubernetes, "
        "Intel hardware, and enterprise networking. "
        "I can help with technical explanations, troubleshooting, "
        "architecture, and best practices in these areas."
    )

    return {
        "final_answer": identity_response,
        "status": "Identity response returned directly.",
        "plan": state.get("plan", []) + [
            "Response Generation: Skipped"
        ],
        "messages": [
            {"role": "assistant", "content": identity_response}
        ]
    }


# 3. Small-talk response node
def small_talk_node(state: AgentState):
    messages = state.get("messages", [])
    user_message = (
        messages[-1].get("content", "").lower().strip()
        if messages else ""
    )

    # Select a predefined response based on the user's message.
    if any(word in user_message for word in ["thank", "thanks"]):
        response = "You're welcome! Happy to help."

    elif any(word in user_message for word in [
        "bye", "goodbye", "see you", "farewell"
    ]):
        response = "Goodbye! Have a great day. Feel free to return whenever you need help."

    elif any(phrase in user_message for phrase in [
        "how are you", "how's it going", "how are things"
    ]):
        response = (
            "I'm doing well, thank you for asking! "
            "I'm ready to help with your technical questions."
        )

    elif any(phrase in user_message for phrase in [
        "good morning", "good afternoon", "good evening"
    ]):
        response = "Hello! Hope you're having a great day. How can I help you?"

    else:
        response = "Hello! How can I help you today?"

    return {
        "final_answer": response,
        "status": "Small-talk response returned directly.",
        "plan": state.get("plan", []) + [
            "Response Generation: Skipped",
            "Retrieval: Skipped"
        ],
        "messages": [
            {"role": "assistant", "content": response}
        ]
    }


# 4. Refusal node
def refusal_node(state: AgentState):
    refusal = (
        "I'm an Enterprise IT Assistant focused on Kubernetes, "
        "Intel hardware, and enterprise networking. "
        "I can help with questions in those areas."
    )

    return {
        "final_answer": refusal,
        "status": "Request is outside the assistant's permitted scope.",
        "plan": state.get("plan", []) + [
            "Refusal: Returned directly",
            "Retrieval: Skipped"
        ],
        "messages": [
            {"role": "assistant", "content": refusal}
        ]
    }


# 5. Register graph nodes
workflow.add_node("planner", planner_node)
workflow.add_node("identity", identity_node)
workflow.add_node("small_talk", small_talk_node)
workflow.add_node("retriever", retrieve_node)
workflow.add_node("responder", generate_node)
workflow.add_node("refusal", refusal_node)


# 6. Routing logic
def route_planner(state: AgentState):
    query = state.get("current_query", "")

    if query == "IDENTITY":
        return "identity"

    if query == "SMALL_TALK":
        return "small_talk"

    if query == "CONVERSATIONAL":
        return "responder"

    if query == "OUT_OF_SCOPE":
        return "refusal"

    return "retriever"


# 7. Set entry point
workflow.set_entry_point("planner")


# 8. Conditional routing
workflow.add_conditional_edges(
    "planner",
    route_planner,
    {
        "identity": "identity",
        "small_talk": "small_talk",
        "responder": "responder",
        "refusal": "refusal",
        "retriever": "retriever"
    }
)



# 9. Connect nodes
workflow.add_edge("identity", END)
workflow.add_edge("small_talk", END)

def route_after_retrieval(state: AgentState):
    """
    Skip responder when technical context retrieval fails.
    """
    if not state.get("documents"):
        return END

    return "responder"


workflow.add_conditional_edges(
    "retriever",
    route_after_retrieval,
    {
        "responder": "responder",
        END: END
    }
)

workflow.add_edge("responder", END)
workflow.add_edge("refusal", END)



# 10. Preserve conversation memory
checkpointer = MemorySaver()


# 11. Compile graph
rag_agent = workflow.compile(checkpointer=checkpointer)
