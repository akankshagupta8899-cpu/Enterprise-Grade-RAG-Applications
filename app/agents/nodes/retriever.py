import logfire
from app.agents.state import AgentState
from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_documents


def retrieve_node(state: AgentState):
    """
    Performs vector search and semantic reranking for technical queries.
    """
    query = state["current_query"]

    with logfire.span("🔍 Knowledge Retrieval"):
        logfire.info(f"Searching Qdrant for: {query}")

        raw_results = search_enterprise_knowledge(
            query,
            limit=15
        )

        logfire.info(
            f"Retrieved {len(raw_results)} candidates from Vector DB"
        )

        # ZERO-CONTEXT GUARD
        if not raw_results:
            logfire.warning(
                "No documents retrieved from Qdrant. "
                "Skipping LLM synthesis."
            )

            return {
                "documents": [],
                "status": "No technical context could be retrieved. Please try again.",
                "plan": state["plan"] + ["Context Retrieval Failed"]
            }

        doc_contents = [
            doc["content"]
            for doc in raw_results
            if doc.get("content")
        ]

        # Guard against empty document content
        if not doc_contents:
            logfire.warning(
                "Qdrant returned results, but document contents were empty."
            )

            return {
                "documents": [],
                "status": "Retrieved documents contained no usable content.",
                "plan": state["plan"] + ["Context Retrieval Failed"]
            }

        with logfire.span("⚖️ Semantic Reranking"):
            reranked_contents = rerank_documents(
                query,
                doc_contents,
                top_n=5
            )

            logfire.info(
                f"Reranking complete. Kept {len(reranked_contents)} chunks."
            )

        formatted_docs = [
            f"CONTENT: {doc}"
            for doc in reranked_contents
        ]

    return {
        "documents": formatted_docs,
        "status": "Found technical context.",
        "plan": state["plan"] + ["Context Retrieved"]
    }
