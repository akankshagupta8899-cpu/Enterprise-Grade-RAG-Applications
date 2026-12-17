import logfire
import time
from qdrant_client import QdrantClient
from qdrant_client.http import models
from app.config import settings
from app.services.retrieval.embeddings import embed_query

# Initialize Qdrant Client
client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
    timeout=60,
    check_compatibility=False
)

def search_enterprise_knowledge(query: str, limit: int = 8):
    """
    Performs semantic search in the enterprise knowledge base.
    """
    try:
        query_vector = embed_query(query)

        response = client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            query=query_vector,
            limit=limit,
            with_payload=True
        )

        results = []

        for res in response.points:
            results.append({
                "content": res.payload.get("text", ""),
                "source": res.payload.get("source", "Unknown"),
                "score": res.score
            })

        return results

    except Exception as e:
        logfire.error(
            "QDRANT SEARCH FAILED",
            error_type=type(e).__name__,
            error=str(e),
            query=query        )
        return []
