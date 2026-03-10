"""
retriever.py - Vector DB Retriever
====================================
Queries ChromaDB for semantically relevant chunks given a user question.
Returns ranked results with source metadata.

Compatible with chromadb >= 1.0.0
"""

import os
import logging
from dataclasses import dataclass

import chromadb
from chromadb.utils.embedding_functions.openai_embedding_function import OpenAIEmbeddingFunction
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """A single retrieved chunk with its relevance score and source metadata."""
    text: str
    source_url: str
    source_title: str
    chunk_index: int
    distance: float  # cosine distance (lower = more similar)

    @property
    def relevance_score(self) -> float:
        """Convert cosine distance to a 0-1 similarity score."""
        return round(1 - self.distance, 4)


class Retriever:
    """
    Semantic retriever backed by ChromaDB.

    Usage:
        retriever = Retriever()
        results = retriever.query("What is machine learning?", top_k=5)
    """

    def __init__(
        self,
        chroma_path: str | None = None,
        collection_name: str | None = None,
        openai_api_key: str | None = None,
        embedding_model: str | None = None,
        top_k: int | None = None,
    ):
        self.chroma_path = chroma_path or os.getenv("CHROMA_DB_PATH", "./chroma_db")
        self.collection_name = collection_name or os.getenv("CHROMA_COLLECTION_NAME", "rag_documents")
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.embedding_model = embedding_model or os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self.default_top_k = top_k or int(os.getenv("TOP_K_RESULTS", 5))

        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY not set.")

        # ChromaDB 1.x — updated import path for embedding function
        self._chroma_client = chromadb.PersistentClient(path=self.chroma_path)
        self._embedding_fn = OpenAIEmbeddingFunction(
            api_key=self.openai_api_key,
            model_name=self.embedding_model,
        )
        self.collection = self._chroma_client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        logger.debug(f"Retriever connected to collection '{self.collection_name}' ({self.collection.count()} chunks)")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def query(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """
        Retrieve the top-k most relevant chunks for a question.
        """
        k = top_k or self.default_top_k

        if self.collection.count() == 0:
            logger.warning("Collection is empty. Run ingest first.")
            return []

        results = self.collection.query(
            query_texts=[question],
            n_results=min(k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        chunks: list[RetrievedChunk] = []
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        for doc, meta, dist in zip(docs, metas, distances):
            chunks.append(
                RetrievedChunk(
                    text=doc,
                    source_url=meta.get("source_url", ""),
                    source_title=meta.get("source_title", ""),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    distance=float(dist),
                )
            )

        chunks.sort(key=lambda c: c.distance)
        return chunks

    def build_context_string(self, chunks: list[RetrievedChunk], max_chars: int = 6000) -> str:
        """Combine retrieved chunks into a single context string for the LLM."""
        parts = []
        total = 0
        for i, chunk in enumerate(chunks, 1):
            section = (
                f"--- Source {i}: {chunk.source_title} ---\n"
                f"URL: {chunk.source_url}\n"
                f"Relevance: {chunk.relevance_score:.2%}\n\n"
                f"{chunk.text}\n"
            )
            if total + len(section) > max_chars:
                break
            parts.append(section)
            total += len(section)

        return "\n".join(parts)

    def collection_stats(self) -> dict:
        return {
            "collection": self.collection_name,
            "total_chunks": self.collection.count(),
        }


# ------------------------------------------------------------------
# CLI helper
# ------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "What is this website about?"
    retriever = Retriever()
    print(f"\n🔍 Query: {query}\n")
    results = retriever.query(query, top_k=3)
    for r in results:
        print(f"[{r.relevance_score:.2%}] {r.source_title}")
        print(f"  {r.text[:200]}...")
        print()