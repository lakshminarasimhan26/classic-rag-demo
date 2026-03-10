"""
ingestor.py - Chunker & Vector DB Loader
=========================================
Takes CrawledPage objects (or .md files from disk), chunks them using
LangChain's RecursiveCharacterTextSplitter, embeds via OpenAI, and
stores in ChromaDB.

Compatible with chromadb >= 1.0.0
"""

import os
import logging
from pathlib import Path
from dataclasses import dataclass

import chromadb
from chromadb.utils.embedding_functions.openai_embedding_function import OpenAIEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A single text chunk ready for embedding."""
    chunk_id: str
    text: str
    source_url: str
    source_title: str
    chunk_index: int


class Ingestor:
    """
    Chunks Markdown documents and loads them into ChromaDB.

    Usage:
        ingestor = Ingestor()
        ingestor.ingest_pages(crawled_pages)             # from crawler output
        ingestor.ingest_markdown_dir("./markdown_docs")  # from disk
    """

    def __init__(
        self,
        chroma_path: str | None = None,
        collection_name: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        openai_api_key: str | None = None,
        embedding_model: str | None = None,
    ):
        self.chroma_path = chroma_path or os.getenv("CHROMA_DB_PATH", "./chroma_db")
        self.collection_name = collection_name or os.getenv("CHROMA_COLLECTION_NAME", "rag_documents")
        self.chunk_size = chunk_size or int(os.getenv("CHUNK_SIZE", 1000))
        self.chunk_overlap = chunk_overlap or int(os.getenv("CHUNK_OVERLAP", 200))
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.embedding_model = embedding_model or os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY not set. Add it to your .env file.")

        # Text splitter
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        # ChromaDB 1.x — PersistentClient + OpenAI embedding function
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
        logger.info(f"ChromaDB ready at '{self.chroma_path}' | collection='{self.collection_name}'")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ingest_pages(self, pages: list) -> int:
        """
        Ingest a list of CrawledPage objects.
        Returns total number of chunks stored.
        """
        all_chunks: list[Chunk] = []
        for page in pages:
            chunks = self._chunk_page(
                text=page.markdown,
                source_url=page.url,
                source_title=page.title,
            )
            all_chunks.extend(chunks)
            logger.info(f"  {page.title[:60]!r} → {len(chunks)} chunks")

        return self._store_chunks(all_chunks)

    def ingest_markdown_dir(self, directory: str) -> int:
        """
        Ingest all .md files from a directory.
        Returns total number of chunks stored.
        """
        md_files = list(Path(directory).glob("**/*.md"))
        if not md_files:
            logger.warning(f"No .md files found in {directory}")
            return 0

        logger.info(f"Found {len(md_files)} markdown files in '{directory}'")
        all_chunks: list[Chunk] = []

        for filepath in md_files:
            text = filepath.read_text(encoding="utf-8")
            source_url, title = self._extract_md_metadata(text, str(filepath))
            chunks = self._chunk_page(text=text, source_url=source_url, source_title=title)
            all_chunks.extend(chunks)
            logger.info(f"  {filepath.name} → {len(chunks)} chunks")

        return self._store_chunks(all_chunks)

    def get_collection_stats(self) -> dict:
        """Return basic stats about the collection."""
        count = self.collection.count()
        return {
            "collection_name": self.collection_name,
            "total_chunks": count,
            "chroma_path": self.chroma_path,
            "embedding_model": self.embedding_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }

    def clear_collection(self) -> None:
        """Delete and recreate the collection (use with caution)."""
        self._chroma_client.delete_collection(self.collection_name)
        self.collection = self._chroma_client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"Collection '{self.collection_name}' cleared.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _chunk_page(self, text: str, source_url: str, source_title: str) -> list[Chunk]:
        """Split text into overlapping chunks."""
        raw_chunks = self.splitter.split_text(text)
        return [
            Chunk(
                chunk_id=f"{source_url}__chunk_{i}",
                text=chunk,
                source_url=source_url,
                source_title=source_title,
                chunk_index=i,
            )
            for i, chunk in enumerate(raw_chunks)
            if chunk.strip()
        ]

    def _store_chunks(self, chunks: list[Chunk]) -> int:
        """Upsert chunks into ChromaDB in batches."""
        if not chunks:
            logger.warning("No chunks to store.")
            return 0

        BATCH = 100
        total = 0
        for i in range(0, len(chunks), BATCH):
            batch = chunks[i : i + BATCH]
            self.collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[
                    {
                        "source_url": c.source_url,
                        "source_title": c.source_title,
                        "chunk_index": c.chunk_index,
                    }
                    for c in batch
                ],
            )
            total += len(batch)
            logger.info(f"  Stored batch {i//BATCH + 1}: {len(batch)} chunks (total so far: {total})")

        logger.info(f"✅ Ingestion complete. {total} chunks stored in ChromaDB.")
        return total

    @staticmethod
    def _extract_md_metadata(text: str, fallback: str) -> tuple[str, str]:
        """Parse URL and title from markdown header produced by the crawler."""
        source_url = fallback
        title = Path(fallback).stem

        for line in text.splitlines()[:10]:
            if line.startswith("# "):
                title = line[2:].strip()
            if line.startswith("**Source:**"):
                source_url = line.replace("**Source:**", "").strip()
        return source_url, title


# ------------------------------------------------------------------
# CLI helper
# ------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    directory = sys.argv[1] if len(sys.argv) > 1 else "./markdown_docs"
    ingestor = Ingestor()
    total = ingestor.ingest_markdown_dir(directory)
    stats = ingestor.get_collection_stats()
    print(f"\n✅ Ingested {total} chunks.")
    print(f"   Collection: {stats['collection_name']}")
    print(f"   Total chunks in DB: {stats['total_chunks']}")