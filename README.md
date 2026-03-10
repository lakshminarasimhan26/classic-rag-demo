# 🎓 RAG-Powered College Teacher Assistant

A complete Retrieval-Augmented Generation (RAG) solution that:
1. **Crawls a website** and converts pages to Markdown
2. **Chunks & embeds** documents into ChromaDB (vector store)
3. **Runs an interactive chat** where an AI professor answers student questions using the crawled content

---

## 📁 Project Structure

```
classic-rag/
├── .env.example       # Environment variable template
├── requirements.txt   # Python dependencies
│
├── crawler.py         # Web crawler → Markdown converter
├── ingestor.py        # Chunker → Embedder → ChromaDB loader
├── retriever.py       # Semantic search against ChromaDB
├── chat_app.py        # Interactive RAG chat (college teacher persona)
└── pipeline.py        # One-command pipeline (crawl + ingest)
```

---

## ⚙️ Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
```
Edit `.env` and add your **OpenAI API key**:
```
OPENAI_API_KEY=sk-...your-key...
```

---

## 🚀 Quick Start

### Option A — Full pipeline (crawl + ingest + chat)

```bash
# Step 1: Crawl a site and load into the vector DB
python pipeline.py --url https://docs.python.org/3/ --depth 2 --pages 40

# Step 2: Start chatting
python chat_app.py
```

### Option B — Ingest existing Markdown files

```bash
# If you already have .md files in a folder:
python pipeline.py --dir ./my_markdown_docs

# Then chat
python chat_app.py
```

### Option C — Run each module individually

```bash
# Crawl only
python crawler.py https://example.com

# Ingest only (from markdown directory)
python ingestor.py ./markdown_docs

# Query/test retrieval
python retriever.py "What is a decorator in Python?"

# Chat
python chat_app.py
```

---

## 💬 Chat Commands

| Command      | Description                            |
|-------------|----------------------------------------|
| `/sources`  | Show the retrieved source chunks       |
| `/reset`    | Clear conversation history             |
| `/stats`    | Show knowledge base statistics         |
| `/quit`     | Exit the application                   |

---

## 🏗️ Architecture

```
User Question
     │
     ▼
┌──────────────┐
│   Retriever  │ → Embeds question → Queries ChromaDB → Returns top-K chunks
└──────────────┘
     │
     ▼  (relevant context)
┌──────────────────────────────────────┐
│         Augmented Prompt             │
│  [System: College Professor Persona] │
│  [Context: Retrieved Chunks]         │
│  [History: Previous turns]           │
│  [User: Student Question]            │
└──────────────────────────────────────┘
     │
     ▼
┌─────────────┐
│  OpenAI API │ → Streams response
└─────────────┘
     │
     ▼
Professor Alex's Answer
```

---

## 🔧 Configuration

All settings can be tuned in `.env`:

| Variable                  | Default                    | Description                         |
|--------------------------|----------------------------|-------------------------------------|
| `OPENAI_API_KEY`          | *(required)*               | Your OpenAI key                     |
| `OPENAI_EMBEDDING_MODEL`  | `text-embedding-3-small`   | Embedding model for ChromaDB        |
| `OPENAI_CHAT_MODEL`       | `gpt-4o-mini`              | Chat model for answers              |
| `CHROMA_DB_PATH`          | `./chroma_db`              | Where ChromaDB persists data        |
| `CHROMA_COLLECTION_NAME`  | `rag_documents`            | ChromaDB collection name            |
| `CHUNK_SIZE`              | `1000`                     | Characters per chunk                |
| `CHUNK_OVERLAP`           | `200`                      | Overlap between consecutive chunks  |
| `TOP_K_RESULTS`           | `5`                        | Documents retrieved per query       |
| `CRAWLER_MAX_DEPTH`       | `2`                        | How deep the crawler goes           |
| `CRAWLER_MAX_PAGES`       | `50`                       | Max pages to crawl                  |
| `CRAWLER_DELAY_SECONDS`   | `1`                        | Polite delay between requests       |

---

## 📦 Module Reference

### `crawler.py` — `WebCrawler`
```python
from crawler import WebCrawler

crawler = WebCrawler(
    base_url="https://example.com",
    max_depth=2,
    max_pages=30,
    delay=1.0,
    output_dir="./markdown_docs",
)
pages = crawler.crawl()  # returns List[CrawledPage]
```

### `ingestor.py` — `Ingestor`
```python
from ingestor import Ingestor

ingestor = Ingestor()
ingestor.ingest_pages(pages)           # from crawler
ingestor.ingest_markdown_dir("./docs") # from disk
print(ingestor.get_collection_stats())
```

### `retriever.py` — `Retriever`
```python
from retriever import Retriever

retriever = Retriever()
chunks = retriever.query("What is a Python generator?", top_k=5)
context = retriever.build_context_string(chunks)
```

### `chat_app.py` — `RAGChatEngine`
```python
from chat_app import RAGChatEngine

engine = RAGChatEngine()
reply, sources = engine.chat("Explain list comprehensions")
print(reply)
```

---

## 📝 Notes

- **ChromaDB** stores embeddings locally (no external service needed).
- The crawler respects `robots.txt` conventions by using a polite delay and staying on the same domain.
- **Streaming** is enabled by default in the chat — responses appear token-by-token.
- Conversation history is maintained across turns (up to 10 turns by default).
- The `--clear` flag on `pipeline.py` will wipe the collection before re-ingesting.
