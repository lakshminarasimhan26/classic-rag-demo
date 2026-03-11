# 🎓 RAG-Powered College Teacher Assistant

A complete Retrieval-Augmented Generation (RAG) solution with two intelligent modes:

| Mode | How it works |
|---|---|
| **Classic RAG** | Single retrieval pass → build context → answer |
| **Agentic RAG** | Plan → Retrieve → Evaluate quality → Re-query if needed → Synthesize |

---

## 📁 Project Structure

```
rag_solution/
├── .env.example        # Environment variable template
├── requirements.txt    # Python dependencies
│
├── crawler.py          # Web crawler → Markdown converter
├── ingestor.py         # Chunker → Embedder → ChromaDB loader
├── retriever.py        # Semantic search against ChromaDB
│
├── agentic_rag.py      # Agentic RAG engine (Plan/Retrieve/Evaluate/Requery loop)
├── chat_app.py         # Unified chat app — accepts --mode classic|agentic
└── pipeline.py         # One-command pipeline (crawl + ingest)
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
# Edit .env and add your OPENAI_API_KEY
```

---

## 🚀 Quick Start

```bash
# Step 1: Crawl a site and load into ChromaDB
python pipeline.py --url https://docs.python.org/3/ --depth 2 --pages 40

# Step 2a: Chat in Classic RAG mode (default)
python chat_app.py

# Step 2b: Chat in Agentic RAG mode
python chat_app.py --mode agentic
```

---

## 🔄 Classic RAG vs Agentic RAG

### Classic RAG  (`--mode classic`)
```
Student Question
      │
      ▼
  Retriever  →  top-K chunks from ChromaDB
      │
      ▼
  Augmented Prompt  (System + Context + Question)
      │
      ▼
  OpenAI API  →  Streamed Answer
```

Simple, fast, one round-trip. Works great for straightforward questions.

---

### Agentic RAG  (`--mode agentic`)
```
Student Question
      │
  ┌───▼────────────────────────────────────────────┐
  │ Step 1: PLAN                                   │
  │   LLM decomposes question → 1-3 sub-queries    │
  └───────────────────────┬────────────────────────┘
                          │  (for each sub-query)
  ┌───▼────────────────────────────────────────────┐
  │ Step 2: RETRIEVE                               │
  │   Fetch top-K chunks from ChromaDB             │
  └───────────────────────┬────────────────────────┘
                          │
  ┌───▼────────────────────────────────────────────┐
  │ Step 3: EVALUATE                               │
  │   LLM scores context quality (0.0 – 1.0)      │
  │   Reports: score, reasoning, missing_aspects   │
  └───────────────────────┬────────────────────────┘
                          │
               score < 0.7 AND iterations left?
                     ╱           ╲
                   YES             NO
                    │               │
  ┌─────────────────▼──┐     ┌──────▼──────────────────┐
  │ Step 4: RE-QUERY   │     │ Step 5: SYNTHESIZE       │
  │   LLM rewrites     │     │   Professor-style answer │
  │   query to fill    │     │   streamed to terminal   │
  │   the gaps  ───────┘     └─────────────────────────┘
  └────────────────────┘
        (loop back to Step 2, up to 3 iterations)
```

The full reasoning trace is printed live in the terminal so you can see exactly how the agent is thinking.

**Example terminal output (Agentic mode):**
```
▶ Step 1 PLAN  Decomposing question into sub-queries...
   1. Python generator syntax
   2. generator vs iterator performance

▶ Step 2-3 RETRIEVE + EVALUATE  Sub-query 1/2: Python generator syntax
   Iteration       1
   Query           Python generator syntax
   Chunks found    5
   Quality score   0.82 / 1.00  ✅
   Status          ✅ SUFFICIENT
   Reasoning       Context covers yield syntax, next(), and send() clearly.

✅ Sufficient context found (score=0.82, iteration 1)

▶ Step 2-3 RETRIEVE + EVALUATE  Sub-query 2/2: generator vs iterator performance
   Iteration       1
   Quality score   0.41 / 1.00  ⚠
   Status          ⚠ INSUFFICIENT
   Reasoning       Missing memory benchmarks and time complexity comparison.

▶ Step 4 RE-QUERY  Rewriting query to fill gaps: ['memory benchmarks', 'time complexity']
   ↺ New query: Python generator memory efficiency lazy evaluation

   Iteration       2
   Quality score   0.78 / 1.00  ✅
✅ Sufficient context found (score=0.78, iteration 2)

▶ Step 5 SYNTHESIZE  Generating final answer...

Professor Alex:
Great question! Generators are one of Python's most elegant features...
```

---

## 💬 Chat Commands

| Command | Modes | Description |
|---|---|---|
| `/sources` | Both | Show retrieved source documents |
| `/trace` | Agentic only | Show full Plan/Evaluate reasoning trace |
| `/reset` | Both | Clear conversation history |
| `/stats` | Both | Show knowledge base statistics |
| `/quit` | Both | Exit |

---

## 🏃 All Run Options

```bash
# Classic RAG (default)
python chat_app.py
python chat_app.py --mode classic

# Agentic RAG — with reasoning trace (verbose)
python chat_app.py --mode agentic

# Agentic RAG — silent (no trace, just the final answer)
python chat_app.py --mode agentic --quiet

# Pipeline options
python pipeline.py --url https://example.com --depth 2 --pages 40
python pipeline.py --dir ./markdown_docs
python pipeline.py --url https://example.com --clear   # wipe DB first
```

---

## 🔧 Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | Your OpenAI key |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Chat model for answers |
| `CHROMA_DB_PATH` | `./chroma_db` | ChromaDB persistence path |
| `CHROMA_COLLECTION_NAME` | `rag_documents` | Collection name |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `TOP_K_RESULTS` | `5` | Chunks retrieved per query |

---

## 📦 Agentic RAG Tuning

These are constructor arguments on `AgenticRAGEngine`:

| Parameter | Default | Description |
|---|---|---|
| `max_iterations` | `3` | Max retrieve-evaluate retries per sub-query |
| `sufficiency_threshold` | `0.7` | Score above which context is accepted |
| `top_k` | `5` | Chunks fetched per retrieval round |
| `verbose` | `True` | Print reasoning trace (set False with `--quiet`) |