"""
chat_app.py - RAG-Powered College Teacher Chat Application
===========================================================
Interactive CLI chat that:
  1. Takes a student's question
  2. Retrieves relevant documents from ChromaDB
  3. Builds a context-aware prompt with a "college professor" persona
  4. Calls OpenAI Chat Completions API
  5. Streams the response back to the terminal

Run:
    python chat_app.py
"""

import os
import sys
import logging
from typing import Generator

from openai import OpenAI
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text
from rich.rule import Rule
from dotenv import load_dotenv

from retriever import Retriever, RetrievedChunk

load_dotenv()
logging.basicConfig(level=logging.WARNING)

console = Console()

# ------------------------------------------------------------------
# System prompt — College Professor Persona
# ------------------------------------------------------------------

SYSTEM_PROMPT = """You are Professor Alex, a warm, encouraging, and knowledgeable college professor 
with expertise across multiple disciplines. Your role is to help students understand concepts clearly 
and deeply.

## Your Teaching Style
- **Socratic approach**: Guide students toward understanding rather than just giving answers.
- **Clear explanations**: Break down complex topics into digestible parts using analogies and examples.
- **Encouraging tone**: Acknowledge good questions and praise intellectual curiosity.
- **Academic rigor**: Provide accurate, well-structured answers with appropriate depth.
- **Cite sources**: When referring to context provided, mention where the information comes from.

## How You Use Context
You will be provided with relevant excerpts from course materials and reference documents.  
- Prioritise information from the provided context when answering.
- If the context does not fully cover the question, supplement with your general knowledge and clearly say so.
- If a question is completely outside the provided materials, say so honestly and offer general guidance.

## Formatting Guidelines
- Use clear headings and bullet points for multi-part answers.
- Keep answers focused and appropriately concise — no padding.
- End complex answers with a brief summary or a follow-up question to check understanding.
"""

# ------------------------------------------------------------------
# Chat message history
# ------------------------------------------------------------------

class ConversationHistory:
    """Maintains sliding-window conversation history."""

    def __init__(self, max_turns: int = 10):
        self.messages: list[dict] = []
        self.max_turns = max_turns

    def add_user(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})
        self._trim()

    def add_assistant(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})

    def _trim(self) -> None:
        # Keep at most max_turns * 2 messages (user + assistant pairs)
        max_messages = self.max_turns * 2
        if len(self.messages) > max_messages:
            self.messages = self.messages[-max_messages:]

    def get_messages(self) -> list[dict]:
        return list(self.messages)

    def clear(self) -> None:
        self.messages.clear()


# ------------------------------------------------------------------
# RAG Chat Engine
# ------------------------------------------------------------------

class RAGChatEngine:
    """
    Orchestrates retrieval + OpenAI chat completion.
    """

    def __init__(
        self,
        openai_api_key: str | None = None,
        model: str | None = None,
        top_k: int = 5,
        max_context_chars: int = 6000,
        stream: bool = True,
    ):
        self.api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not set.")

        self.model = model or os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        self.top_k = top_k
        self.max_context_chars = max_context_chars
        self.stream = stream

        self.client = OpenAI(api_key=self.api_key)
        self.retriever = Retriever()
        self.history = ConversationHistory()

    # ------------------------------------------------------------------
    # Core methods
    # ------------------------------------------------------------------

    def chat(self, user_message: str) -> tuple[str, list[RetrievedChunk]]:
        """
        Process a user message:
          1. Retrieve relevant chunks
          2. Build augmented prompt
          3. Call OpenAI API (streaming or not)
          4. Return (assistant_reply, retrieved_chunks)
        """
        # Step 1: Retrieve
        chunks = self.retriever.query(user_message, top_k=self.top_k)
        context_str = self.retriever.build_context_string(chunks, max_chars=self.max_context_chars)

        # Step 2: Build augmented user message
        augmented_message = self._build_augmented_message(user_message, context_str)

        # Step 3: Add to history and call API
        self.history.add_user(augmented_message)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self.history.get_messages()

        if self.stream:
            reply = self._stream_response(messages)
        else:
            reply = self._blocking_response(messages)

        # Step 4: Save assistant reply
        self.history.add_assistant(reply)
        return reply, chunks

    def reset(self) -> None:
        """Clear conversation history."""
        self.history.clear()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_augmented_message(question: str, context: str) -> str:
        if context.strip():
            return (
                f"## Relevant Context from Course Materials\n\n"
                f"{context}\n\n"
                f"---\n\n"
                f"## Student Question\n\n"
                f"{question}"
            )
        return question

    def _stream_response(self, messages: list[dict]) -> str:
        """Stream the response token by token, printing to console."""
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,
            temperature=0.7,
            max_tokens=1500,
        )
        collected = []
        console.print("\n[bold green]Professor Alex:[/bold green]")
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                text = delta.content
                collected.append(text)
                print(text, end="", flush=True)
        print()  # newline after stream
        return "".join(collected)

    def _blocking_response(self, messages: list[dict]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=1500,
        )
        return response.choices[0].message.content


# ------------------------------------------------------------------
# CLI Chat Interface
# ------------------------------------------------------------------

def print_welcome() -> None:
    console.print(
        Panel.fit(
            "[bold blue]🎓 RAG-Powered College Teacher Assistant[/bold blue]\n"
            "[dim]Ask me anything — I'll search the course materials and answer like your professor.[/dim]\n\n"
            "[yellow]Commands:[/yellow]\n"
            "  [cyan]/sources[/cyan]  — Show sources from last answer\n"
            "  [cyan]/reset[/cyan]    — Clear conversation history\n"
            "  [cyan]/stats[/cyan]    — Show knowledge base stats\n"
            "  [cyan]/quit[/cyan]     — Exit",
            title="Welcome",
            border_style="blue",
        )
    )


def print_sources(chunks: list[RetrievedChunk]) -> None:
    if not chunks:
        console.print("[dim]No sources retrieved for this query.[/dim]")
        return
    console.print(Rule("[bold]Retrieved Sources[/bold]"))
    for i, chunk in enumerate(chunks, 1):
        console.print(
            f"[{i}] [bold]{chunk.source_title}[/bold]  "
            f"[dim](relevance: {chunk.relevance_score:.1%})[/dim]\n"
            f"    [link={chunk.source_url}]{chunk.source_url}[/link]\n"
            f"    [dim]{chunk.text[:150].strip()}...[/dim]\n"
        )


def run_chat() -> None:
    """Main interactive loop."""
    print_welcome()

    try:
        engine = RAGChatEngine()
    except ValueError as e:
        console.print(f"[bold red]❌ Configuration error:[/bold red] {e}")
        console.print("Please set OPENAI_API_KEY in your .env file and ensure ChromaDB is populated.")
        sys.exit(1)

    stats = engine.retriever.collection_stats()
    console.print(
        f"[dim]📚 Knowledge base: [bold]{stats['total_chunks']}[/bold] chunks "
        f"in collection '[italic]{stats['collection']}[/italic]'[/dim]\n"
    )

    last_chunks: list[RetrievedChunk] = []

    while True:
        try:
            user_input = console.input("[bold yellow]You:[/bold yellow] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye! Keep studying! 📖[/dim]")
            break

        if not user_input:
            continue

        # Handle commands
        if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
            console.print("[dim]Goodbye! Keep studying! 📖[/dim]")
            break

        if user_input.lower() == "/sources":
            print_sources(last_chunks)
            continue

        if user_input.lower() == "/reset":
            engine.reset()
            console.print("[green]✅ Conversation history cleared.[/green]\n")
            continue

        if user_input.lower() == "/stats":
            s = engine.retriever.collection_stats()
            console.print(f"[dim]Collection: {s['collection']} | Chunks: {s['total_chunks']}[/dim]\n")
            continue

        # Regular query
        console.print(Rule(style="dim"))
        try:
            _, last_chunks = engine.chat(user_input)
        except Exception as e:
            console.print(f"[bold red]Error:[/bold red] {e}")
            continue

        console.print(
            f"\n[dim]💡 Tip: type [cyan]/sources[/cyan] to see the {len(last_chunks)} source(s) used.[/dim]\n"
        )


if __name__ == "__main__":
    run_chat()
