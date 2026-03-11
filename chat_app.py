"""
chat_app.py - RAG-Powered College Teacher Chat Application
===========================================================
Supports two modes controlled by the --mode flag:

  Classic RAG  (default):
      python chat_app.py --mode classic
      • Single retrieval pass → build context → answer

  Agentic RAG:
      python chat_app.py --mode agentic
      • Plan → Retrieve → Evaluate quality → Re-query if needed → Synthesize
      • Full reasoning trace printed to the terminal

Chat commands (both modes):
  /sources  — Show source chunks from last answer
  /trace    — (Agentic only) Show full reasoning trace
  /reset    — Clear conversation history
  /stats    — Show knowledge base statistics
  /quit     — Exit
"""

import argparse
import os
import sys
import logging

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from dotenv import load_dotenv

from retriever import Retriever, RetrievedChunk

load_dotenv()
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

console = Console()

# ──────────────────────────────────────────────────────────────────────────────
# System prompt (Classic RAG)
# ──────────────────────────────────────────────────────────────────────────────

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

# ──────────────────────────────────────────────────────────────────────────────
# Conversation history (shared by both modes)
# ──────────────────────────────────────────────────────────────────────────────

class ConversationHistory:
    """Sliding-window conversation history."""

    def __init__(self, max_turns: int = 10):
        self.messages: list[dict] = []
        self.max_turns = max_turns

    def add_user(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})
        self._trim()

    def add_assistant(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})

    def _trim(self) -> None:
        cap = self.max_turns * 2
        if len(self.messages) > cap:
            self.messages = self.messages[-cap:]

    def get_messages(self) -> list[dict]:
        return list(self.messages)

    def clear(self) -> None:
        self.messages.clear()


# ──────────────────────────────────────────────────────────────────────────────
# Classic RAG engine
# ──────────────────────────────────────────────────────────────────────────────

class ClassicRAGEngine:
    """Single-pass retrieval → answer."""

    def __init__(
        self,
        openai_api_key:    str | None = None,
        model:             str | None = None,
        top_k:             int        = 5,
        max_context_chars: int        = 6000,
        stream:            bool       = True,
    ):
        from openai import OpenAI

        self.api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not set.")

        self.model             = model or os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        self.top_k             = top_k
        self.max_context_chars = max_context_chars
        self.stream            = stream

        self.client    = OpenAI(api_key=self.api_key)
        self.retriever = Retriever()
        self.history   = ConversationHistory()

    def chat(self, user_message: str) -> tuple[str, list[RetrievedChunk]]:
        chunks      = self.retriever.query(user_message, top_k=self.top_k)
        context_str = self.retriever.build_context_string(chunks, max_chars=self.max_context_chars)
        augmented   = self._build_augmented_message(user_message, context_str)

        self.history.add_user(augmented)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self.history.get_messages()

        reply = self._stream_response(messages) if self.stream else self._blocking_response(messages)
        self.history.add_assistant(reply)
        return reply, chunks

    def reset(self) -> None:
        self.history.clear()

    @staticmethod
    def _build_augmented_message(question: str, context: str) -> str:
        if context.strip():
            return (
                f"## Relevant Context from Course Materials\n\n{context}\n\n"
                f"---\n\n## Student Question\n\n{question}"
            )
        return question

    def _stream_response(self, messages: list[dict]) -> str:
        stream = self.client.chat.completions.create(
            model=self.model, messages=messages,
            stream=True, temperature=0.7, max_tokens=1500,
        )
        collected = []
        console.print("\n[bold green]Professor Alex:[/bold green]")
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                collected.append(delta.content)
                print(delta.content, end="", flush=True)
        print()
        return "".join(collected)

    def _blocking_response(self, messages: list[dict]) -> str:
        r = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0.7, max_tokens=1500,
        )
        return r.choices[0].message.content


# ──────────────────────────────────────────────────────────────────────────────
# Display helpers
# ──────────────────────────────────────────────────────────────────────────────

def print_welcome(mode: str) -> None:
    mode_label = (
        "[bold cyan]Classic RAG[/bold cyan]"
        if mode == "classic"
        else "[bold magenta]Agentic RAG[/bold magenta]"
    )
    mode_desc = (
        "Single-pass retrieval → answer"
        if mode == "classic"
        else "Plan → Retrieve → Evaluate → Re-query → Synthesize"
    )
    trace_line = "  [cyan]/trace[/cyan]    — Show last agentic reasoning trace\n" if mode == "agentic" else ""

    console.print(
        Panel.fit(
            f"[bold blue]🎓 RAG-Powered College Teacher Assistant[/bold blue]\n"
            f"Mode: {mode_label}  [dim]({mode_desc})[/dim]\n\n"
            f"[yellow]Commands:[/yellow]\n"
            f"  [cyan]/sources[/cyan]  — Show sources from last answer\n"
            f"{trace_line}"
            f"  [cyan]/reset[/cyan]    — Clear conversation history\n"
            f"  [cyan]/stats[/cyan]    — Show knowledge base stats\n"
            f"  [cyan]/quit[/cyan]     — Exit",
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


def print_agentic_trace(trace) -> None:
    """Pretty-print an AgenticTrace object."""
    console.print(Rule("[bold magenta]Agentic Reasoning Trace[/bold magenta]"))
    console.print(f"[bold]Question:[/bold] {trace.original_question}")
    console.print(f"[bold]Sub-queries:[/bold] {', '.join(trace.sub_queries)}")
    console.print(f"[bold]Total iterations:[/bold] {trace.total_iterations}\n")

    for i, attempt in enumerate(trace.attempts, 1):
        score_color = "green" if attempt.score >= 0.7 else "yellow" if attempt.score >= 0.4 else "red"
        t = Table(show_header=False, box=None, padding=(0, 2))
        t.add_column(style="dim", width=16)
        t.add_column()
        t.add_row("Attempt",      str(i))
        t.add_row("Query",        attempt.query)
        t.add_row("Chunks",       str(len(attempt.chunks)))
        t.add_row("Score",        f"[{score_color}]{attempt.score:.2f}[/{score_color}]")
        t.add_row("Sufficient",   f"[{score_color}]{attempt.sufficient}[/{score_color}]")
        t.add_row("Reasoning",    f"[dim]{attempt.reasoning}[/dim]")
        console.print(t)
        console.print()


# ──────────────────────────────────────────────────────────────────────────────
# Main chat loop
# ──────────────────────────────────────────────────────────────────────────────

def run_chat(mode: str = "classic", verbose: bool = True) -> None:
    print_welcome(mode)

    # Initialise the appropriate engine
    if mode == "classic":
        try:
            engine = ClassicRAGEngine()
        except ValueError as e:
            console.print(f"[bold red]❌ {e}[/bold red]")
            sys.exit(1)
        stats = engine.retriever.collection_stats()
    else:
        from agentic_rag import AgenticRAGEngine
        try:
            engine = AgenticRAGEngine(verbose=verbose)
        except ValueError as e:
            console.print(f"[bold red]❌ {e}[/bold red]")
            sys.exit(1)
        stats = engine.retriever.collection_stats()

    console.print(
        f"[dim]📚 Knowledge base: [bold]{stats['total_chunks']}[/bold] chunks "
        f"in collection '[italic]{stats['collection']}[/italic]'[/dim]\n"
    )

    last_chunks: list[RetrievedChunk] = []
    last_trace = None

    while True:
        try:
            user_input = console.input("[bold yellow]You:[/bold yellow] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye! Keep studying! 📖[/dim]")
            break

        if not user_input:
            continue

        cmd = user_input.lower()

        if cmd in ("/quit", "/exit", "quit", "exit"):
            console.print("[dim]Goodbye! Keep studying! 📖[/dim]")
            break

        if cmd == "/sources":
            print_sources(last_chunks)
            continue

        if cmd == "/trace":
            if mode != "agentic":
                console.print("[dim]/trace is only available in agentic mode.[/dim]")
            elif last_trace is None:
                console.print("[dim]No trace yet — ask a question first.[/dim]")
            else:
                print_agentic_trace(last_trace)
            continue

        if cmd == "/reset":
            if mode == "classic":
                engine.reset()
            console.print("[green]✅ Conversation history cleared.[/green]\n")
            continue

        if cmd == "/stats":
            s = engine.retriever.collection_stats()
            console.print(f"[dim]Collection: {s['collection']} | Chunks: {s['total_chunks']}[/dim]\n")
            continue

        # ── Regular question ──────────────────────────────────────────────
        console.print(Rule(style="dim"))

        try:
            if mode == "classic":
                _, last_chunks = engine.chat(user_input)
                console.print(
                    f"\n[dim]💡 Tip: type [cyan]/sources[/cyan] to see "
                    f"the {len(last_chunks)} source(s) used.[/dim]\n"
                )

            else:   # agentic
                trace      = engine.chat(user_input)
                last_trace = trace
                last_chunks = [
                    chunk
                    for attempt in trace.attempts
                    for chunk in attempt.chunks
                ]
                console.print(
                    f"\n[dim]💡 Tip: type [cyan]/trace[/cyan] for the full reasoning trace "
                    f"or [cyan]/sources[/cyan] for source documents.[/dim]\n"
                )

        except Exception as e:
            console.print(f"[bold red]Error:[/bold red] {e}")
            logger.exception(e)
            continue


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG-Powered College Teacher Chat",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python chat_app.py                      # Classic RAG (default)
  python chat_app.py --mode classic       # Classic RAG (explicit)
  python chat_app.py --mode agentic       # Agentic RAG with reasoning trace
  python chat_app.py --mode agentic --quiet  # Agentic RAG, no trace output
        """,
    )
    parser.add_argument(
        "--mode",
        choices=["classic", "agentic"],
        default="classic",
        help="RAG mode: 'classic' (single-pass) or 'agentic' (plan-retrieve-evaluate loop). Default: classic",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="(Agentic mode only) Suppress the step-by-step reasoning trace",
    )
    args = parser.parse_args()

    run_chat(mode=args.mode, verbose=not args.quiet)


if __name__ == "__main__":
    main()