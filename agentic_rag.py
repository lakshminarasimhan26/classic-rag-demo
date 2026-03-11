"""
agentic_rag.py - Agentic RAG Engine
======================================
Implements a multi-step reasoning loop:

  Step 1 — PLAN      : Decompose the question into sub-queries
  Step 2 — RETRIEVE  : Fetch chunks from ChromaDB for each sub-query
  Step 3 — EVALUATE  : Score retrieved chunks for relevance & sufficiency
  Step 4 — RE-QUERY  : If context is insufficient, rewrite & retry (up to N times)
  Step 5 — SYNTHESIZE: Generate the final answer with all gathered context

The entire reasoning trace is visible in the terminal so the student can
see *how* the professor is thinking through the problem.
"""

import os
import json
import logging
from dataclasses import dataclass, field

from openai import OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from dotenv import load_dotenv

from retriever import Retriever, RetrievedChunk

load_dotenv()
logger = logging.getLogger(__name__)
console = Console()

# ──────────────────────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class RetrievalAttempt:
    """One retrieval round: query used, chunks fetched, evaluation result."""
    query:       str
    chunks:      list[RetrievedChunk]
    score:       float          # 0.0 – 1.0  (LLM-judged sufficiency)
    reasoning:   str            # LLM explanation of the score
    sufficient:  bool           # True  → stop re-querying


@dataclass
class AgenticTrace:
    """Full reasoning trace for one user question."""
    original_question:  str
    sub_queries:        list[str]           = field(default_factory=list)
    attempts:           list[RetrievalAttempt] = field(default_factory=list)
    final_context:      str                 = ""
    final_answer:       str                 = ""
    total_iterations:   int                 = 0


# ──────────────────────────────────────────────────────────────────────────────
# Prompts
# ──────────────────────────────────────────────────────────────────────────────

PLANNER_PROMPT = """You are a smart query planner for a college teaching assistant.

Given a student's question, decompose it into 1–3 focused sub-queries that together
cover all the information needed to answer the question well.

Rules:
- If the question is simple, return just 1 sub-query (can be the question itself).
- If the question is multi-part or broad, split into specific sub-queries.
- Each sub-query should be a standalone search phrase (not a full sentence question).
- Prefer noun-phrase style queries (e.g. "Python decorator syntax" not "What is a decorator?").

Respond ONLY with a valid JSON array of strings. No explanation, no markdown fences.
Example: ["Python decorator syntax", "decorator use cases examples"]
"""

EVALUATOR_PROMPT = """You are a strict context quality evaluator for a college teaching assistant.

You will be given:
1. The original student question
2. Retrieved context chunks from a knowledge base

Your job is to evaluate whether the retrieved context is sufficient to answer the question well.

Scoring criteria:
- 0.0–0.3 : Context is mostly irrelevant or missing key information
- 0.4–0.6 : Context partially covers the question but has significant gaps
- 0.7–0.8 : Context covers the main points, minor gaps only
- 0.9–1.0 : Context is complete and directly answers the question

Respond ONLY with valid JSON in this exact format (no markdown, no explanation outside JSON):
{
  "score": 0.85,
  "sufficient": true,
  "reasoning": "The context covers X and Y but lacks Z.",
  "missing_aspects": ["aspect 1", "aspect 2"]
}
"""

REWRITER_PROMPT = """You are a search query rewriter for a college knowledge base.

You will be given:
1. The original question
2. The previous search query that was used
3. What information is still missing

Generate a NEW, different search query that targets the missing information.
The new query must be meaningfully different from the previous one.

Respond ONLY with a single search query string. No JSON, no explanation.
"""

PROFESSOR_SYSTEM_PROMPT = """You are Professor Alex, a warm, encouraging, and knowledgeable college professor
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
# Agentic RAG Engine
# ──────────────────────────────────────────────────────────────────────────────

class AgenticRAGEngine:
    """
    Multi-step agentic RAG:
      Plan → Retrieve → Evaluate → (Re-query if needed) → Synthesize

    Args:
        max_iterations : Max retrieve-evaluate cycles per sub-query (default 3)
        sufficiency_threshold : Minimum score to stop re-querying (default 0.7)
        top_k : Chunks to retrieve per query
        verbose : Print the full reasoning trace to the terminal
    """

    def __init__(
        self,
        openai_api_key:         str | None = None,
        model:                  str | None = None,
        top_k:                  int        = 5,
        max_iterations:         int        = 3,
        sufficiency_threshold:  float      = 0.7,
        max_context_chars:      int        = 8000,
        stream:                 bool       = True,
        verbose:                bool       = True,
    ):
        self.api_key              = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not set.")

        self.model                = model or os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        self.top_k                = top_k
        self.max_iterations       = max_iterations
        self.sufficiency_threshold = sufficiency_threshold
        self.max_context_chars    = max_context_chars
        self.stream               = stream
        self.verbose              = verbose

        self.client    = OpenAI(api_key=self.api_key)
        self.retriever = Retriever()

    # ──────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────

    def chat(self, question: str) -> AgenticTrace:
        """
        Run the full agentic loop for a student question.
        Returns an AgenticTrace with the full reasoning trail.
        """
        trace = AgenticTrace(original_question=question)

        # ── Step 1: Plan ──────────────────────────────────────────────────
        self._print_step("1", "PLAN", "Decomposing question into sub-queries...")
        sub_queries = self._plan(question)
        trace.sub_queries = sub_queries
        if self.verbose:
            for i, sq in enumerate(sub_queries, 1):
                console.print(f"   [cyan]{i}.[/cyan] {sq}")
        console.print()

        # ── Steps 2 & 3: Retrieve + Evaluate (per sub-query) ─────────────
        all_good_chunks: list[RetrievedChunk] = []

        for sq_idx, sub_query in enumerate(sub_queries, 1):
            self._print_step(
                "2-3",
                f"RETRIEVE + EVALUATE",
                f"Sub-query {sq_idx}/{len(sub_queries)}: [italic]{sub_query}[/italic]",
            )
            current_query = sub_query

            for attempt_num in range(1, self.max_iterations + 1):
                # Retrieve
                chunks = self.retriever.query(current_query, top_k=self.top_k)
                context_str = self.retriever.build_context_string(chunks, max_chars=3000)

                # Evaluate
                evaluation = self._evaluate(question, context_str)
                attempt = RetrievalAttempt(
                    query=current_query,
                    chunks=chunks,
                    score=evaluation["score"],
                    reasoning=evaluation["reasoning"],
                    sufficient=evaluation["sufficient"],
                )
                trace.attempts.append(attempt)
                trace.total_iterations += 1

                if self.verbose:
                    self._print_evaluation(attempt, attempt_num)

                if attempt.sufficient or evaluation["score"] >= self.sufficiency_threshold:
                    all_good_chunks.extend(chunks)
                    console.print(
                        f"   [green]✅ Sufficient context found "
                        f"(score={evaluation['score']:.2f}, iteration {attempt_num})[/green]\n"
                    )
                    break

                # ── Step 4: Re-query ──────────────────────────────────────
                if attempt_num < self.max_iterations:
                    missing = evaluation.get("missing_aspects", [])
                    self._print_step(
                        "4",
                        "RE-QUERY",
                        f"Rewriting query to fill gaps: {missing}",
                    )
                    current_query = self._rewrite_query(
                        original_question=question,
                        previous_query=current_query,
                        missing_aspects=missing,
                    )
                    if self.verbose:
                        console.print(f"   [yellow]↺ New query:[/yellow] {current_query}\n")
                else:
                    console.print(
                        f"   [yellow]⚠ Max iterations reached. "
                        f"Using best available context (score={evaluation['score']:.2f})[/yellow]\n"
                    )
                    all_good_chunks.extend(chunks)

        # ── Step 5: Synthesize ────────────────────────────────────────────
        self._print_step("5", "SYNTHESIZE", "Generating final answer...")

        # Deduplicate chunks by chunk_id proxy (text[:80])
        seen, unique_chunks = set(), []
        for c in all_good_chunks:
            key = c.text[:80]
            if key not in seen:
                seen.add(key)
                unique_chunks.append(c)

        final_context = self.retriever.build_context_string(
            unique_chunks, max_chars=self.max_context_chars
        )
        trace.final_context = final_context

        answer = self._synthesize(question, final_context)
        trace.final_answer = answer

        return trace

    # ──────────────────────────────────────────────────────────────────────
    # Agent steps (LLM calls)
    # ──────────────────────────────────────────────────────────────────────

    def _plan(self, question: str) -> list[str]:
        """Ask the LLM to decompose the question into sub-queries."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": PLANNER_PROMPT},
                {"role": "user",   "content": f"Student question: {question}"},
            ],
            temperature=0.2,
            max_tokens=200,
        )
        raw = response.choices[0].message.content.strip()
        try:
            queries = json.loads(raw)
            if isinstance(queries, list) and all(isinstance(q, str) for q in queries):
                return queries[:3]  # cap at 3
        except json.JSONDecodeError:
            pass
        # Fallback: use question as-is
        return [question]

    def _evaluate(self, question: str, context: str) -> dict:
        """Ask the LLM to score the retrieved context."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": EVALUATOR_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"## Student Question\n{question}\n\n"
                        f"## Retrieved Context\n{context or '(no context retrieved)'}"
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=300,
        )
        raw = response.choices[0].message.content.strip()
        # Strip accidental markdown fences
        raw = raw.replace("```json", "").replace("```", "").strip()
        try:
            result = json.loads(raw)
            return {
                "score":            float(result.get("score", 0.5)),
                "sufficient":       bool(result.get("sufficient", False)),
                "reasoning":        result.get("reasoning", ""),
                "missing_aspects":  result.get("missing_aspects", []),
            }
        except (json.JSONDecodeError, KeyError, ValueError):
            return {
                "score": 0.5, "sufficient": False,
                "reasoning": "Could not parse evaluation.", "missing_aspects": [],
            }

    def _rewrite_query(
        self,
        original_question: str,
        previous_query:    str,
        missing_aspects:   list[str],
    ) -> str:
        """Ask the LLM to rewrite the search query to target missing info."""
        missing_str = ", ".join(missing_aspects) if missing_aspects else "unclear gaps"
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": REWRITER_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Original question: {original_question}\n"
                        f"Previous query: {previous_query}\n"
                        f"Missing information: {missing_str}"
                    ),
                },
            ],
            temperature=0.4,
            max_tokens=80,
        )
        return response.choices[0].message.content.strip().strip('"')

    def _synthesize(self, question: str, context: str) -> str:
        """Generate the final professor-style answer, streaming if enabled."""
        user_msg = (
            f"## Relevant Context from Course Materials\n\n{context}\n\n"
            f"---\n\n## Student Question\n\n{question}"
            if context.strip()
            else question
        )
        messages = [
            {"role": "system", "content": PROFESSOR_SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ]
        if self.stream:
            return self._stream_response(messages)
        return self._blocking_response(messages)

    # ──────────────────────────────────────────────────────────────────────
    # Response helpers
    # ──────────────────────────────────────────────────────────────────────

    def _stream_response(self, messages: list[dict]) -> str:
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
                collected.append(delta.content)
                print(delta.content, end="", flush=True)
        print()
        return "".join(collected)

    def _blocking_response(self, messages: list[dict]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=1500,
        )
        return response.choices[0].message.content

    # ──────────────────────────────────────────────────────────────────────
    # Display helpers
    # ──────────────────────────────────────────────────────────────────────

    def _print_step(self, number: str, name: str, detail: str) -> None:
        if not self.verbose:
            return
        console.print(
            f"[bold magenta]▶ Step {number}[/bold magenta] "
            f"[bold white]{name}[/bold white]  [dim]{detail}[/dim]"
        )

    def _print_evaluation(self, attempt: RetrievalAttempt, iteration: int) -> None:
        if not self.verbose:
            return

        score_color = (
            "green"  if attempt.score >= 0.7 else
            "yellow" if attempt.score >= 0.4 else
            "red"
        )
        status = "✅ SUFFICIENT" if attempt.sufficient else "⚠ INSUFFICIENT"

        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_column(style="dim", width=18)
        table.add_column()
        table.add_row("Iteration",    str(iteration))
        table.add_row("Query",        attempt.query)
        table.add_row("Chunks found", str(len(attempt.chunks)))
        table.add_row(
            "Quality score",
            f"[{score_color}]{attempt.score:.2f} / 1.00[/{score_color}]"
        )
        table.add_row("Status",       f"[{score_color}]{status}[/{score_color}]")
        table.add_row("Reasoning",    f"[dim]{attempt.reasoning}[/dim]")
        console.print(table)