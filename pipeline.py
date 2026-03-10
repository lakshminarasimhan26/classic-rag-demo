"""
pipeline.py - Full RAG Pipeline Runner
========================================
Orchestrates the complete pipeline:
  Step 1: Crawl a website → Markdown files
  Step 2: Chunk Markdown → Embed → Store in ChromaDB

Usage:
    python pipeline.py --url https://example.com
    python pipeline.py --url https://example.com --depth 2 --pages 30
    python pipeline.py --dir ./my_markdown_docs       # skip crawl, ingest existing files
    python pipeline.py --clear                        # clear the DB collection first
"""

import argparse
import sys
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from dotenv import load_dotenv

from crawler import WebCrawler
from ingestor import Ingestor

load_dotenv()
console = Console()


def run_pipeline(
    url: str | None = None,
    markdown_dir: str | None = None,
    depth: int = 2,
    max_pages: int = 30,
    delay: float = 1.0,
    output_dir: str = "./markdown_docs",
    clear_db: bool = False,
) -> None:

    console.print(
        Panel.fit(
            "[bold blue]🚀 RAG Pipeline[/bold blue]\n"
            "[dim]Crawl → Convert → Chunk → Embed → Store[/dim]",
            border_style="blue",
        )
    )

    ingestor = Ingestor()

    if clear_db:
        console.print("[yellow]⚠️  Clearing existing ChromaDB collection...[/yellow]")
        ingestor.clear_collection()
        console.print("[green]✅ Collection cleared.[/green]\n")

    # ------------------------------------------------------------------
    # Step 1: Crawl (if URL provided)
    # ------------------------------------------------------------------
    if url:
        console.print(f"\n[bold]Step 1:[/bold] Crawling [cyan]{url}[/cyan]")
        console.print(f"  depth={depth} | max_pages={max_pages} | delay={delay}s | output='{output_dir}'\n")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task("Crawling website...", total=None)
            crawler = WebCrawler(
                base_url=url,
                max_depth=depth,
                max_pages=max_pages,
                delay=delay,
                output_dir=output_dir,
            )
            pages = crawler.crawl()
            progress.update(task, description=f"Crawled {len(pages)} pages.")

        console.print(f"[green]✅ Crawled {len(pages)} pages. Markdown saved to '{output_dir}'[/green]")

        # ------------------------------------------------------------------
        # Step 2: Ingest crawled pages directly (no disk round-trip needed)
        # ------------------------------------------------------------------
        console.print(f"\n[bold]Step 2:[/bold] Chunking & ingesting into ChromaDB\n")
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task("Ingesting pages...", total=None)
            total_chunks = ingestor.ingest_pages(pages)
            progress.update(task, description=f"Stored {total_chunks} chunks.")

    # ------------------------------------------------------------------
    # Ingest from directory (either standalone or after crawl)
    # ------------------------------------------------------------------
    elif markdown_dir:
        console.print(f"\n[bold]Step 1:[/bold] Skipping crawl (using existing files in '{markdown_dir}')")
        console.print(f"\n[bold]Step 2:[/bold] Chunking & ingesting into ChromaDB\n")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task("Ingesting markdown files...", total=None)
            total_chunks = ingestor.ingest_markdown_dir(markdown_dir)
            progress.update(task, description=f"Stored {total_chunks} chunks.")

    else:
        console.print("[red]Error:[/red] Provide --url or --dir. See --help.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    stats = ingestor.get_collection_stats()
    console.print(
        Panel(
            f"[bold green]✅ Pipeline Complete![/bold green]\n\n"
            f"  Collection : [cyan]{stats['collection_name']}[/cyan]\n"
            f"  Total chunks in DB : [bold]{stats['total_chunks']}[/bold]\n"
            f"  Embedding model : {stats['embedding_model']}\n"
            f"  Chunk size : {stats['chunk_size']} chars (overlap {stats['chunk_overlap']})\n\n"
            f"[dim]Now run: [bold]python chat_app.py[/bold] to start chatting![/dim]",
            border_style="green",
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG Pipeline: Crawl a website and ingest into ChromaDB",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pipeline.py --url https://docs.python.org/3/ --depth 2 --pages 40
  python pipeline.py --dir ./markdown_docs
  python pipeline.py --url https://example.com --clear
        """,
    )
    parser.add_argument("--url", type=str, help="Base URL to crawl")
    parser.add_argument("--dir", type=str, dest="markdown_dir", help="Directory of existing .md files to ingest")
    parser.add_argument("--depth", type=int, default=2, help="Max crawl depth (default: 2)")
    parser.add_argument("--pages", type=int, default=30, help="Max pages to crawl (default: 30)")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between requests in seconds (default: 1.0)")
    parser.add_argument("--output-dir", type=str, default="./markdown_docs", help="Where to save .md files")
    parser.add_argument("--clear", action="store_true", help="Clear ChromaDB collection before ingesting")

    args = parser.parse_args()

    run_pipeline(
        url=args.url,
        markdown_dir=args.markdown_dir,
        depth=args.depth,
        max_pages=args.pages,
        delay=args.delay,
        output_dir=args.output_dir,
        clear_db=args.clear,
    )


if __name__ == "__main__":
    main()
