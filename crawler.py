"""
crawler.py - Web Crawler & Markdown Converter
=============================================
Crawls a website recursively and converts pages to Markdown documents.
Saves each page as a .md file and returns structured data for ingestion.
"""

import os
import re
import time
import hashlib
import logging
from pathlib import Path
from urllib.parse import urljoin, urlparse
from dataclasses import dataclass, field
from typing import Optional

import requests
from bs4 import BeautifulSoup
from markdownify import markdownify as md

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class CrawledPage:
    """Represents a single crawled webpage converted to Markdown."""
    url: str
    title: str
    markdown: str
    filepath: Optional[str] = None
    metadata: dict = field(default_factory=dict)


class WebCrawler:
    """
    Crawls a website up to a given depth and converts HTML pages to Markdown.

    Usage:
        crawler = WebCrawler(base_url="https://example.com", max_depth=2, max_pages=30)
        pages = crawler.crawl()
    """

    def __init__(
        self,
        base_url: str,
        max_depth: int = 2,
        max_pages: int = 50,
        delay: float = 1.0,
        output_dir: str = "./markdown_docs",
        ignore_patterns: list[str] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.base_domain = urlparse(base_url).netloc
        self.max_depth = max_depth
        self.max_pages = max_pages
        self.delay = delay
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.ignore_patterns = ignore_patterns or [
            r"\.(pdf|png|jpg|jpeg|gif|svg|ico|css|js|zip|tar|gz)$",
            r"#.*$",
            r"\?.*$",
        ]

        self.visited: set[str] = set()
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (compatible; RAGCrawler/1.0)"
        })

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def crawl(self) -> list[CrawledPage]:
        """Start crawling from base_url. Returns list of CrawledPage objects."""
        logger.info(f"Starting crawl: {self.base_url} | depth={self.max_depth} | max_pages={self.max_pages}")
        pages: list[CrawledPage] = []
        self._crawl_recursive(self.base_url, depth=0, pages=pages)
        logger.info(f"Crawl complete. {len(pages)} pages collected.")
        return pages

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _crawl_recursive(self, url: str, depth: int, pages: list[CrawledPage]) -> None:
        if depth > self.max_depth:
            return
        if len(pages) >= self.max_pages:
            return
        if url in self.visited:
            return
        if not self._is_allowed(url):
            return

        self.visited.add(url)
        logger.info(f"  [{len(pages)+1}/{self.max_pages}] depth={depth}  {url}")

        page = self._fetch_and_convert(url)
        if page is None:
            return

        pages.append(page)
        time.sleep(self.delay)

        # Discover child links
        links = self._extract_links(page.metadata.get("raw_html", ""), url)
        for link in links:
            if len(pages) >= self.max_pages:
                break
            self._crawl_recursive(link, depth + 1, pages)

    def _fetch_and_convert(self, url: str) -> Optional[CrawledPage]:
        """Fetch a URL, parse HTML, convert to Markdown and persist to disk."""
        try:
            resp = self.session.get(url, timeout=15)
            resp.raise_for_status()
        except requests.RequestException as e:
            logger.warning(f"    Failed to fetch {url}: {e}")
            return None

        if "text/html" not in resp.headers.get("Content-Type", ""):
            return None

        soup = BeautifulSoup(resp.text, "html.parser")

        # Remove navigation, footer, scripts, styles
        for tag in soup.find_all(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        title = soup.title.string.strip() if soup.title else urlparse(url).path or url

        # Main content heuristic
        main = (
            soup.find("main")
            or soup.find("article")
            or soup.find(id="content")
            or soup.find(class_="content")
            or soup.body
            or soup
        )

        markdown_text = md(str(main), heading_style="ATX", strip=["a"])
        markdown_text = self._clean_markdown(markdown_text)

        filepath = self._save_markdown(url, title, markdown_text)

        return CrawledPage(
            url=url,
            title=title,
            markdown=markdown_text,
            filepath=str(filepath),
            metadata={
                "raw_html": resp.text,
                "status_code": resp.status_code,
                "content_type": resp.headers.get("Content-Type", ""),
            },
        )

    def _extract_links(self, html: str, base_url: str) -> list[str]:
        """Extract same-domain links from HTML."""
        soup = BeautifulSoup(html, "html.parser")
        links = []
        for tag in soup.find_all("a", href=True):
            href = tag["href"].strip()
            full_url = urljoin(base_url, href)
            # Strip fragment & query
            parsed = urlparse(full_url)
            clean = parsed._replace(fragment="", query="").geturl().rstrip("/")
            if parsed.netloc == self.base_domain and clean not in self.visited:
                if self._is_allowed(clean):
                    links.append(clean)
        return list(dict.fromkeys(links))  # deduplicate, preserve order

    def _is_allowed(self, url: str) -> bool:
        for pattern in self.ignore_patterns:
            if re.search(pattern, url, re.IGNORECASE):
                return False
        parsed = urlparse(url)
        return parsed.scheme in ("http", "https") and parsed.netloc == self.base_domain

    @staticmethod
    def _clean_markdown(text: str) -> str:
        """Remove excessive whitespace and blank lines."""
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+\n", "\n", text)
        return text.strip()

    def _save_markdown(self, url: str, title: str, markdown: str) -> Path:
        """Persist markdown to disk with a deterministic filename."""
        url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
        safe_title = re.sub(r"[^\w\-]", "_", title)[:60]
        filename = f"{safe_title}_{url_hash}.md"
        filepath = self.output_dir / filename

        content = f"# {title}\n\n**Source:** {url}\n\n---\n\n{markdown}\n"
        filepath.write_text(content, encoding="utf-8")
        logger.debug(f"    Saved → {filepath}")
        return filepath


# ------------------------------------------------------------------
# CLI helper
# ------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    url = sys.argv[1] if len(sys.argv) > 1 else "https://example.com"
    crawler = WebCrawler(base_url=url, max_depth=2, max_pages=20, output_dir="./markdown_docs")
    pages = crawler.crawl()
    print(f"\n✅ Crawled {len(pages)} pages. Markdown files saved to ./markdown_docs/")
