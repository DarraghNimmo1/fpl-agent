"""Polite article fetching: robots.txt, a pause between requests, a local cache.

Article text is stored under data/news/ and never committed. It belongs to the people
who wrote it; only short paraphrased evidence ends up in briefings.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

log = logging.getLogger(__name__)

USER_AGENT = "fpl-agent/0.1 (personal research project; github.com/DarraghNimmo1/fpl-agent)"


@dataclass
class Article:
    source: str
    url: str
    title: str
    published_at: str | None  # ISO 8601, UTC
    fetched_at: str
    text: str  # paragraphs separated by blank lines

    @property
    def key(self) -> str:
        return hashlib.sha1(self.url.encode()).hexdigest()[:16]


# Some hosts rate-limit hard; give them more room
HOST_PAUSE = {"www.premierleague.com": 8.0}


class Fetcher:
    def __init__(self, pause: float = 2.0, session: requests.Session | None = None,
                 retries: int = 3):
        self.session = session or requests.Session()
        self.pause = pause
        self.retries = retries
        self._robots: dict[str, RobotFileParser] = {}
        self._last: dict[str, float] = {}

    def allowed(self, url: str) -> bool:
        host = urlparse(url).netloc
        if host not in self._robots:
            rp = RobotFileParser()
            try:
                resp = self.session.get(f"https://{host}/robots.txt", timeout=20,
                                        headers={"User-Agent": USER_AGENT})
                rp.parse(resp.text.splitlines() if resp.ok else [])
            except requests.RequestException:
                rp.parse([])
            self._robots[host] = rp
        return self._robots[host].can_fetch(USER_AGENT, url)

    def get(self, url: str) -> requests.Response:
        if not self.allowed(url):
            raise PermissionError(f"robots.txt disallows {url}")
        host = urlparse(url).netloc
        pause = HOST_PAUSE.get(host, self.pause)
        for attempt in range(1, self.retries + 1):
            wait = pause - (time.time() - self._last.get(host, 0))
            if wait > 0:
                time.sleep(wait)
            # We say who we are. A site that refuses this agent gets skipped, not tricked.
            resp = self.session.get(url, timeout=30, headers={"User-Agent": USER_AGENT})
            self._last[host] = time.time()
            if resp.status_code == 429 and attempt < self.retries:
                retry_after = resp.headers.get("Retry-After", "")
                backoff = int(retry_after) if retry_after.isdigit() else 30 * attempt
                log.info("%s asked us to slow down; waiting %ss", host, backoff)
                time.sleep(min(backoff, 120))
                continue
            break
        resp.raise_for_status()
        return resp


def _meta(soup: BeautifulSoup, *names: str) -> str | None:
    for name in names:
        tag = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"name": name})
        if tag and tag.get("content"):
            return tag["content"].strip()
    return None


def _published(soup: BeautifulSoup) -> str | None:
    found = _meta(soup, "article:published_time", "og:published_time", "datePublished",
                  "date", "publish-date")
    if not found:
        for script in soup.find_all("script", type="application/ld+json"):
            m = re.search(r'"datePublished"\s*:\s*"([^"]+)"', script.string or "")
            if m:
                found = m.group(1)
                break
    if not found:
        t = soup.find("time", attrs={"datetime": True})
        found = t["datetime"] if t else None
    if not found:
        return None
    try:
        ts = datetime.fromisoformat(found)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        return ts.astimezone(UTC).isoformat()
    except ValueError:
        return None


def extract(html: str, url: str, source: str) -> Article:
    soup = BeautifulSoup(html, "html.parser")
    title = _meta(soup, "og:title") or (soup.title.string.strip() if soup.title and soup.title.string else url)
    published = _published(soup)
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "aside", "form",
                     "svg", "button", "iframe"]):
        tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    seen, paras = set(), []
    for el in root.find_all(["p", "li", "h2", "h3", "blockquote"]):
        text = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
        if len(text) < 30 or text in seen:
            continue
        if re.search(r"subscribe|sign up|cookie|newsletter|paying subscribers|log in", text, re.IGNORECASE) \
                and len(text) < 160:
            continue
        seen.add(text)
        paras.append(text)
    return Article(source=source, url=url, title=title, published_at=published,
                   fetched_at=datetime.now(UTC).isoformat(), text="\n\n".join(paras))


class ArticleStore:
    def __init__(self, root: Path, known_elsewhere: set[str] | None = None):
        """known_elsewhere: relative paths already stored remotely (e.g. in S3)."""
        self.root = Path(root)
        self.known_elsewhere = known_elsewhere or set()

    def path(self, source: str, url: str) -> Path:
        return self.root / source / f"{hashlib.sha1(url.encode()).hexdigest()[:16]}.json"

    def has(self, source: str, url: str) -> bool:
        p = self.path(source, url)
        return p.exists() or f"{p.parent.name}/{p.name}" in self.known_elsewhere

    def save(self, article: Article) -> None:
        p = self.path(article.source, article.url)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(article)))

    def all(self) -> list[Article]:
        return [Article(**json.loads(p.read_text())) for p in sorted(self.root.glob("*/*.json"))]
