"""Where FPL news comes from, and how to find each site's new articles.

Each source returns candidate (url, published_at) pairs; the collector skips anything
already stored. Fantasy Six Pack is listed but switched off: its host refuses automated
requests (HTTP 520), and we don't work around that.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from .fetch import Fetcher

FPL_WORDS = re.compile(r"fantasy|fpl|scout|gameweek|team-news|injur|press-conference|fitness"
                       r"|ruled-out|doubt|squad-news|predicted-line",
                       re.IGNORECASE)


@dataclass
class Source:
    name: str
    kind: str  # "sitemap" | "rss" | "index"
    url: str
    enabled: bool = True
    url_filter: re.Pattern | None = None
    note: str = ""
    extra: dict = field(default_factory=dict)


SOURCES = [
    Source("premierleague", "sitemap", "https://www.premierleague.com/en/sitemap/news-1.xml",
           url_filter=FPL_WORDS, note="The Scout, team news, press conferences"),
    Source("fantasyfootballhub", "sitemap", "https://www.fantasyfootballhub.co.uk/news-sitemap.xml",
           note="FFH articles and team reveals"),
    Source("fantasyfootballfix", "index", "https://www.fantasyfootballfix.com/blog-index/",
           url_filter=re.compile(r"/blog-index/[a-z0-9-]+/?$"), note="elite manager team reveals"),
    Source("tacticalfootballanalysis", "rss", "https://tacticalfootballanalysis.com/rss/",
           url_filter=re.compile(r"fpl", re.IGNORECASE), note="weekly FPL guide; part of it is paywalled"),
    Source("fantasysixpack", "rss", "https://fantasysixpack.net/feed/", enabled=False,
           note="refuses automated requests (HTTP 520)"),
]


def _xml(text: str) -> ET.Element:
    return ET.fromstring(text.encode())


def discover(source: Source, fetcher: Fetcher, since: datetime) -> list[tuple[str, datetime | None]]:
    resp = fetcher.get(source.url)
    found: list[tuple[str, datetime | None]] = []
    if source.kind == "sitemap":
        root = _xml(resp.text)
        for url in root.iter("{http://www.sitemaps.org/schemas/sitemap/0.9}url"):
            loc = url.findtext("{http://www.sitemaps.org/schemas/sitemap/0.9}loc")
            stamp = (url.findtext("{http://www.google.com/schemas/sitemap-news/0.9}news/"
                                  "{http://www.google.com/schemas/sitemap-news/0.9}publication_date")
                     or url.findtext("{http://www.sitemaps.org/schemas/sitemap/0.9}lastmod"))
            found.append((loc, _parse_time(stamp)))
    elif source.kind == "rss":
        root = _xml(resp.text)
        for item in root.iter("item"):
            found.append((item.findtext("link"), _parse_time(item.findtext("pubDate"))))
    elif source.kind == "index":
        soup = BeautifulSoup(resp.text, "html.parser")
        for a in soup.find_all("a", href=True):
            found.append((urljoin(source.url, a["href"].split("?")[0]), None))

    out, seen = [], set()
    for url, stamp in found:
        if not url or url in seen:
            continue
        seen.add(url)
        if source.url_filter and not source.url_filter.search(url):
            continue
        if url.rstrip("/") == source.url.rstrip("/"):
            continue
        if stamp is not None and stamp < since:
            continue
        out.append((url, stamp))
    return out


def _parse_time(text: str | None) -> datetime | None:
    if not text:
        return None
    text = text.strip()
    try:
        ts = datetime.fromisoformat(text)
    except ValueError:
        try:
            ts = parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


def default_since(days: int = 7) -> datetime:
    return datetime.now(UTC) - timedelta(days=days)
