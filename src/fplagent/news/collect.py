"""Daily news run: find new articles, store them, extract claims."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ..availability import Claim
from .claims import Context, Extractor, RuleExtractor
from .fetch import Article, ArticleStore, Fetcher, extract
from .players import PlayerLinker
from .sources import SOURCES, default_since, discover

log = logging.getLogger(__name__)


def collect(data_dir: Path, since: datetime | None = None, fetcher: Fetcher | None = None,
            max_per_source: int = 40, known: set[str] | None = None,
            sources: set[str] | None = None) -> list[Article]:
    store = ArticleStore(Path(data_dir) / "news" / "articles", known_elsewhere=known)
    fetcher = fetcher or Fetcher()
    since = since or default_since()
    new = []
    for source in SOURCES:
        if not source.enabled or (sources and source.name not in sources):
            continue
        try:
            found = discover(source, fetcher, since)
        except Exception as exc:  # noqa: BLE001 - one broken site shouldn't stop the rest
            log.warning("%s: discovery failed (%s)", source.name, exc)
            continue
        for url, stamp in found[:max_per_source]:
            if store.has(source.name, url):
                continue
            try:
                article = extract(fetcher.get(url).text, url, source.name)
            except Exception as exc:  # noqa: BLE001
                log.warning("%s: %s (%s)", source.name, url, exc)
                continue
            if article.published_at is None and stamp is not None:
                article.published_at = stamp.astimezone(UTC).isoformat()
            if article.published_at is None:
                article.published_at = article.fetched_at
            store.save(article)
            new.append(article)
        log.info("%s: %d candidates", source.name, len(found))
    return new


def extract_claims(articles: list[Article], players: pd.DataFrame,
                   extractor: Extractor | None = None) -> list[Claim]:
    linker = PlayerLinker(players)
    extractor = extractor or RuleExtractor()
    names = players["name"].to_dict() if "name" in players else {}
    claims = []
    for a in articles:
        ctx = Context(a.source, a.url, datetime.fromisoformat(a.published_at))
        try:
            got = extractor.extract(a.text, ctx, linker, names) if _takes_names(extractor) \
                else extractor.extract(a.text, ctx, linker)
        except Exception as exc:  # noqa: BLE001
            log.warning("claim extraction failed for %s: %s", a.url, exc)
            continue
        claims.extend(got)
    return claims


def _takes_names(extractor) -> bool:
    import inspect
    return "names" in inspect.signature(extractor.extract).parameters


def save_claims(claims: list[Claim], path: Path, extractor_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        for c in claims:
            fh.write(json.dumps({**c.model_dump(mode="json"), "extractor": extractor_name}) + "\n")


def load_claims(path: Path, since: datetime, extractor_name: str | None = None) -> list[Claim]:
    if not Path(path).exists():
        return []
    out, seen = [], set()
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if extractor_name and row.get("extractor") != extractor_name:
            continue
        row.pop("extractor", None)
        c = Claim(**row)
        key = (c.player_id, c.claim, c.source, c.evidence)
        if c.published_at >= since and key not in seen:
            seen.add(key)
            out.append(c)
    return out
