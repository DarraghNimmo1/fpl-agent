"""Collect premierleague.com team news from a GitHub Actions runner.

The Premier League site turns away requests from AWS, so the Lambda can't read club
team news itself. This runs on GitHub's servers instead (.github/workflows/news.yml),
fetches new team-news, injury and press-conference articles with the same polite
fetcher as everything else, and leaves them on disk for the workflow to copy into the
bucket, where the Lambda picks them up.

    python -m fplagent.news.ci --data-dir data --known known.txt

known.txt lists articles already in the bucket ("premierleague/<key>.json"), so nothing
is fetched twice. Exits non-zero if the site can't be reached at all, so a block shows
up as a failed run rather than a quiet week with no news.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .collect import collect, default_since
from .fetch import Fetcher
from .sources import SOURCES, discover

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--known", help="file of articles already stored, one per line")
    ap.add_argument("--source", default="premierleague")
    ap.add_argument("--max", type=int, default=40)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    source = next(s for s in SOURCES if s.name == args.source)
    fetcher = Fetcher()
    try:
        found = discover(source, fetcher, default_since())
    except Exception as exc:  # noqa: BLE001
        log.error("%s can't be reached from here: %s", source.name, exc)
        return 1
    known = set()
    if args.known and Path(args.known).exists():
        known = {line.strip() for line in Path(args.known).read_text().splitlines() if line.strip()}
    new = collect(Path(args.data_dir), fetcher=fetcher, max_per_source=args.max, known=known,
                  sources={source.name})
    log.info("%s: %d listed, %d already stored, %d new", source.name, len(found), len(known),
             len(new))
    for a in new:
        print(f"{a.published_at}  {a.url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
