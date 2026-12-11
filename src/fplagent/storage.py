"""Mirror parts of the local data/ folder to S3, so Lambda runs can share state."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

log = logging.getLogger(__name__)


class S3Mirror:
    def __init__(self, bucket: str, local_root: Path, prefix: str = "data/", client=None):
        import boto3

        self.s3 = client or boto3.client("s3")
        self.bucket = bucket
        self.root = Path(local_root)
        self.prefix = prefix
        self.remote: dict[str, int] = {}  # key -> size, for everything listed
        self.pulled_at = time.time()

    def _list(self, sub: str):
        paginator = self.s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=self.prefix + sub):
            yield from page.get("Contents", [])

    def pull(self, sub: str, newer_than_days: float | None = None) -> int:
        """Download a folder (optionally only recent files). Lists everything either way."""
        cutoff = datetime.now(UTC) - timedelta(days=newer_than_days) if newer_than_days else None
        n = 0
        for obj in self._list(sub):
            key = obj["Key"]
            self.remote[key] = obj["Size"]
            if cutoff and obj["LastModified"] < cutoff:
                continue
            dest = self.root / key[len(self.prefix):]
            if dest.exists() and dest.stat().st_size == obj["Size"]:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            self.s3.download_file(self.bucket, key, str(dest))
            n += 1
        self.pulled_at = time.time()
        log.info("pulled %d files from %s", n, sub)
        return n

    def known(self, sub: str) -> set[str]:
        """Relative paths that exist in S3 under sub (from the last listing)."""
        start = self.prefix + sub
        return {k[len(self.prefix):] for k in self.remote if k.startswith(start)}

    def push(self, sub: str) -> int:
        n = 0
        base = self.root / sub
        if not base.exists():
            return 0
        paths = [base] if base.is_file() else base.rglob("*")
        for path in paths:
            if not path.is_file():
                continue
            key = self.prefix + str(path.relative_to(self.root))
            if self.remote.get(key) == path.stat().st_size and path.stat().st_mtime < self.pulled_at:
                continue
            self.s3.upload_file(str(path), self.bucket, key)
            self.remote[key] = path.stat().st_size
            n += 1
        log.info("pushed %d files to %s", n, sub)
        return n
