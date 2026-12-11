"""Read-only client for the public FPL endpoints, plus daily snapshots.

The FPL API only ever shows the current state: today's prices, today's injury flags,
today's ownership. If we want to know later what was known before a deadline, we have
to save it ourselves. `save_snapshot` does that, and the scheduler calls it every day.
"""

from __future__ import annotations

import gzip
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

from .schema import ELEMENT_TYPE_TO_POSITION, player_key

log = logging.getLogger(__name__)

BASE_URL = "https://fantasy.premierleague.com/api"
# The API rejects requests that don't look like they come from a browser.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


class FPLClient:
    def __init__(self, session: requests.Session | None = None, pause: float = 0.25, retries: int = 3):
        self.session = session or requests.Session()
        self.session.headers.update(HEADERS)
        self.pause = pause
        self.retries = retries

    def get(self, path: str) -> dict | list:
        url = f"{BASE_URL}/{path.lstrip('/')}"
        for attempt in range(1, self.retries + 1):
            resp = self.session.get(url, timeout=30)
            if resp.status_code == 200:
                time.sleep(self.pause)
                return resp.json()
            # 503 shows up around deadlines while FPL updates the game
            if resp.status_code in (429, 500, 502, 503) and attempt < self.retries:
                wait = 5 * attempt
                log.warning("FPL API %s on %s, retrying in %ss", resp.status_code, path, wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
        raise RuntimeError(f"Gave up on {url}")

    def bootstrap(self) -> dict:
        return self.get("bootstrap-static/")

    def fixtures(self) -> list[dict]:
        return self.get("fixtures/")

    def element_summary(self, player_id: int) -> dict:
        return self.get(f"element-summary/{player_id}/")

    def entry(self, entry_id: int) -> dict:
        return self.get(f"entry/{entry_id}/")

    def entry_history(self, entry_id: int) -> dict:
        return self.get(f"entry/{entry_id}/history/")

    def entry_picks(self, entry_id: int, gw: int) -> dict:
        return self.get(f"entry/{entry_id}/event/{gw}/picks/")


def save_snapshot(client: FPLClient, data_dir: Path, when: datetime | None = None) -> Path:
    """Write bootstrap-static and fixtures to data/snapshots/<UTC timestamp>/."""
    when = when or datetime.now(UTC)
    out = Path(data_dir) / "snapshots" / when.strftime("%Y-%m-%dT%H%MZ")
    out.mkdir(parents=True, exist_ok=True)
    for name, payload in (("bootstrap", client.bootstrap()), ("fixtures", client.fixtures())):
        with gzip.open(out / f"{name}.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(payload, fh)
    log.info("Snapshot saved to %s", out)
    return out


def load_snapshot(path: Path) -> tuple[dict, list[dict]]:
    path = Path(path)
    with gzip.open(path / "bootstrap.json.gz", "rt", encoding="utf-8") as fh:
        bootstrap = json.load(fh)
    with gzip.open(path / "fixtures.json.gz", "rt", encoding="utf-8") as fh:
        fixtures = json.load(fh)
    return bootstrap, fixtures


def players_frame(bootstrap: dict) -> pd.DataFrame:
    """Current player table: price, status flags, news, ownership."""
    df = pd.DataFrame(bootstrap["elements"])
    df = df[df["element_type"].isin(ELEMENT_TYPE_TO_POSITION)].copy()
    df["position"] = df["element_type"].map(ELEMENT_TYPE_TO_POSITION)
    df["name"] = (df["first_name"].str.strip() + " " + df["second_name"].str.strip()).str.strip()
    df["player_key"] = df["name"].map(player_key)
    df = df.rename(columns={"id": "player_id", "team": "team_id"})
    for col in ("ep_next", "form", "selected_by_percent", "chance_of_playing_next_round"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    keep = [
        "player_id", "player_key", "name", "web_name", "position", "team_id", "now_cost",
        "status", "chance_of_playing_next_round", "news", "news_added", "ep_next", "form",
        "selected_by_percent", "transfers_in_event", "transfers_out_event",
    ]
    return df[[c for c in keep if c in df.columns]].set_index("player_id")


def teams_frame(bootstrap: dict) -> pd.DataFrame:
    return pd.DataFrame(bootstrap["teams"])[["id", "name", "short_name"]].set_index("id")


def next_gameweek(bootstrap: dict) -> int:
    for event in bootstrap["events"]:
        if event.get("is_next"):
            return int(event["id"])
    raise ValueError("No upcoming gameweek; the season may be over")


def deadline(bootstrap: dict, gw: int) -> datetime:
    event = next(e for e in bootstrap["events"] if e["id"] == gw)
    return datetime.fromisoformat(event["deadline_time"].replace("Z", "+00:00"))
