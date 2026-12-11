"""Build the match table: past seasons, this season so far, and the fixtures ahead."""

from __future__ import annotations

import gzip
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .fpl_api import FPLClient, players_frame
from .schema import finalise, player_key

log = logging.getLogger(__name__)

VAASTAV_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"


def _read_csv(src: str | Path) -> pd.DataFrame:
    try:
        return pd.read_csv(src, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(src, encoding="latin-1")


def load_vaastav_season(season: str, root: str | Path = VAASTAV_URL) -> pd.DataFrame:
    """One finished season from the vaastav archive, in the common schema."""
    gws = _read_csv(f"{root}/{season}/gws/merged_gw.csv")
    teams = _read_csv(f"{root}/{season}/teams.csv")
    team_ids = dict(zip(teams["name"], teams["id"]))

    df = gws.rename(columns={"GW": "gw", "element": "player_id", "opponent_team": "opponent_id",
                             "xP": "fpl_xp", "round": "round_"})
    df["team_id"] = df["team"].map(team_ids)
    missing = df["team_id"].isna().mean()
    if missing > 0.01:
        log.warning("%s: %.1f%% of rows have a team name not in teams.csv", season, 100 * missing)
    df["season"] = season
    df["player_key"] = df["name"].map(player_key)
    return finalise(df)


def load_history(seasons, cache_dir: Path, root: str | Path = VAASTAV_URL) -> pd.DataFrame:
    """Past seasons, cached locally after the first download. Missing seasons are skipped."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for season in seasons:
        cached = cache_dir / f"matches_{season}.csv.gz"
        if cached.exists():
            frames.append(finalise(pd.read_csv(cached)))
            continue
        try:
            df = load_vaastav_season(season, root)
        except Exception as exc:  # noqa: BLE001 - a missing season shouldn't stop the others
            log.warning("Skipping %s: %s", season, exc)
            continue
        df.to_csv(cached, index=False)
        frames.append(df)
    if not frames:
        raise RuntimeError("No historical seasons could be loaded")
    return pd.concat(frames, ignore_index=True)


def current_season_matches(
    client: FPLClient, bootstrap: dict, fixtures: list[dict], season: str, cache_dir: Path
) -> pd.DataFrame:
    """This season's played fixtures, one element-summary call per player (cached per day)."""
    players = players_frame(bootstrap)
    fixture_teams = {f["id"]: (f["team_h"], f["team_a"]) for f in fixtures}
    day_dir = Path(cache_dir) / "element_summary" / datetime.now(UTC).strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for pid, player in players.iterrows():
        path = day_dir / f"{pid}.json.gz"
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                summary = json.load(fh)
        else:
            summary = client.element_summary(int(pid))
            with gzip.open(path, "wt", encoding="utf-8") as fh:
                json.dump(summary, fh)
        for h in summary.get("history", []):
            home, away = fixture_teams.get(h["fixture"], (np.nan, np.nan))
            rows.append({
                **h,
                "season": season,
                "gw": h["round"],
                "player_id": pid,
                "player_key": player["player_key"],
                "name": player["name"],
                "position": player["position"],
                # Players move clubs mid-season, so take the team from the fixture itself
                "team_id": home if h["was_home"] else away,
                "opponent_id": h["opponent_team"],
            })
    return finalise(pd.DataFrame(rows))


def future_rows(bootstrap: dict, fixtures: list[dict], gws: list[int], season: str) -> pd.DataFrame:
    """Rows for fixtures not yet played. Outcomes are blank; the model fills in the rest."""
    players = players_frame(bootstrap)
    players = players[players["status"] != "u"]  # 'u' = left the club / unavailable for good
    upcoming = [f for f in fixtures if f.get("event") in gws and not f.get("finished")]

    rows = []
    for f in upcoming:
        for team, opp, home in ((f["team_h"], f["team_a"], True), (f["team_a"], f["team_h"], False)):
            squad = players[players["team_id"] == team]
            for pid, p in squad.iterrows():
                rows.append({
                    "season": season,
                    "gw": f["event"],
                    "fixture": f["id"],
                    "kickoff_time": f["kickoff_time"],
                    "player_id": pid,
                    "player_key": p["player_key"],
                    "name": p["name"],
                    "position": p["position"],
                    "team_id": team,
                    "opponent_id": opp,
                    "was_home": home,
                    "value": p["now_cost"],
                })
    return finalise(pd.DataFrame(rows))
