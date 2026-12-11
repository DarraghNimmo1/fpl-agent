"""One table shape for every source of match data.

Past seasons (vaastav archive), this season (FPL element-summary endpoint) and the
simulator all end up as one row per player per fixture with these columns. Future
fixtures use the same shape with the outcome columns left empty.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

POSITION_ALIASES = {"GK": "GKP", "GKP": "GKP", "DEF": "DEF", "MID": "MID", "FWD": "FWD"}
ELEMENT_TYPE_TO_POSITION = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
POSITIONS = ("GKP", "DEF", "MID", "FWD")

ID_COLS = [
    "season",
    "gw",
    "fixture",
    "kickoff_time",
    "player_id",
    "player_key",
    "name",
    "position",
    "team_id",
    "opponent_id",
    "was_home",
]

# Things that happened in the match. Empty for fixtures not yet played.
OUTCOME_COLS = [
    "minutes",
    "starts",
    "total_points",
    "goals_scored",
    "assists",
    "clean_sheets",
    "goals_conceded",
    "bonus",
    "bps",
    "saves",
    "yellow_cards",
    "red_cards",
    "expected_goals",
    "expected_assists",
    "expected_goals_conceded",
    "defensive_contribution",
    "influence",
    "creativity",
    "threat",
    "ict_index",
    "team_h_score",
    "team_a_score",
]

# Known before kickoff (or close to it).
MARKET_COLS = ["value", "selected", "transfers_balance", "fpl_xp"]

COLUMNS = ID_COLS + OUTCOME_COLS + MARKET_COLS


def player_key(name: str) -> str:
    """Name-based key so a player can be followed across seasons (FPL ids reset every summer)."""
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def normalise_position(value) -> str | float:
    if isinstance(value, (int, np.integer)):
        return ELEMENT_TYPE_TO_POSITION.get(int(value), np.nan)
    return POSITION_ALIASES.get(str(value).upper(), np.nan)


def finalise(df: pd.DataFrame) -> pd.DataFrame:
    """Add missing columns, fix types, drop anything that isn't a footballer."""
    df = df.copy()
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    df["position"] = df["position"].map(normalise_position)
    df = df[df["position"].isin(POSITIONS)]  # drops 2024-25 assistant managers

    num_cols = OUTCOME_COLS + MARKET_COLS + ["gw", "fixture", "player_id", "team_id", "opponent_id"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["was_home"] = df["was_home"].map(_to_bool)
    df["kickoff_time"] = pd.to_datetime(df["kickoff_time"], utc=True, errors="coerce")
    df["season"] = df["season"].astype(str)
    df["player_key"] = df["player_key"].astype(str)

    df = df.dropna(subset=["kickoff_time", "team_id", "opponent_id", "gw"])
    df = df.sort_values(["kickoff_time", "fixture", "player_key"]).reset_index(drop=True)
    return df[COLUMNS]


def _to_bool(value) -> bool | float:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    if pd.isna(value):
        return np.nan
    return bool(value)
