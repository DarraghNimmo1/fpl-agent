"""Turn team news into changes to P(start) and P(sub).

Two inputs feed this:

1. FPL's own flags (status + chance_of_playing_next_round). Treated as a ceiling on the
   chance of playing at all: a 25% flag means at most a 25% chance of minutes.
2. Claims pulled out of press conferences, articles and podcasts by the LLM, e.g.
   "Saka trained fully on Thursday" -> FIT, confidence 0.8. Each claim type implies a
   chance of starting and a chance of playing at all. Claims fade with age and are
   blended with the model in log-odds, so one weak rumour nudges the numbers and several
   strong, recent ones move them a lot.

The claim -> probability table below is a starting guess. Once a few weeks of claims
and team sheets have been collected, `fit_claim_table` replaces it with observed rates,
and source weights can be fitted the same way.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .model import expected_points


class ClaimType(str, Enum):
    OUT = "out"  # ruled out, suspended, not in the squad
    DOUBT = "doubt"  # touch and go, late fitness test
    FIT = "fit"  # back in training, available
    EXPECTED_START = "expected_start"  # named in predicted XI, manager says he'll start
    ROTATION_RISK = "rotation_risk"  # cup game midweek, likely rested
    MINUTES_MANAGED = "minutes_managed"  # back from injury, likely a cameo


# (P(start), P(any minutes)) implied by each claim
DEFAULT_TABLE = {
    ClaimType.OUT: (0.01, 0.02),
    ClaimType.DOUBT: (0.40, 0.55),
    ClaimType.FIT: (0.70, 0.85),
    ClaimType.EXPECTED_START: (0.88, 0.95),
    ClaimType.ROTATION_RISK: (0.40, 0.70),
    ClaimType.MINUTES_MANAGED: (0.20, 0.75),
}


class Claim(BaseModel):
    player_id: int
    claim: ClaimType
    confidence: float = Field(ge=0, le=1, description="How sure the source sounds, 0-1")
    source: str
    published_at: datetime
    evidence: str = Field("", max_length=300, description="Short paraphrase for the briefing")


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fpl_flag_ceiling(status: str | None, chance: float | None) -> float:
    """FPL status codes: a available, d doubtful, i injured, s suspended, u unavailable, n not eligible."""
    if status in ("i", "s", "u", "n"):
        return 0.0 if chance is None or pd.isna(chance) else chance / 100
    if status == "d":
        return 0.5 if chance is None or pd.isna(chance) else chance / 100
    return 1.0


def claim_weight(claim: Claim, now: datetime, half_life_hours: float,
                 source_weight: dict[str, float] | None = None) -> float:
    age_h = max((now - claim.published_at).total_seconds() / 3600, 0.0)
    recency = 0.5 ** (age_h / half_life_hours)
    trust = (source_weight or {}).get(claim.source, 1.0)
    return float(np.clip(claim.confidence * recency * trust, 0, 1))


def adjust(preds: pd.DataFrame, players: pd.DataFrame, claims: list[Claim], now: datetime,
           half_life_hours: float = 48, source_weight: dict[str, float] | None = None,
           claim_table: dict[ClaimType, tuple[float, float]] | None = None) -> pd.DataFrame:
    """
    preds    one row per player-fixture for the next gameweek, with columns player_id,
             p_start, p_sub, pts_start, pts_sub
    players  index player_id; status, chance_of_playing_next_round
    Returns preds with adjusted probabilities, a new xp, and the evidence used.
    """
    table = claim_table or DEFAULT_TABLE
    out = preds.copy()
    out["p_start_model"] = out["p_start"]
    out["p_sub_model"] = out["p_sub"]
    out["evidence"] = ""

    by_player: dict[int, list[Claim]] = {}
    for c in claims:
        by_player.setdefault(c.player_id, []).append(c)

    for pid, items in by_player.items():
        rows = out.index[out["player_id"] == pid]
        if rows.empty:
            continue
        items = sorted(items, key=lambda c: c.published_at)
        weights = [claim_weight(c, now, half_life_hours, source_weight) for c in items]
        notes = " | ".join(f"{c.source}: {c.evidence or c.claim.value}" for c in items)
        for row in rows:
            z_start = _logit(out.at[row, "p_start"])
            z_play = _logit(out.at[row, "p_start"] + out.at[row, "p_sub"])
            for c, w in zip(items, weights):
                target_start, target_play = table[c.claim]
                # move w of the way from the current estimate toward what the claim implies
                z_start += w * (_logit(target_start) - z_start)
                z_play += w * (_logit(target_play) - z_play)
            p_start = float(_sigmoid(z_start))
            p_play = max(float(_sigmoid(z_play)), p_start)
            out.at[row, "p_start"] = p_start
            out.at[row, "p_sub"] = p_play - p_start
            out.at[row, "evidence"] = notes

    flags = players.reindex(out["player_id"].to_numpy())
    ceiling = np.array([
        fpl_flag_ceiling(s, ch)
        for s, ch in zip(flags.get("status", pd.Series([None] * len(flags))),
                         flags.get("chance_of_playing_next_round", pd.Series([None] * len(flags))))
    ])
    play = (out["p_start"] + out["p_sub"]).to_numpy()
    scale = np.where(play > ceiling, ceiling / np.where(play > 0, play, 1), 1.0)
    out["p_start"] = out["p_start"] * scale
    out["p_sub"] = out["p_sub"] * scale
    out["fpl_ceiling"] = ceiling
    out["xp"] = expected_points(out["p_start"], out["p_sub"], out["pts_start"], out["pts_sub"])
    return out


def fit_claim_table(history: pd.DataFrame, prior_n: int = 20) -> dict[ClaimType, tuple[float, float]]:
    """
    history: one row per claim with columns claim (ClaimType value), started and played
    (0/1), i.e. what the claim said and what then happened. Uses observed rates, pulled
    toward the defaults when a claim type has few examples.
    """
    table = dict(DEFAULT_TABLE)
    for ctype, grp in history.groupby("claim"):
        key = ClaimType(ctype)
        prior_start, prior_play = DEFAULT_TABLE[key]
        n = len(grp)
        start = (grp["started"].sum() + prior_n * prior_start) / (n + prior_n)
        play = (grp["played"].sum() + prior_n * prior_play) / (n + prior_n)
        table[key] = (float(start), float(max(play, start)))
    return table
