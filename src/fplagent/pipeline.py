"""Glue: matches in, expected points per player per gameweek out."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from .availability import Claim, adjust
from .config import Settings
from .features import build_features
from .model import PointsModel


@dataclass
class Forecast:
    xp: pd.DataFrame  # index player_id, one column per gameweek
    captain_xp: pd.DataFrame  # what the armband adds; same shape
    fixtures: pd.DataFrame  # fixture-level rows for the horizon, with predictions
    model: PointsModel


def forecast(played: pd.DataFrame, upcoming: pd.DataFrame, settings: Settings,
             players: pd.DataFrame | None = None, claims: list[Claim] | None = None,
             now: datetime | None = None, model: PointsModel | None = None,
             news: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
             use_news: bool = False) -> Forecast:
    """
    played    every finished match we know about (past seasons + this season so far)
    upcoming  fixtures in the planning horizon, outcomes blank
    players   current FPL player table (status flags) for the news adjustment
    claims    team-news claims from the LLM layer
    news      the fine-tuned news reader: takes next gameweek's rows, returns
              p_start_news / p_sub_news for the players it read about
    use_news  if False the reader's numbers are kept for the email but not used
    """
    rows = pd.concat([played.assign(_future=False), upcoming.assign(_future=True)],
                     ignore_index=True)
    feats = build_features(rows)
    if model is None:
        model = PointsModel(settings.random_state).fit(feats[~feats["_future"]])

    fut = feats[feats["_future"]].copy()
    preds = model.predict(fut)
    fut = fut.join(preds)

    next_gw = int(fut["gw"].min())
    fut["p_start_stats"] = fut["p_start"]
    if news is not None:
        upd = news(fut[fut["gw"] == next_gw])
        for col in upd.columns:
            fut.loc[upd.index, col] = upd[col]
        if use_news and len(upd):
            fut.loc[upd.index, "p_start"] = upd["p_start_news"].astype(float)
            fut.loc[upd.index, "p_sub"] = upd["p_sub_news"].astype(float)
            fut.loc[upd.index, "xp"] = (fut.loc[upd.index, "p_start"] * fut.loc[upd.index, "pts_start"]
                                        + fut.loc[upd.index, "p_sub"] * fut.loc[upd.index, "pts_sub"])
    if players is not None:
        nxt = fut[fut["gw"] == next_gw]
        adjusted = adjust(nxt, players, claims or [], now or datetime.now(nxt["kickoff_time"].iloc[0].tz))
        for col in ("p_start", "p_sub", "xp", "evidence", "p_start_model", "fpl_ceiling"):
            fut.loc[adjusted.index, col] = adjusted[col]

    fut["xp_q90"] = fut["p_start"] * fut["pts_start_q90"] + fut["p_sub"] * fut["pts_sub"]
    # captaincy: mostly the mean, nudged toward upside
    fut["cap_xp"] = 0.8 * fut["xp"] + 0.2 * fut["xp_q90"]
    xp = fut.pivot_table(index="player_id", columns="gw", values="xp", aggfunc="sum", fill_value=0)
    cap = fut.pivot_table(index="player_id", columns="gw", values="cap_xp", aggfunc="sum",
                          fill_value=0)
    return Forecast(xp=xp, captain_xp=cap, fixtures=fut, model=model)
