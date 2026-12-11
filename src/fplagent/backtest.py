"""Walk-forward backtest of the points model against two baselines.

For each test gameweek the model is trained only on matches that kicked off before
that gameweek began, then scored on what happened. Baselines:

  fpl_xp   FPL's own expected points for that gameweek (from the vaastav archive)
  form     the player's average points over his last six matches

Metrics are reported on "relevant" players only: anyone who started at least once in
his previous six matches. Scoring the 300 players who never get off the bench flatters
every method, because predicting zero for them is easy.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import Settings
from .model import PointsModel

log = logging.getLogger(__name__)

METHODS = ("model", "fpl_xp", "form")


def walk_forward(features: pd.DataFrame, test_season: str, settings: Settings,
                 first_gw: int = 4, last_gw: int | None = None) -> pd.DataFrame:
    """Fixture-level predictions for every test gameweek, from models that never saw it."""
    season = features[features["season"] == test_season]
    last_gw = last_gw or int(season["gw"].max())
    gw_start = season.groupby("gw")["kickoff_time"].min()

    preds = []
    for gw in range(first_gw, last_gw + 1, settings.retrain_every):
        cutoff = gw_start[gw]
        train = features[(features["kickoff_time"] < cutoff) & features["status"].notna()]
        block = season[season["gw"].between(gw, min(gw + settings.retrain_every - 1, last_gw))]
        log.info("GW %s-%s: training on %s rows", gw, block["gw"].max(), len(train))
        model = PointsModel(settings.random_state).fit(train)
        p = model.predict(block)
        preds.append(block[["season", "gw", "player_id", "player_key", "position", "total_points",
                            "started", "fpl_xp", "total_points_r6", "started_r6"]].join(p))
    return pd.concat(preds)


def to_gameweeks(fixture_preds: pd.DataFrame) -> pd.DataFrame:
    """Player-gameweek totals. Double gameweeks add up; blank gameweeks have no row."""
    g = fixture_preds.groupby(["season", "gw", "player_id"])
    out = g.agg(
        position=("position", "first"),
        actual=("total_points", "sum"),
        model=("xp", "sum"),
        model_q90=("pts_start_q90", "max"),
        fpl_xp=("fpl_xp", "first"),  # FPL's figure is already per gameweek
        form=("total_points_r6", "sum"),
        p_start=("p_start", "mean"),
        started=("started", "max"),
        started_r6=("started_r6", "first"),
    ).reset_index()
    out["relevant"] = out["started_r6"].fillna(0) > 0
    return out


def score(gw_preds: pd.DataFrame, top_k: int = 20) -> pd.DataFrame:
    """One row per gameweek per method."""
    rows = []
    for (season, gw), d in gw_preds[gw_preds["relevant"]].groupby(["season", "gw"]):
        best_actual = set(d.nlargest(top_k, "actual")["player_id"])
        brier = ((d["p_start"] - d["started"]) ** 2).mean()
        for m in METHODS:
            pred = d[m].fillna(d[m].median())
            err = pred - d["actual"]
            top = d.loc[pred.nlargest(top_k).index]
            rows.append({
                "season": season,
                "gw": gw,
                "method": m,
                "mae": err.abs().mean(),
                "rmse": np.sqrt((err**2).mean()),
                "spearman": spearmanr(pred, d["actual"]).statistic,
                f"top{top_k}_hit": len(best_actual & set(top["player_id"])) / top_k,
                # captain = highest prediction; what did he actually score?
                "captain_pts": d.loc[pred.idxmax(), "actual"],
                "n_players": len(d),
                # only the model has a start probability to score
                "brier_start": brier if m == "model" else np.nan,
            })
    return pd.DataFrame(rows)


def summary(scores: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in scores.columns if c not in ("season", "gw", "method", "n_players")]
    return scores.groupby("method")[cols].mean().loc[list(METHODS)].round(3)


def calibration(gw_preds: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Reliability table for P(start): when the model says 70%, does he start 70% of the time?"""
    d = gw_preds[gw_preds["started"].notna()].copy()
    d["bin"] = pd.cut(d["p_start"], np.linspace(0, 1, bins + 1), include_lowest=True)
    return d.groupby("bin", observed=True).agg(predicted=("p_start", "mean"),
                                               observed=("started", "mean"),
                                               n=("started", "size")).round(3)


def log_to_mlflow(settings: Settings, test_season: str, summ: pd.DataFrame) -> None:
    try:
        import mlflow
    except ImportError:
        log.info("mlflow not installed; skipping tracking")
        return
    mlflow.set_experiment("fpl-points-model")
    with mlflow.start_run(run_name=f"backtest-{test_season}"):
        mlflow.log_params({"test_season": test_season, "retrain_every": settings.retrain_every,
                           "history_seasons": ",".join(settings.history_seasons)})
        for method, row in summ.iterrows():
            for metric, value in row.items():
                if pd.notna(value):
                    mlflow.log_metric(f"{method}_{metric}", float(value))
