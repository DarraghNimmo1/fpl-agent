"""Walk-forward backtest of the points model against two baselines.

For each test gameweek the model is trained only on matches that kicked off before
that gameweek began, then scored on what happened. Baselines:

  form     the player's average points over his last six matches
  fpl_xp   FPL's expected points as stored in the vaastav archive. Reported, but NOT a
           fair baseline: `leak_check` shows it knows things about the match it's
           predicting (it was saved after the gameweek, when FPL's form-based number
           already included that week's points). For a clean FPL comparison, use the
           ep_next values in our own pre-deadline snapshots.

Metrics are reported on "relevant" players only: anyone who started at least once in
his previous six matches. Scoring the 300 players who never get off the bench flatters
every method, because predicting zero for them is easy.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from scipy.stats import ConstantInputWarning, spearmanr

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
                            "minutes", "started", "clean_sheets", "goals_scored", "fpl_xp",
                            "total_points_r6", "started_r6"]].join(p))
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
    warnings.filterwarnings("ignore", category=ConstantInputWarning)
    rows = []
    for (season, gw), d in gw_preds[gw_preds["relevant"]].groupby(["season", "gw"]):
        best_actual = set(d.nlargest(top_k, "actual")["player_id"])
        brier = ((d["p_start"] - d["started"]) ** 2).mean()
        for m in METHODS:
            if d[m].nunique() <= 1:
                # the archive's FPL xP column is all zeros for most of 2025-26
                continue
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
    """Mean of each metric per method, with how many gameweeks each method covers."""
    cols = [c for c in scores.columns if c not in ("season", "gw", "method", "n_players")]
    out = scores.groupby("method")[cols].mean()
    out["n_gws"] = scores.groupby("method")["gw"].nunique()
    return out.reindex([m for m in METHODS if m in out.index]).round(3)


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


def leak_check(fixture_preds: pd.DataFrame, columns=("xp", "fpl_xp")) -> pd.DataFrame:
    """
    A forecast made before kickoff can't know whether a defender keeps a clean sheet or
    an attacker scores, beyond what the fixture already suggests. So compare its mean
    for players who did vs didn't, among those who played the full match. A pre-match
    model shows a small gap; a number recorded after the match shows a big one.
    """
    d = fixture_preds
    defs = d[(d["position"] == "DEF") & (d["minutes"] >= 90)]
    atts = d[d["position"].isin(["MID", "FWD"]) & (d["minutes"] >= 60)]
    rows = []
    for col in columns:
        cs = defs.groupby("clean_sheets")[col].mean()
        sc = atts.groupby(atts["goals_scored"] > 0)[col].mean()
        rows.append({
            "forecast": col,
            "DEF gap, clean sheet vs not": cs.get(1, np.nan) - cs.get(0, np.nan),
            "MID/FWD ratio, scored vs not": sc.get(True, np.nan) / sc.get(False, np.nan),
        })
    return pd.DataFrame(rows).set_index("forecast").round(2)
