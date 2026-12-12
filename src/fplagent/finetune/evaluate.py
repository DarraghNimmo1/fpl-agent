"""Does reading the news beat the stats model at predicting who starts?

Compared on the same held-out player-gameweeks (every player some article wrote about
before the deadline):

  stats          P(start) from the points model, which never saw the text
  base LLM       Llama 3.2 3B as-is, asked the same question
  fine-tuned     the QLoRA model
  stats + LLM    a two-input logistic regression on the logits of both, fitted on the
                 validation weeks only, then applied to the test weeks

Scores are Brier (mean squared error of the probability) and log loss on "did he start",
lower is better for both.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def load_preds(results_dir: Path, kind: str, part: str) -> pd.DataFrame:
    rows = [json.loads(line) for line in (results_dir / f"preds_{kind}_{part}.jsonl").read_text().splitlines()]
    df = pd.DataFrame(rows)
    # one row per player-gameweek: average over the articles that mentioned him
    return df.groupby(["season", "gw", "player_id", "label"], as_index=False)["p_start"].mean()


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {"brier": float(np.mean((p - y) ** 2)),
            "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "n": len(y)}


def compare(results_dir: Path, stats: pd.DataFrame) -> pd.DataFrame:
    """stats: season, gw, player_id, p_start_stats (from the walk-forward points model)."""
    out = {}
    frames = {}
    for part in ("valid", "test"):
        base = load_preds(results_dir, "base", part).rename(columns={"p_start": "p_base"})
        tuned = load_preds(results_dir, "tuned", part).rename(columns={"p_start": "p_tuned"})
        df = base.merge(tuned, on=["season", "gw", "player_id", "label"]).merge(
            stats, on=["season", "gw", "player_id"], how="inner")
        df["y"] = (df["label"] == "start").astype(int)
        frames[part] = df

    stack = LogisticRegression(C=1.0)
    v = frames["valid"]
    stack.fit(np.column_stack([_logit(v["p_start_stats"]), _logit(v["p_tuned"])]), v["y"])
    t = frames["test"]
    t["p_stack"] = stack.predict_proba(np.column_stack([_logit(t["p_start_stats"]),
                                                        _logit(t["p_tuned"])]))[:, 1]
    for name, col in (("stats", "p_start_stats"), ("base LLM", "p_base"),
                      ("fine-tuned LLM", "p_tuned"), ("stats + fine-tuned", "p_stack")):
        out[name] = scores(t["y"].to_numpy(), t[col].to_numpy())
    res = pd.DataFrame(out).T
    res["base_rate_brier"] = float(np.mean((t["y"].mean() - t["y"]) ** 2))
    return res.round(4)


def cv_stack(df: pd.DataFrame, llm_col: str = "p_tuned", stats_col: str = "p_start_stats",
             unsure: tuple[float, float] = (0.15, 0.85)) -> pd.DataFrame:
    """Leave-one-gameweek-out version of the stack, over valid + test together.

    With only ~10 gameweeks the single valid/test split is noisy, so each gameweek is
    scored by a stack fitted on all the others. Also reports the slice where the stats
    model is unsure, which is where news should matter most.
    """
    df = df.copy()
    df["y"] = (df["label"] == "start").astype(int)
    x = np.column_stack([_logit(df[stats_col]), _logit(df[llm_col])])
    df["p_cv"] = np.nan
    for gw in df["gw"].unique():
        held = (df["gw"] == gw).to_numpy()
        m = LogisticRegression(C=1.0).fit(x[~held], df.loc[~held, "y"])
        df.loc[held, "p_cv"] = m.predict_proba(x[held])[:, 1]
    rows = {}
    for name, mask in (("all", np.ones(len(df), bool)),
                       ("stats unsure", df[stats_col].between(*unsure).to_numpy())):
        sub = df[mask]
        for label, col in (("stats", stats_col), ("fine-tuned LLM", llm_col),
                           ("stats + fine-tuned (CV)", "p_cv")):
            rows[(name, label)] = scores(sub["y"].to_numpy(), sub[col].to_numpy())
    return pd.DataFrame(rows).T.round(4)


def headline(res: pd.DataFrame) -> str:
    s, b = res.loc["stats", "brier"], res.loc["stats + fine-tuned", "brier"]
    change = 100 * (s - b) / s if s else math.nan
    return f"Adding the fine-tuned news reader changes the start-prediction Brier score by {change:+.1f}%"
