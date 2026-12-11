"""Expected points, split into "will he play?" and "what does he score if he does?".

    xP = P(start) * E[points | start] + P(sub) * E[points | sub]

Keeping the two halves apart is the point of the whole project. Stats models are good
at the second half and weak at the first, and the first half is exactly what press
conferences and injury news tell you about. The news layer (availability.py) adjusts
P(start) and P(sub) and leaves the points-if-he-plays part alone.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .features import feature_columns

STATUS_NONE, STATUS_SUB, STATUS_START = 0, 1, 2


def expected_points(p_start, p_sub, pts_start, pts_sub):
    return p_start * pts_start + p_sub * pts_sub


class PointsModel:
    def __init__(self, random_state: int = 7):
        self.random_state = random_state
        self.features = feature_columns()
        common = {
            "learning_rate": 0.06,
            "max_iter": 300,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 40,
            "l2_regularization": 1.0,
            "categorical_features": ["position_code"],
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 20,
            "random_state": random_state,
        }
        self.status_clf = HistGradientBoostingClassifier(**common)
        self.points_if_start = HistGradientBoostingRegressor(loss="squared_error", **common)
        # Upside for captaincy: a 90th-percentile haul matters more than the mean there
        self.points_q90 = HistGradientBoostingRegressor(loss="quantile", quantile=0.9, **common)
        self.points_if_sub: dict[str, float] = {}
        self.minutes_if: dict[int, float] = {}

    def fit(self, frame: pd.DataFrame) -> PointsModel:
        train = frame[frame["status"].notna()]
        # e.g. defensive contributions only exist from 2025-26; a column with no values
        # at all in the training window can't be binned, so leave it out of this fit
        self.features = [c for c in feature_columns() if train[c].notna().any()]
        X = train[self.features]
        status = train["status"].astype(int)
        self.status_clf.fit(X, status)

        starters = status == STATUS_START
        self.points_if_start.fit(X[starters], train.loc[starters, "total_points"])
        self.points_q90.fit(X[starters], train.loc[starters, "total_points"])

        subs = train[status == STATUS_SUB]
        self.points_if_sub = subs.groupby("position")["total_points"].mean().to_dict()
        self.minutes_if = train.groupby(status)["minutes"].mean().to_dict()
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        X = frame[self.features]
        proba = self.status_clf.predict_proba(X)
        classes = list(self.status_clf.classes_)

        def col(label):
            return proba[:, classes.index(label)] if label in classes else np.zeros(len(X))

        out = pd.DataFrame(index=frame.index)
        out["p_start"] = col(STATUS_START)
        out["p_sub"] = col(STATUS_SUB)
        out["pts_start"] = self.points_if_start.predict(X)
        out["pts_start_q90"] = np.maximum(self.points_q90.predict(X), out["pts_start"])
        out["pts_sub"] = frame["position"].map(self.points_if_sub).fillna(1.0).to_numpy()
        out["xp"] = expected_points(out["p_start"], out["p_sub"], out["pts_start"], out["pts_sub"])
        out["xmins"] = (out["p_start"] * self.minutes_if.get(STATUS_START, 85)
                        + out["p_sub"] * self.minutes_if.get(STATUS_SUB, 20))
        return out

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> PointsModel:
        return joblib.load(path)


def per_gameweek(rows: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """Sum fixture-level predictions to player-gameweek (double gameweeks count twice)."""
    df = rows[["season", "gw", "player_id", "player_key", "name", "position", "team_id",
               "value"]].join(preds)
    df["xp_q90"] = df["p_start"] * df["pts_start_q90"] + df["p_sub"] * df["pts_sub"]
    agg = {"xp": "sum", "xp_q90": "sum", "xmins": "sum", "p_start": "mean", "p_sub": "mean",
           "player_key": "first", "name": "first", "position": "first", "team_id": "first",
           "value": "first"}
    out = df.groupby(["season", "gw", "player_id"], as_index=False).agg(agg)
    out["n_fixtures"] = df.groupby(["season", "gw", "player_id"]).size().to_numpy()
    return out
