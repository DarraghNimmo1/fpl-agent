"""Features for each player-fixture row, using only what was known before kickoff.

Every player stat is shifted by one match before any rolling window touches it, and
team strength is joined "as of" the last fixture strictly before kickoff. The test
suite checks this by changing a match's outcome and making sure that match's own
features don't move.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data.schema import POSITIONS

PLAYER_STATS = [
    "minutes",
    "started",
    "played",
    "total_points",
    "expected_goals",
    "expected_assists",
    "expected_goals_conceded",
    "bps",
    "ict_index",
    "defensive_contribution",
]
WINDOWS = (3, 6, 12)
TEAM_STATS = ["goals_for", "goals_against", "xg_for", "xg_against"]
TEAM_WINDOW = 10
# Six games of xG is a noisy read on a team, so strength is shrunk toward the league
# average as if we'd also seen TEAM_PRIOR_GAMES perfectly average matches.
TEAM_PRIOR_GAMES = 4


def add_outcome_flags(df: pd.DataFrame) -> pd.DataFrame:
    """started / played / status. Left blank for fixtures that haven't happened."""
    df = df.copy()
    known = df["minutes"].notna()
    # `starts` only exists from 2022-23; 60+ minutes is a decent stand-in before that
    proxy = (df["minutes"] >= 60).astype(float)
    started = df["starts"].where(df["starts"].notna(), proxy).clip(0, 1)
    df["started"] = started.where(known)
    df["played"] = (df["minutes"] > 0).astype(float).where(known)
    # 0 = didn't play, 1 = came off the bench, 2 = started
    status = np.where(df["started"] == 1, 2, np.where(df["played"] == 1, 1, 0))
    df["status"] = pd.Series(status, index=df.index).astype(float).where(known)
    return df


def _player_form(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["player_key", "kickoff_time", "fixture"])
    keys = df["player_key"]
    out = pd.DataFrame(index=df.index)
    for col in PLAYER_STATS:
        prev = df[col].groupby(keys).shift(1)
        grouped = prev.groupby(keys)
        for w in WINDOWS:
            out[f"{col}_r{w}"] = grouped.rolling(w, min_periods=1).mean().droplevel(0)
        if col in ("minutes", "started"):
            out[f"{col}_last"] = prev

    prev_kick = df["kickoff_time"].groupby(keys).shift(1)
    out["days_since_last"] = (df["kickoff_time"] - prev_kick).dt.total_seconds() / 86400
    out["n_prev_matches"] = df.groupby(keys).cumcount()
    out["selected_prev"] = np.log1p(df["selected"].groupby(keys).shift(1))
    out["transfers_prev"] = (df["transfers_balance"].groupby(keys).shift(1)
                             / (df["selected"].groupby(keys).shift(1) + 1e4))

    # Fixtures more than one week out have no "previous match" yet, so give every future
    # row the form a player had going into his next fixture.
    future = df["minutes"].isna()
    if future.any():
        out.loc[future] = out[future].groupby(keys[future]).transform("first")
    return out


def team_states(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling team strength after each played fixture, one row per team per fixture."""
    played = df[df["minutes"].notna()]
    tf = played.groupby(["season", "fixture", "team_id"], as_index=False).agg(
        kickoff_time=("kickoff_time", "first"),
        opponent_id=("opponent_id", "first"),
        was_home=("was_home", "first"),
        team_h_score=("team_h_score", "first"),
        team_a_score=("team_a_score", "first"),
        xg_for=("expected_goals", "sum"),
    )
    home = tf["was_home"].astype(bool)
    tf["goals_for"] = np.where(home, tf["team_h_score"], tf["team_a_score"])
    tf["goals_against"] = np.where(home, tf["team_a_score"], tf["team_h_score"])
    opp = tf[["season", "fixture", "team_id", "xg_for"]].rename(
        columns={"team_id": "opponent_id", "xg_for": "xg_against"}
    )
    tf = tf.merge(opp, on=["season", "fixture", "opponent_id"], how="left")
    tf = tf.sort_values("kickoff_time")
    grouped = tf.groupby(["season", "team_id"])
    n = grouped.cumcount().clip(upper=TEAM_WINDOW - 1) + 1
    for col in TEAM_STATS:
        prior = _season_prior(tf, col)
        total = grouped[col].transform(lambda s: s.rolling(TEAM_WINDOW, min_periods=1).sum())
        tf[f"team_{col}"] = (total + TEAM_PRIOR_GAMES * prior) / (n + TEAM_PRIOR_GAMES)
    keep = ["season", "team_id", "kickoff_time"] + [f"team_{c}" for c in TEAM_STATS]
    return tf[keep].sort_values("kickoff_time").reset_index(drop=True)


def _season_prior(tf: pd.DataFrame, col: str) -> pd.Series:
    """League average from earlier seasons only (the first season has to use its own)."""
    by_season = tf.groupby("season")[col].mean().sort_index()
    earlier = by_season.expanding().mean().shift(1).fillna(by_season.iloc[0])
    return tf["season"].map(earlier)


def _attach_team_strength(df: pd.DataFrame, states: pd.DataFrame) -> pd.DataFrame:
    team_cols = [f"team_{c}" for c in TEAM_STATS]
    left = df[["season", "team_id", "opponent_id", "kickoff_time"]].copy()
    left["_row"] = np.arange(len(left))
    left = left.sort_values("kickoff_time")

    own = pd.merge_asof(left, states, on="kickoff_time", by=["season", "team_id"],
                        allow_exact_matches=False)
    opp_states = states.rename(columns={"team_id": "opponent_id",
                                        **{c: c.replace("team_", "opp_") for c in team_cols}})
    both = pd.merge_asof(own.sort_values("kickoff_time"), opp_states, on="kickoff_time",
                         by=["season", "opponent_id"], allow_exact_matches=False)
    both = both.sort_values("_row")

    out = pd.DataFrame(index=df.index)
    for col in team_cols:
        prior = states[col].mean()  # only used before a team's first match of the season
        opp_col = col.replace("team_", "opp_")
        out[col] = both[col].fillna(prior).to_numpy()
        out[opp_col] = both[opp_col].fillna(prior).to_numpy()
    # the two numbers that matter most for attackers and defenders respectively:
    # how much we create plus how much they usually let in, and the reverse
    out["attack_vs_defence"] = out["team_xg_for"] + out["opp_xg_against"]
    out["defence_vs_attack"] = out["team_xg_against"] + out["opp_xg_for"]
    return out


def build_features(matches: pd.DataFrame) -> pd.DataFrame:
    """matches (common schema) -> same rows plus feature and target columns."""
    df = add_outcome_flags(matches)
    form = _player_form(df)
    team = _attach_team_strength(df, team_states(df))
    out = pd.concat([df, form, team], axis=1)
    out["is_home"] = out["was_home"].astype(float)
    out["price"] = out["value"] / 10
    out["position_code"] = out["position"].map({p: i for i, p in enumerate(POSITIONS)})
    return out


def feature_columns() -> list[str]:
    cols = [f"{c}_r{w}" for c in PLAYER_STATS for w in WINDOWS]
    cols += ["minutes_last", "started_last", "days_since_last", "n_prev_matches",
             "selected_prev", "transfers_prev"]
    cols += [f"team_{c}" for c in TEAM_STATS] + [f"opp_{c}" for c in TEAM_STATS]
    cols += ["attack_vs_defence", "defence_vs_attack", "is_home", "price", "position_code"]
    return cols
