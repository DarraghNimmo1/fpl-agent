import numpy as np
import pandas as pd

from fplagent.data.schema import OUTCOME_COLS
from fplagent.features import build_features, feature_columns


def test_a_match_never_sees_its_own_result(matches):
    season = matches["season"].max()
    row = matches[(matches["season"] == season) & (matches["gw"] == 8) & (matches["minutes"] == 90)].index[0]
    before = build_features(matches).loc[row, feature_columns()]

    changed = matches.copy()
    changed.loc[row, ["total_points", "minutes", "expected_goals", "bps"]] = [25, 1, 3.0, 99]
    same_match = (changed["fixture"] == changed.at[row, "fixture"]) & (changed["season"] == season)
    changed.loc[same_match, ["team_h_score", "team_a_score"]] = [9, 9]
    after = build_features(changed).loc[row, feature_columns()]

    pd.testing.assert_series_equal(before, after, check_names=False)


def test_the_next_match_does_see_it(matches):
    season = matches["season"].max()
    key = matches[(matches["season"] == season) & (matches["gw"] == 8)]["player_key"].iloc[0]
    rows = matches[(matches["player_key"] == key)].sort_values("kickoff_time")
    this_row, next_row = rows.index[-6], rows.index[-5]

    changed = matches.copy()
    changed.loc[this_row, "total_points"] = 25
    a = build_features(matches).at[next_row, "total_points_r3"]
    b = build_features(changed).at[next_row, "total_points_r3"]
    assert b > a


def test_future_rows_carry_current_form(matches):
    season = matches["season"].max()
    future = (matches["season"] == season) & (matches["gw"] >= 12)
    blanked = matches.copy()
    blanked.loc[future, OUTCOME_COLS] = np.nan
    feats = build_features(blanked)
    fut = feats[future]
    key = fut["player_key"].iloc[0]
    rows = fut[fut["player_key"] == key]
    assert len(rows) == 3
    assert rows["total_points_r6"].nunique() == 1  # gw 12, 13, 14 all use form as of gw 11
    assert rows["status"].isna().all()


def test_outcome_flags(features):
    played = features[features["minutes"].notna()]
    assert set(played["status"].unique()) <= {0, 1, 2}
    assert (played.loc[played["status"] == 2, "minutes"] > 0).all()
    assert (played.loc[played["status"] == 0, "minutes"] == 0).all()
