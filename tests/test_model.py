import numpy as np

from fplagent.model import PointsModel, per_gameweek


def test_model_outputs_are_sane(features):
    season = features["season"].max()
    train = features[features["season"] < season]
    test = features[features["season"] == season]
    model = PointsModel().fit(train)
    p = model.predict(test)

    assert p["p_start"].between(0, 1).all()
    assert (p["p_start"] + p["p_sub"] <= 1 + 1e-9).all()
    assert (p["pts_start_q90"] >= p["pts_start"]).all()
    # it should at least know who plays
    assert np.corrcoef(p["xp"], test["total_points"])[0, 1] > 0.25
    assert np.corrcoef(p["p_start"], test["started"])[0, 1] > 0.5


def test_per_gameweek_sums_fixtures(features):
    season = features["season"].max()
    model = PointsModel().fit(features[features["season"] < season])
    rows = features[(features["season"] == season) & (features["gw"] == 3)]
    gw = per_gameweek(rows, model.predict(rows))
    assert len(gw) == rows["player_id"].nunique()
    assert np.isclose(gw["xp"].sum(), model.predict(rows)["xp"].sum())
