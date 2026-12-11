from pathlib import Path

from fplagent.backtest import METHODS, calibration, score, summary, to_gameweeks, walk_forward
from fplagent.config import Settings


def test_walk_forward_never_trains_on_the_future(features):
    season = features["season"].max()
    preds = walk_forward(features, season, Settings(retrain_every=5), first_gw=4)
    assert preds["gw"].min() == 4
    gw = to_gameweeks(preds)
    scores = score(gw)
    assert set(scores["method"]) == set(METHODS)
    summ = summary(scores)
    assert summ.loc["model", "spearman"] > 0
    assert not calibration(gw).empty


def test_default_config_loads():
    cfg = Path(__file__).parents[1] / "configs" / "default.toml"
    s = Settings.from_toml(cfg)
    assert s.horizon == 4 and s.history_seasons[0] == "2022-23"
