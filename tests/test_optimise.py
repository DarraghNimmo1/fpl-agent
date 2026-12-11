import numpy as np
import pandas as pd
import pytest

from fplagent.config import Settings
from fplagent.optimise import MAX_PER_CLUB, SQUAD_QUOTA, XI_LIMITS, SquadState, plan_transfers

SETTINGS = Settings(horizon=3, pool_per_position=25, max_transfers_per_gw=2, max_hits_per_gw=1)
HOUSE_RULES = Settings(horizon=3, pool_per_position=25)  # 1 transfer a week, no hits


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(1)
    n = 300
    players = pd.DataFrame({
        "position": rng.choice(["GKP", "DEF", "MID", "FWD"], n, p=[0.1, 0.33, 0.4, 0.17]),
        "team_id": rng.integers(1, 21, n),
        "now_cost": rng.integers(40, 130, n),
    }, index=np.arange(1, n + 1))
    xp = pd.DataFrame({gw: np.clip(players["now_cost"] / 20 + rng.normal(0, 1, n), 0, None)
                       for gw in (10, 11, 12)}, index=players.index)
    start = plan_transfers(players, xp[[10]], SquadState([], 1000, 1), SETTINGS)[0]
    return players, xp, start


def squad_after(start, plans, k):
    squad = set(start)
    for w in plans[: k + 1]:
        squad = (squad - set(w.sell)) | set(w.buy)
    return squad


def check_rules(players, squad, week):
    sq = players.loc[list(squad)]
    assert len(sq) == 15
    assert sq["position"].value_counts().to_dict() == SQUAD_QUOTA
    assert sq["team_id"].value_counts().max() <= MAX_PER_CLUB
    xi = players.loc[week.xi]
    assert len(xi) == 11 and set(week.xi) <= squad
    for pos, (lo, hi) in XI_LIMITS.items():
        assert lo <= (xi["position"] == pos).sum() <= hi
    assert week.captain in week.xi and week.vice in week.xi and week.captain != week.vice
    assert len(week.bench) == 4 and players.at[week.bench[0], "position"] == "GKP"
    assert week.bank_after >= 0


def test_squad_from_scratch_is_legal(market):
    players, _, start = market
    check_rules(players, set(start.buy), start)


def test_plan_obeys_rules_every_week(market):
    players, xp, start = market
    state = SquadState(start.buy, start.bank_after, free_transfers=1)
    plans = plan_transfers(players, xp, state, SETTINGS)
    for k, week in enumerate(plans):
        check_rules(players, squad_after(start.buy, plans, k), week)


def test_no_hit_for_a_small_gain(market):
    players, xp, start = market
    xp = xp.copy()
    state = SquadState(start.buy, start.bank_after, free_transfers=0)
    plans = plan_transfers(players, xp[[10]], state, SETTINGS)
    assert plans[0].hits == 0 and plans[0].buy == []


def test_takes_a_hit_when_it_pays(market):
    players, xp, start = market
    xp = xp.copy()
    cheap_mid = players[(players["position"] == "MID") & ~players.index.isin(start.buy)]
    star = cheap_mid["now_cost"].idxmin()
    xp.loc[star] = 30
    state = SquadState(start.buy, start.bank_after, free_transfers=0)
    plans = plan_transfers(players, xp, state, SETTINGS)
    assert star in plans[0].buy and plans[0].hits == 1
    assert plans[0].captain == star


def test_free_transfers_bank(market):
    players, xp, start = market
    state = SquadState(start.buy, start.bank_after, free_transfers=1)
    flat = pd.DataFrame(0.0, index=xp.index, columns=xp.columns)
    flat.loc[start.buy] = 5  # nothing worth buying
    plans = plan_transfers(players, flat, state, SETTINGS)
    assert all(w.buy == [] for w in plans)


def test_house_rules_one_transfer_no_hits(market):
    players, xp, start = market
    xp = xp.copy()
    outsiders = players[~players.index.isin(start.buy)]
    stars = [outsiders[outsiders["position"] == pos]["now_cost"].idxmin() for pos in ("MID", "FWD")]
    xp.loc[stars] = 30  # two must-haves, but only one move allowed per week
    state = SquadState(start.buy, start.bank_after, free_transfers=2)
    plans = plan_transfers(players, xp, state, HOUSE_RULES)
    assert all(len(w.buy) <= 1 and w.hits == 0 for w in plans)
    assert stars[0] in plans[0].buy or stars[1] in plans[0].buy
    for k, week in enumerate(plans):
        check_rules(players, squad_after(start.buy, plans, k), week)


def test_free_transfers_and_selling_price():
    from fplagent.data.entry import free_transfers, selling_price

    def ev(gw, n=0, cost=0):
        return {"event": gw, "event_transfers": n, "event_transfers_cost": cost}

    hist = {"current": [ev(1, 0), ev(2, 0), ev(3, 1), ev(4, 3, 4), ev(5, 0)],
            "chips": [{"event": 6, "name": "wildcard"}]}
    # after GW1: 1; GW2 none used: 2; GW3 one used: 2; GW4 two free + one hit: 1; GW5: 2
    assert free_transfers(hist) == 2
    hist["current"].append(ev(6, 9))  # wildcard week doesn't spend them
    assert free_transfers(hist) == 3
    assert selling_price(60, 63) == 61
    assert selling_price(60, 57) == 57
