"""The `fpl plan` path, fed fake API responses built from simulated matches.

Checks that the shapes the real endpoints return (strings for decimals, `round`
instead of `gw`, team ids only on the fixture) make it through to a legal plan.
"""

import numpy as np
import pandas as pd
import pytest

from fplagent.config import Settings
from fplagent.data.fpl_api import next_gameweek, players_frame
from fplagent.data.history import current_season_matches, future_rows
from fplagent.optimise import SquadState, plan_transfers
from fplagent.pipeline import forecast

NEXT_GW = 10


@pytest.fixture(scope="module")
def fake_api(matches):
    season = matches["season"].max()
    cur = matches[matches["season"] == season]
    latest = cur.sort_values("kickoff_time").groupby("player_id").last()

    elements = [{
        "id": int(pid), "first_name": "Synthetic", "second_name": r["player_key"].split()[-1],
        "web_name": r["player_key"].split()[-1], "element_type": ["GKP", "DEF", "MID", "FWD"].index(r["position"]) + 1,
        "team": int(r["team_id"]), "now_cost": int(r["value"]), "status": "a",
        "chance_of_playing_next_round": None, "news": "", "news_added": None, "ep_next": "2.0",
        "form": "3.0", "selected_by_percent": "5.0", "transfers_in_event": 0, "transfers_out_event": 0,
    } for pid, r in latest.iterrows()]

    fixtures = []
    for fid, f in cur.groupby("fixture"):
        home = f[f["was_home"]].iloc[0]
        gw = int(home["gw"])
        fixtures.append({"id": int(fid), "event": gw, "kickoff_time": home["kickoff_time"].isoformat(),
                         "team_h": int(home["team_id"]), "team_a": int(home["opponent_id"]),
                         "finished": gw < NEXT_GW})

    events = [{"id": g, "is_next": g == NEXT_GW, "deadline_time": "2026-12-12T11:00:00Z"}
              for g in sorted(cur["gw"].unique())]
    teams = [{"id": int(t), "name": f"Team {t}", "short_name": f"T{t}"} for t in cur["team_id"].unique()]
    bootstrap = {"events": events, "teams": teams, "elements": elements}

    history = {}
    for pid, rows in cur[cur["gw"] < NEXT_GW].groupby("player_id"):
        history[int(pid)] = [{
            "element": int(pid), "fixture": int(r["fixture"]), "opponent_team": int(r["opponent_id"]),
            "total_points": int(r["total_points"]), "was_home": bool(r["was_home"]),
            "kickoff_time": r["kickoff_time"].isoformat(), "round": int(r["gw"]),
            "minutes": int(r["minutes"]), "starts": int(r["starts"]), "goals_scored": int(r["goals_scored"]),
            "assists": int(r["assists"]), "clean_sheets": int(r["clean_sheets"]),
            "goals_conceded": int(r["goals_conceded"]), "bonus": int(r["bonus"]), "bps": int(r["bps"]),
            "expected_goals": f"{r['expected_goals']:.2f}", "expected_assists": f"{r['expected_assists']:.2f}",
            "expected_goals_conceded": f"{r['expected_goals_conceded']:.2f}", "ict_index": str(r["ict_index"]),
            "team_h_score": int(r["team_h_score"]), "team_a_score": int(r["team_a_score"]),
            "value": int(r["value"]), "selected": int(r["selected"]),
            "transfers_balance": int(r["transfers_balance"]),
        } for _, r in rows.iterrows()]

    class FakeClient:
        def element_summary(self, pid):
            return {"history": history.get(pid, []), "fixtures": []}

    return FakeClient(), bootstrap, fixtures, season


def test_live_path_produces_a_legal_plan(fake_api, matches, tmp_path):
    client, bootstrap, fixtures, season = fake_api
    gw = next_gameweek(bootstrap)
    assert gw == NEXT_GW

    this_season = current_season_matches(client, bootstrap, fixtures, season, tmp_path)
    assert this_season["gw"].max() == NEXT_GW - 1
    assert this_season["expected_goals"].dtype.kind == "f"
    original = matches[(matches["season"] == season) & (matches["gw"] < NEXT_GW)]
    assert len(this_season) == len(original)
    assert np.isclose(this_season["total_points"].sum(), original["total_points"].sum())

    settings = Settings(horizon=3, pool_per_position=20)
    horizon = list(range(gw, gw + settings.horizon))
    upcoming = future_rows(bootstrap, fixtures, horizon, season)
    assert set(upcoming["gw"]) == set(horizon)

    players = players_frame(bootstrap)
    past = matches[matches["season"] < season]
    fc = forecast(pd.concat([past, this_season], ignore_index=True), upcoming, settings, players=players)
    assert list(fc.xp.columns) == horizon

    start = plan_transfers(players, fc.xp[[gw]], SquadState([], 1000, 1), settings)[0]
    plans = plan_transfers(players, fc.xp, SquadState(start.buy, start.bank_after, 1), settings,
                           captain_xp=fc.captain_xp)
    assert len(plans) == 3 and all(len(w.xi) == 11 for w in plans)


def test_news_reader_only_changes_the_plan_when_switched_on(fake_api, matches, tmp_path):
    client, bootstrap, fixtures, season = fake_api
    settings = Settings(horizon=2, pool_per_position=20)
    this_season = current_season_matches(client, bootstrap, fixtures, season, tmp_path)
    upcoming = future_rows(bootstrap, fixtures, [NEXT_GW, NEXT_GW + 1], season)
    players = players_frame(bootstrap)
    played = pd.concat([matches[matches["season"] < season], this_season], ignore_index=True)
    base = forecast(played, upcoming, settings, players=players)
    star = base.xp[NEXT_GW].idxmax()

    def ruled_out(nxt):
        rows = nxt[nxt["player_id"] == star]
        return pd.DataFrame({"p_start_news": 0.01, "p_sub_news": 0.01, "news_n": 1,
                             "news_evidence": "ruled out"}, index=rows.index)

    shadow = forecast(played, upcoming, settings, players=players, model=base.model, news=ruled_out)
    used = forecast(played, upcoming, settings, players=players, model=base.model, news=ruled_out,
                    use_news=True)
    assert np.allclose(shadow.xp.values, base.xp.values)
    assert shadow.fixtures["p_start_news"].notna().any()
    assert used.xp.at[star, NEXT_GW] < 0.2 * base.xp.at[star, NEXT_GW]
    assert np.isclose(used.xp.at[star, NEXT_GW + 1], base.xp.at[star, NEXT_GW + 1])
