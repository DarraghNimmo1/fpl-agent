from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from fplagent.availability import Claim, ClaimType, adjust, fit_claim_table, fpl_flag_ceiling

NOW = datetime(2026, 12, 12, 9, 0, tzinfo=UTC)


@pytest.fixture
def preds():
    return pd.DataFrame({
        "player_id": [1, 2, 3],
        "p_start": [0.9, 0.9, 0.3],
        "p_sub": [0.05, 0.05, 0.3],
        "pts_start": [6.0, 6.0, 4.0],
        "pts_sub": [1.0, 1.0, 1.0],
    })


@pytest.fixture
def players():
    return pd.DataFrame({"status": ["a", "a", "a"], "chance_of_playing_next_round": [None] * 3},
                        index=[1, 2, 3])


def claim(pid, kind, hours_ago=2, conf=0.9, source="presser"):
    return Claim(player_id=pid, claim=kind, confidence=conf, source=source,
                 published_at=NOW - timedelta(hours=hours_ago))


def test_ruled_out_means_out(preds, players):
    out = adjust(preds, players, [claim(1, ClaimType.OUT)], NOW).set_index("player_id")
    assert out.at[1, "p_start"] < 0.1
    assert out.at[1, "p_start"] + out.at[1, "p_sub"] < 0.15
    assert out.at[1, "xp"] < 1
    assert out.at[2, "p_start"] == pytest.approx(0.9)  # untouched


def test_minutes_managed_shifts_start_to_bench(preds, players):
    out = adjust(preds, players, [claim(1, ClaimType.MINUTES_MANAGED)], NOW).set_index("player_id")
    assert out.at[1, "p_start"] < 0.5
    assert out.at[1, "p_sub"] > 0.2


def test_old_news_counts_for_less(preds, players):
    fresh = adjust(preds, players, [claim(3, ClaimType.EXPECTED_START, hours_ago=1)], NOW)
    stale = adjust(preds, players, [claim(3, ClaimType.EXPECTED_START, hours_ago=200)], NOW)
    assert fresh.loc[2, "p_start"] > stale.loc[2, "p_start"] > 0.3


def test_fpl_flag_is_a_ceiling(preds, players):
    players = players.copy()
    players.loc[2, ["status", "chance_of_playing_next_round"]] = ["d", 25]
    players.loc[3, ["status", "chance_of_playing_next_round"]] = ["i", 0]
    out = adjust(preds, players, [], NOW).set_index("player_id")
    assert out.at[2, "p_start"] + out.at[2, "p_sub"] == pytest.approx(0.25)
    assert out.at[3, "xp"] == 0


def test_flag_codes():
    assert fpl_flag_ceiling("a", None) == 1
    assert fpl_flag_ceiling("s", None) == 0
    assert fpl_flag_ceiling("d", 75) == 0.75


def test_claim_table_learns_from_outcomes():
    hist = pd.DataFrame({"claim": ["doubt"] * 200, "started": [1] * 160 + [0] * 40,
                         "played": [1] * 180 + [0] * 20})
    table = fit_claim_table(hist)
    start, play = table[ClaimType.DOUBT]
    assert 0.7 < start < 0.8  # data says doubts usually start; the prior pulls it down a bit
    assert play >= start
