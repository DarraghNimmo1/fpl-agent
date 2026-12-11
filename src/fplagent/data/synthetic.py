"""A small FPL simulator so the whole pipeline can run (and be tested) offline.

It isn't trying to be a good model of football. It just needs the same table shape and
the same awkward features as the real thing: rotation, injuries, double-counted bonus,
noisy xG, cheap bench fodder, and players whose ids change every season.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import finalise

SQUAD_SHAPE = {"GKP": 2, "DEF": 7, "MID": 8, "FWD": 5}
GOAL_WEIGHT = {"GKP": 0.0, "DEF": 0.15, "MID": 0.6, "FWD": 1.0}
ASSIST_WEIGHT = {"GKP": 0.02, "DEF": 0.35, "MID": 1.0, "FWD": 0.6}
GOAL_POINTS = {"GKP": 10, "DEF": 6, "MID": 5, "FWD": 4}
CS_POINTS = {"GKP": 4, "DEF": 4, "MID": 1, "FWD": 0}
BASE_PRICE = {"GKP": 40, "DEF": 40, "MID": 45, "FWD": 45}


def _round_robin(n_teams: int, rng: np.random.Generator) -> list[list[tuple[int, int]]]:
    teams = list(range(1, n_teams + 1))
    rng.shuffle(teams)
    rounds = []
    for r in range(n_teams - 1):
        pairs = [(teams[i], teams[n_teams - 1 - i]) for i in range(n_teams // 2)]
        rounds.append([(a, b) if r % 2 else (b, a) for a, b in pairs])
        teams = [teams[0], teams[-1], *teams[1:-1]]
    return rounds + [[(b, a) for a, b in rnd] for rnd in rounds]


def _make_players(n_teams: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    key = 0
    for team in range(1, n_teams + 1):
        for pos, count in SQUAD_SHAPE.items():
            quality = np.sort(rng.gamma(2.0, 0.5, count))[::-1]
            n_first = {"GKP": 1, "DEF": 4, "MID": 4, "FWD": 2}[pos]
            for rank, q in enumerate(quality):
                nailed = rng.uniform(0.82, 0.97) if rank < n_first else rng.uniform(0.03, 0.35)
                rows.append({"player_key": f"synthetic player {key:04d}", "position": pos,
                             "team_id": team, "quality": q, "nailed": nailed})
                key += 1
    return pd.DataFrame(rows)


def simulate(n_seasons: int = 3, n_gws: int = 38, n_teams: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    players = _make_players(n_teams, rng)
    frames = []
    for s in range(n_seasons):
        season = f"{2023 + s}-{(24 + s) % 100:02d}"
        attack = rng.normal(0, 0.25, n_teams + 1)
        defence = rng.normal(0, 0.25, n_teams + 1)
        # ids reset each season, like the real game
        ids = rng.permutation(len(players)) + 1
        players["player_id"] = ids
        players["quality"] = np.clip(players["quality"] * rng.lognormal(0, 0.1, len(players)), 0.05, None)
        injured_for = np.zeros(len(players), dtype=int)
        form = np.zeros(len(players))
        schedule = _round_robin(n_teams, rng)
        start = pd.Timestamp(f"{2023 + s}-08-12 14:00", tz="UTC")

        for gw in range(1, n_gws + 1):
            new_injuries = (injured_for == 0) & (rng.random(len(players)) < 0.02)
            injured_for[new_injuries] = rng.geometric(0.3, new_injuries.sum())
            for f_idx, (home, away) in enumerate(schedule[(gw - 1) % len(schedule)]):
                kickoff = start + pd.Timedelta(days=7 * (gw - 1), hours=3 * (f_idx % 4))
                fixture_id = (gw - 1) * (n_teams // 2) + f_idx + 1
                rows = _play_fixture(players, home, away, attack, defence, injured_for, rng)
                for r in rows:
                    r.update(season=season, gw=gw, fixture=fixture_id, kickoff_time=kickoff)
                frames.append(pd.DataFrame(rows))
            injured_for = np.maximum(injured_for - 1, 0)

            # crude market: price and ownership chase recent points
            gw_rows = frames[-(n_teams // 2):]
            pts = pd.concat(gw_rows).groupby("player_key")["total_points"].sum()
            form = 0.7 * form + 0.3 * players["player_key"].map(pts).fillna(0).to_numpy()
            players["form"] = form

    df = pd.concat(frames, ignore_index=True)
    df["name"] = df["player_key"]
    return finalise(df)


def _play_fixture(players, home, away, attack, defence, injured_for, rng) -> list[dict]:
    rows = []
    lam = {
        home: np.exp(np.log(1.4) + attack[home] - defence[away] + 0.12),
        away: np.exp(np.log(1.4) + attack[away] - defence[home] - 0.12),
    }
    xg_team = {t: lam[t] * rng.gamma(8, 1 / 8) for t in (home, away)}
    goals = {t: rng.poisson(lam[t]) for t in (home, away)}

    lineups = {}
    for team in (home, away):
        squad = players[players["team_id"] == team]
        fit = injured_for[squad.index] == 0
        minutes = np.zeros(len(squad))
        score = squad["nailed"].to_numpy() * rng.random(len(squad)) * fit
        for pos, n in {"GKP": 1, "DEF": 4, "MID": 4, "FWD": 2}.items():
            idx = np.where((squad["position"] == pos).to_numpy() & fit)[0]
            starters = idx[np.argsort(-score[idx])][:n]
            minutes[starters] = rng.choice([90, 90, 90, 75, 65, 45], len(starters))
        bench = np.where((minutes == 0) & fit & (squad["position"] != "GKP").to_numpy())[0]
        if len(bench):
            w = squad["nailed"].to_numpy()[bench] + 0.2
            subs = rng.choice(bench, size=min(3, len(bench)), replace=False, p=w / w.sum())
            minutes[subs] = rng.integers(5, 35, len(subs))
        lineups[team] = (squad, minutes)

    for team, opp in ((home, away), (away, home)):
        squad, minutes = lineups[team]
        pos = squad["position"].to_numpy()
        q = squad["quality"].to_numpy()
        share_w = q * np.array([GOAL_WEIGHT[p] for p in pos]) * minutes / 90
        share = share_w / share_w.sum() if share_w.sum() else share_w
        scorers = rng.multinomial(goals[team], share) if share.sum() else np.zeros(len(q), int)
        a_w = q * np.array([ASSIST_WEIGHT[p] for p in pos]) * minutes / 90
        a_share = a_w / a_w.sum() if a_w.sum() else a_w
        n_assists = rng.binomial(goals[team], 0.75)
        assists = rng.multinomial(n_assists, a_share) if a_share.sum() else np.zeros(len(q), int)
        xg = xg_team[team] * share * rng.gamma(4, 0.25, len(q))
        xa = xg_team[team] * 0.75 * a_share * rng.gamma(4, 0.25, len(q))
        conceded = goals[opp]
        played = minutes > 0
        full = minutes >= 60
        cs = (conceded == 0) & full
        saves = np.where((pos == "GKP") & played, rng.poisson(max(xg_team[opp] * 2.2, 0.1), len(q)), 0)
        dc = np.where(played, rng.poisson(np.where(pos == "DEF", 8, np.where(pos == "MID", 7, 3)) * minutes / 90), 0)
        dc_pts = np.where(((pos == "DEF") & (dc >= 10)) | ((pos == "MID") & (dc >= 12)), 2, 0)
        yellow = played & (rng.random(len(q)) < 0.08)

        pts = np.where(full, 2, np.where(played, 1, 0))
        pts = pts + scorers * np.array([GOAL_POINTS[p] for p in pos]) + 3 * assists
        pts = pts + cs * np.array([CS_POINTS[p] for p in pos])
        pts = pts - np.where(np.isin(pos, ["GKP", "DEF"]) & full, conceded // 2, 0)
        pts = pts + saves // 3 + dc_pts - yellow
        bps = np.where(played, 3 + 12 * full + 24 * scorers + 9 * assists + 12 * cs + 2 * saves
                       + rng.normal(0, 4, len(q)), 0)
        bonus = np.zeros(len(q), int)
        stats = {
            "goals_scored": scorers,
            "assists": assists,
            "clean_sheets": cs.astype(int),
            "goals_conceded": np.where(played, conceded, 0),
            "saves": saves,
            "yellow_cards": yellow.astype(int),
            "red_cards": np.zeros(len(q), int),
            "expected_goals": xg.round(2),
            "expected_assists": xa.round(2),
            "expected_goals_conceded": np.where(played, xg_team[opp] * minutes / 90, 0).round(2),
            "defensive_contribution": dc,
            "starts": (minutes >= 45).astype(int),
        }
        lineups[team] = (squad, minutes, pts, bps, stats, bonus)

    # bonus goes to the top three bps in the match, across both teams
    all_bps = np.concatenate([lineups[t][3] for t in (home, away)])
    top = np.argsort(-all_bps)[:3]
    offsets = {home: 0, away: len(lineups[home][0])}
    for award, flat_idx in zip((3, 2, 1), top):
        team = home if flat_idx < offsets[away] else away
        lineups[team][5][flat_idx - offsets[team]] = award

    for team, opp in ((home, away), (away, home)):
        squad, minutes, pts, bps, stats, bonus = lineups[team]
        price = (squad["position"].map(BASE_PRICE) + 18 * squad["quality"] * squad["nailed"]).round()
        form = squad.get("form", pd.Series(0.0, index=squad.index)).fillna(0)
        for j, (idx, p) in enumerate(squad.iterrows()):
            rows.append({
                "player_id": p["player_id"], "player_key": p["player_key"], "position": p["position"],
                "team_id": team, "opponent_id": opp, "was_home": team == home,
                "minutes": minutes[j], "total_points": pts[j] + bonus[j], "bonus": bonus[j],
                "bps": round(bps[j]), **{k: v[j] for k, v in stats.items()},
                "ict_index": round(max(0.0, bps[j] / 3 + 10 * stats["expected_goals"][j]), 1),
                "team_h_score": goals[home], "team_a_score": goals[away],
                "value": int(price.iloc[j]), "selected": int(2e5 * np.exp(form.iloc[j] / 3) * price.iloc[j] / 50),
                "transfers_balance": int(rng.normal(form.iloc[j] * 2e4, 1e4)),
                # stand-in for FPL's own expected points: a decent but naive form model
                "fpl_xp": round(0.5 * form.iloc[j] + 0.8 * p["nailed"] * (2 + p["quality"]), 1),
            })
    return rows
