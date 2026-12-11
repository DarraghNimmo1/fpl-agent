"""Command line entry point: `fpl <command>`."""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import pandas as pd

from .config import Settings

log = logging.getLogger("fplagent")


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


def _settings(args) -> Settings:
    return Settings.from_toml(args.config) if args.config else Settings()


def print_plan(plans, players: pd.DataFrame, xp: pd.DataFrame) -> None:
    def name(pid):
        return players.at[pid, "name"] if pid in players.index else str(pid)

    for w in plans:
        print(f"\nGW{w.gw}  expected {w.expected_points:.1f} pts  hits {w.hits}  "
              f"bank £{w.bank_after / 10:.1f}m")
        for out_id, in_id in zip(w.sell, w.buy):
            print(f"  OUT {name(out_id):<28} IN {name(in_id)}")
        if not w.buy:
            print("  no transfers (banking the free transfer)")
        print(f"  captain {name(w.captain)}  vice {name(w.vice)}")
        xi = sorted(w.xi, key=lambda p: ("GKP", "DEF", "MID", "FWD").index(players.at[p, "position"]))
        print("  XI:    " + ", ".join(f"{name(p)} ({xp.at[p, w.gw]:.1f})" for p in xi))
        print("  bench: " + ", ".join(name(p) for p in w.bench))


def cmd_demo(args) -> None:
    """Whole pipeline on simulated data: train, forecast, apply team news, plan transfers."""
    from .availability import Claim, ClaimType
    from .data.synthetic import simulate
    from .optimise import SquadState, plan_transfers
    from .pipeline import forecast

    settings = _settings(args)
    print("Simulating three seasons...")
    matches = simulate(n_seasons=3, n_gws=38, n_teams=20, seed=args.seed)
    season = matches["season"].max()
    next_gw = 20
    horizon = list(range(next_gw, next_gw + settings.horizon))
    played = matches[(matches["season"] < season) | (matches["gw"] < next_gw)]
    upcoming = matches[(matches["season"] == season) & matches["gw"].isin(horizon)].copy()
    upcoming[[c for c in upcoming.columns if c in _outcome_cols()]] = float("nan")

    latest = played[played["season"] == season].sort_values("kickoff_time").groupby("player_id").last()
    players = latest[["name", "position", "team_id"]].copy()
    players["now_cost"] = latest["value"].astype(int)
    players["status"] = "a"
    players["chance_of_playing_next_round"] = float("nan")

    print(f"Training the points model and forecasting GW{horizon[0]}-{horizon[-1]}...")
    base = forecast(played, upcoming, settings, players=players)

    # a squad picked a few weeks ago, then some team news lands
    squad_plan = plan_transfers(players, base.xp[[next_gw]], SquadState([], 1000, 1), settings)[0]
    squad = squad_plan.buy
    best_mid = max((p for p in squad if players.at[p, "position"] == "MID"),
                   key=lambda p: base.xp.at[p, next_gw])
    flagged = max((p for p in squad if players.at[p, "position"] == "FWD"),
                  key=lambda p: base.xp.at[p, next_gw])
    players.loc[flagged, ["status", "chance_of_playing_next_round"]] = ["d", 25]
    kickoff = upcoming["kickoff_time"].min()
    claims = [Claim(player_id=int(best_mid), claim=ClaimType.OUT, confidence=0.9,
                    source="press conference", published_at=kickoff - timedelta(hours=30),
                    evidence="manager: hamstring, will miss the weekend")]
    print(f"News: {players.at[best_mid, 'name']} ruled out at a press conference; "
          f"{players.at[flagged, 'name']} flagged 25% by FPL.")

    fc = forecast(played, upcoming, settings, players=players, claims=claims,
                  now=kickoff - timedelta(hours=6), model=base.model)
    state = SquadState(squad=squad, bank=squad_plan.bank_after, free_transfers=1)
    plans = plan_transfers(players, fc.xp, state, settings, captain_xp=fc.captain_xp)
    print_plan(plans, players, fc.xp)


def _outcome_cols():
    from .data.schema import OUTCOME_COLS
    return set(OUTCOME_COLS) | {"fpl_xp"}


def cmd_history(args) -> None:
    from .data.history import load_history

    settings = _settings(args)
    df = load_history(settings.history_seasons, settings.data_dir / "history")
    print(df.groupby("season").agg(rows=("player_id", "size"), players=("player_key", "nunique"),
                                   gws=("gw", "max")))


def cmd_snapshot(args) -> None:
    from .data.fpl_api import FPLClient, save_snapshot

    print(save_snapshot(FPLClient(), _settings(args).data_dir))


def cmd_backtest(args) -> None:
    from .backtest import (
        calibration,
        leak_check,
        log_to_mlflow,
        score,
        summary,
        to_gameweeks,
        walk_forward,
    )
    from .features import build_features

    settings = _settings(args)
    if args.synthetic:
        from .data.synthetic import simulate
        matches = simulate(n_seasons=3, n_gws=38, n_teams=20, seed=args.seed)
        test_season = matches["season"].max()
    else:
        from .data.history import load_history
        seasons = tuple(dict.fromkeys(settings.history_seasons + (args.test_season,)))
        matches = load_history(seasons, settings.data_dir / "history")
        test_season = args.test_season

    fixture_preds = walk_forward(build_features(matches), test_season, settings)
    preds = to_gameweeks(fixture_preds)
    scores = score(preds)
    summ = summary(scores)
    print(f"\nBacktest on {test_season} (relevant players, averaged over gameweeks)\n")
    print(summ.to_string())
    print("\nLeak check: does the forecast know the result? (small gap = honest)\n")
    print(leak_check(fixture_preds).to_string())
    print("\nP(start) calibration\n")
    print(calibration(preds).to_string())

    out = Path("reports")
    out.mkdir(exist_ok=True)
    scores.to_csv(out / f"backtest_{test_season}.csv", index=False)
    if args.mlflow:
        log_to_mlflow(settings, test_season, summ)


def cmd_plan(args) -> None:
    from .data.entry import current_state
    from .data.fpl_api import (
        FPLClient,
        load_snapshot,
        next_gameweek,
        players_frame,
        save_snapshot,
        teams_frame,
    )
    from .data.history import current_season_matches, future_rows, load_history
    from .optimise import plan_transfers
    from .pipeline import forecast

    settings = _settings(args)
    entry_id = args.entry or os.environ.get("FPL_ENTRY_ID")
    if not entry_id:
        raise SystemExit("Set FPL_ENTRY_ID in .env or pass --entry")
    entry_id = int(entry_id)

    client = FPLClient()
    bootstrap, fixtures = load_snapshot(save_snapshot(client, settings.data_dir))
    gw = next_gameweek(bootstrap)
    horizon = [g for g in range(gw, gw + settings.horizon) if g <= 38]

    log.info("Loading history and this season's matches")
    past = load_history(settings.history_seasons, settings.data_dir / "history")
    this_season = current_season_matches(client, bootstrap, fixtures, settings.current_season,
                                         settings.data_dir / "cache")
    upcoming = future_rows(bootstrap, fixtures, horizon, settings.current_season)
    players = players_frame(bootstrap)
    teams = teams_frame(bootstrap)
    players["name"] = players["web_name"] + " (" + players["team_id"].map(teams["short_name"]) + ")"

    state, info = current_state(client, entry_id, gw - 1, players, this_season)
    if args.free_transfers is not None:
        state.free_transfers = args.free_transfers
    entry = info["entry"]
    print(f"{entry['name']} | {entry['player_first_name']} {entry['player_last_name']} | "
          f"overall rank {entry.get('summary_overall_rank')}")
    print(f"Squad after GW{gw - 1}: bank £{state.bank / 10:.1f}m, "
          f"{state.free_transfers} free transfer(s)")

    fc = forecast(pd.concat([past, this_season], ignore_index=True), upcoming, settings,
                  players=players)
    nxt = fc.fixtures[fc.fixtures["gw"] == gw].groupby("player_id").agg(
        p_start=("p_start", "mean"), xp=("xp", "sum"))
    print(f"\nCurrent squad, GW{gw} forecast")
    for pid in sorted(state.squad, key=lambda p: ("GKP", "DEF", "MID", "FWD").index(players.at[p, "position"])):
        row = nxt.loc[pid] if pid in nxt.index else None
        flag = players.at[pid, "news"] or ""
        print(f"  {players.at[pid, 'position']:<4}{players.at[pid, 'name']:<24}"
              f"£{players.at[pid, 'now_cost'] / 10:<5.1f}"
              f"start {0 if row is None else row['p_start']:.0%}  xP {0 if row is None else row['xp']:.1f}"
              f"  {flag}")

    plans = plan_transfers(players, fc.xp, state, settings, captain_xp=fc.captain_xp)
    print_plan(plans, players, fc.xp)

    out = Path("reports") / "plans"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"gw{gw}.json").write_text(json.dumps([asdict(p) for p in plans], indent=2))


def main(argv=None) -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(prog="fpl")
    parser.add_argument("--config", help="TOML settings file")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="run everything on simulated data")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_demo)

    sub.add_parser("history", help="download past seasons").set_defaults(func=cmd_history)
    sub.add_parser("snapshot", help="save today's FPL state").set_defaults(func=cmd_snapshot)

    p = sub.add_parser("backtest", help="walk-forward test of the points model")
    p.add_argument("--test-season", default="2025-26")
    p.add_argument("--synthetic", action="store_true", help="use simulated data")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mlflow", action="store_true", help="log the run to MLflow")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("plan", help="plan transfers for your team (dry run)")
    p.add_argument("--entry", help="FPL team id (defaults to FPL_ENTRY_ID)")
    p.add_argument("--free-transfers", type=int, default=None,
                   help="override the free transfers worked out from your history")
    p.set_defaults(func=cmd_plan)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
