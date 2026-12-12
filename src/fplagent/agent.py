"""One gameweek, start to finish: forecast, plan, brief, and (optionally) act."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from .account import FPLAccount, log_action, picks_payload
from .config import Settings
from .data.entry import current_state
from .data.fpl_api import (
    FPLClient,
    deadline,
    load_snapshot,
    next_gameweek,
    players_frame,
    save_snapshot,
    teams_frame,
)
from .data.history import current_season_matches, future_rows, load_history
from .optimise import SquadState, WeekPlan, plan_transfers
from .pipeline import Forecast, forecast

log = logging.getLogger(__name__)
ORDER = ("GKP", "DEF", "MID", "FWD")


@dataclass
class GameweekPlan:
    gw: int
    deadline: datetime
    state: SquadState
    weeks: list[WeekPlan]
    players: pd.DataFrame
    forecast: Forecast
    news_used: bool = False
    news_read: bool = False

    @property
    def this_week(self) -> WeekPlan:
        return self.weeks[0]


def state_from_account(team: dict) -> SquadState:
    """Exact squad, bank, free transfers and selling prices from /my-team/."""
    picks = team["picks"]
    return SquadState(
        squad=[p["element"] for p in picks],
        bank=int(team["transfers"]["bank"]),
        free_transfers=int(team["transfers"]["limit"] or 1) - int(team["transfers"]["made"] or 0),
        selling_price={p["element"]: int(p["selling_price"]) for p in picks},
    )


def build_plan(settings: Settings, entry_id: int, account: FPLAccount | None = None,
               claims=None, news_reader=None, use_news: bool = False) -> GameweekPlan:
    """news_reader: a news.reader.WeeklyReader, or None to plan from the stats alone."""
    client = FPLClient()
    bootstrap, fixtures = load_snapshot(save_snapshot(client, settings.data_dir))
    gw = next_gameweek(bootstrap)
    horizon = [g for g in range(gw, gw + settings.horizon) if g <= 38]

    past = load_history(settings.history_seasons, settings.data_dir / "history")
    this_season = current_season_matches(client, bootstrap, fixtures, settings.current_season,
                                         settings.data_dir / "cache")
    upcoming = future_rows(bootstrap, fixtures, horizon, settings.current_season)
    players = players_frame(bootstrap)
    teams = teams_frame(bootstrap)
    linker = None
    if news_reader is not None:
        from .news.players import PlayerLinker

        linker = PlayerLinker(players)  # full names, as in training; display names come next
    players["name"] = players["web_name"] + " (" + players["team_id"].map(teams["short_name"]) + ")"
    dl = deadline(bootstrap, gw)
    news = None
    if news_reader is not None:
        names = players["name"].to_dict()

        def news(nxt):
            try:
                return news_reader.adjust(nxt, gw, dl, linker, names)
            except Exception:  # a broken reader must not stop the week's plan
                log.exception("news reader failed; planning from the stats alone")
                return pd.DataFrame()

    if account is not None:
        state = state_from_account(account.my_team())
    else:
        state, _ = current_state(client, entry_id, gw - 1, players, this_season)

    fc = forecast(pd.concat([past, this_season], ignore_index=True), upcoming, settings,
                  players=players, claims=claims, news=news, use_news=use_news)
    weeks = plan_transfers(players, fc.xp, state, settings, captain_xp=fc.captain_xp)
    return GameweekPlan(gw, dl, state, weeks, players, fc, news_used=use_news,
                        news_read=news is not None)


def briefing(plan: GameweekPlan, shown_claims=None, claims_used: bool = True) -> str:
    """Plain-text summary for the email: what it will do and why."""
    p, w, xp = plan.players, plan.this_week, plan.forecast.xp
    fx = plan.forecast.fixtures
    nxt = fx[fx["gw"] == plan.gw].groupby("player_id").agg(p_start=("p_start", "mean"))

    def name(pid):
        return p.at[pid, "name"]

    def total(pid):
        return xp.loc[pid].sum() if pid in xp.index else 0.0

    lines = [f"GW{plan.gw} plan. Deadline {plan.deadline:%a %d %b %H:%M} UTC.", ""]
    if w.buy:
        lines.append("Transfer")
        for out_id, in_id in zip(w.sell, w.buy):
            lines.append(
                f"  OUT {name(out_id)}  £{plan.state.selling_price.get(out_id, p.at[out_id, 'now_cost']) / 10:.1f}m"
                f"  ({total(out_id):.1f} xP over the next {xp.shape[1]} GWs)")
            lines.append(
                f"  IN  {name(in_id)}  £{p.at[in_id, 'now_cost'] / 10:.1f}m"
                f"  ({total(in_id):.1f} xP, {nxt.at[in_id, 'p_start']:.0%} to start this week)")
    else:
        lines.append("No new transfer this week" + (" (this week's free transfer is already used)."
                     if plan.state.free_transfers <= 0 else " (the free transfer rolls over)."))
    lines.append(f"  Bank after: £{w.bank_after / 10:.1f}m")
    lines.append("")
    lines.append(f"Captain: {name(w.captain)}   Vice: {name(w.vice)}")
    xi = sorted(w.xi, key=lambda pid: ORDER.index(p.at[pid, "position"]))
    for pos in ORDER:
        members = [pid for pid in xi if p.at[pid, "position"] == pos]
        lines.append(f"  {pos}: " + ", ".join(f"{name(m)} {xp.at[m, plan.gw]:.1f}" for m in members))
    lines.append("  Bench: " + ", ".join(name(b) for b in w.bench))
    lines.append(f"Expected points this week: {w.expected_points:.1f}")

    if shown_claims:
        involved = set(plan.state.squad) | set(w.buy)
        mine = [c for c in shown_claims if c.player_id in involved]
        if mine:
            lines.append("")
            lines.append("What the news reader picked up about your players"
                         + ("" if claims_used else " (shown for checking, NOT used in the plan yet)"))
            for c in sorted(mine, key=lambda c: c.published_at, reverse=True)[:12]:
                lines.append(f"  {name(c.player_id)}: {c.claim.value} ({c.source}, "
                             f"{c.published_at:%a %d %b}) \"{c.evidence[:140]}\"")

    lines += _news_section(plan)

    flagged = [pid for pid in plan.state.squad if p.at[pid, "news"]]
    if flagged:
        lines.append("")
        lines.append("Team news on your players")
        for pid in flagged:
            lines.append(f"  {name(pid)}: {p.at[pid, 'news']}")
    if plan.weeks[1:]:
        lines.append("")
        lines.append("Pencilled in for later weeks: " + "; ".join(
            f"GW{x.gw} " + (", ".join(f"{name(o)} -> {name(i)}" for o, i in zip(x.sell, x.buy))
                            or "no transfer") for x in plan.weeks[1:]))
    return "\n".join(lines)


def _news_section(plan: GameweekPlan) -> list[str]:
    """What the fine-tuned reader made of the news, for players in or coming into the squad,
    plus anyone it moved a lot."""
    if not plan.news_read:
        return []
    fx = plan.forecast.fixtures
    nxt = fx[(fx["gw"] == plan.gw)]
    if "p_start_news" not in nxt or nxt["p_start_news"].isna().all():
        return ["", "News reader: nothing written about this gameweek's players yet."]
    rows = (nxt.dropna(subset=["p_start_news"]).groupby("player_id")
            .agg(stats=("p_start_stats", "mean"), news=("p_start_news", "mean"),
                 n=("news_n", "max"), ev=("news_evidence", "first")))
    rows["move"] = rows["news"] - rows["stats"]
    involved = set(plan.state.squad) | set(plan.this_week.buy)
    show = rows[rows.index.isin(involved) | (rows["move"].abs() >= 0.25)]
    show = show.reindex(show["move"].abs().sort_values(ascending=False).index).head(15)
    head = ("News reader (fine-tuned Llama): chance of starting, stats -> with the news"
            + ("" if plan.news_used else ". Shadow mode: shown here, NOT used in the plan."))
    lines = ["", head]
    for pid, r in show.iterrows():
        mark = "*" if pid in involved else " "
        lines.append(f" {mark}{plan.players.at[pid, 'name']}: {r['stats']:.0%} -> {r['news']:.0%}"
                     f"  ({int(r['n'])} article{'s' if r['n'] != 1 else ''}; {r['ev'][:110]})")
    lines.append(f"  Read {len(rows)} players in total. * = in or joining your squad.")
    return lines


def execute(plan: GameweekPlan, account: FPLAccount, confirm: bool, log_path: Path) -> dict:
    """Validate (and with confirm=True, make) the transfer, then set the team."""
    w, p = plan.this_week, plan.players
    now = datetime.now(UTC)
    if now >= plan.deadline:
        raise RuntimeError(f"GW{plan.gw} deadline has passed")

    moves = [{"element_in": int(i), "element_out": int(o),
              "purchase_price": int(p.at[i, "now_cost"]),
              "selling_price": int(plan.state.selling_price.get(o, p.at[o, "now_cost"]))}
             for o, i in zip(w.sell, w.buy)]
    result = {"gw": plan.gw, "moves": moves, "confirmed": confirm}
    # No "check first" call: FPL commits a transfer even when confirmed=False
    # (found the hard way on 11 Dec 2026). Without confirm, nothing is sent at all.
    if moves and confirm:
        done = account.transfer(plan.gw, moves, confirmed=True)
        log_action(log_path, "transfer", {"gw": plan.gw, "moves": moves}, done)
        result["transfer"] = done

    picks = picks_payload(w.xi, w.bench, w.captain, w.vice, p["position"].to_dict())
    if confirm:
        done = account.set_team(picks)
        log_action(log_path, "set_team", {"gw": plan.gw, "picks": picks}, done)
        result["team"] = done
    result["picks"] = picks
    return result


def plan_to_dict(plan: GameweekPlan) -> dict:
    return {"gw": plan.gw, "deadline": plan.deadline.isoformat(), "state": asdict(plan.state),
            "weeks": [asdict(w) for w in plan.weeks]}
