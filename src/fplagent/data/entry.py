"""Your FPL team, as far as the public endpoints show it.

Free transfers and selling prices aren't published, so they're rebuilt from your
gameweek history and transfer list:

- free transfers: +1 per gameweek, unused ones roll over to a max of 5, a Wildcard or
  Free Hit week doesn't use any
- selling price: what you paid plus half of any rise (rounded down); if the price has
  fallen you get the lower price
"""

from __future__ import annotations

import pandas as pd

from ..optimise import SquadState
from .fpl_api import FPLClient

MAX_FT = 5


def free_transfers(history: dict) -> int:
    """Free transfers available for the next deadline."""
    chips = {c["event"]: c["name"] for c in history.get("chips", [])}
    ft = None
    for ev in sorted(history["current"], key=lambda e: e["event"]):
        if ft is None:  # first week played: the squad was picked from scratch
            ft = 1
            continue
        if chips.get(ev["event"]) in ("wildcard", "freehit"):
            ft = min(MAX_FT, ft + 1)
            continue
        hits = ev["event_transfers_cost"] // 4
        used_free = ev["event_transfers"] - hits
        ft = min(MAX_FT, max(ft - used_free, 0) + 1)
    return ft or 1


def selling_price(purchase: int, now: int) -> int:
    return purchase + (now - purchase) // 2 if now > purchase else now


def current_state(client: FPLClient, entry_id: int, last_gw: int, players: pd.DataFrame,
                  this_season: pd.DataFrame) -> tuple[SquadState, dict]:
    """Squad after `last_gw`, bank, free transfers and selling prices. Also returns raw info."""
    picks = client.entry_picks(entry_id, last_gw)
    history = client.entry_history(entry_id)
    transfers = client.get(f"entry/{entry_id}/transfers/")

    squad = [p["element"] for p in picks["picks"]]
    if picks.get("active_chip") == "freehit":
        # a Free Hit squad reverts, so the real squad is the week before
        picks = client.entry_picks(entry_id, last_gw - 1)
        squad = [p["element"] for p in picks["picks"]]

    paid = {}
    for t in sorted(transfers, key=lambda t: t["time"]):
        paid[t["element_in"]] = t["element_in_cost"]
    first_gw = min(e["event"] for e in history["current"])
    start_prices = (this_season[this_season["gw"] == first_gw]
                    .groupby("player_id")["value"].first().to_dict())

    sell = {}
    for pid in squad:
        now = int(players.at[pid, "now_cost"])
        purchase = int(paid.get(pid, start_prices.get(pid, now)))
        sell[pid] = selling_price(purchase, now)

    state = SquadState(
        squad=squad,
        bank=int(history["current"][-1]["bank"]),
        free_transfers=free_transfers(history),
        selling_price=sell,
    )
    info = {"picks": picks, "history": history, "entry": client.entry(entry_id)}
    return state, info
