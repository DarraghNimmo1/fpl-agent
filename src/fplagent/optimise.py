"""Multi-gameweek transfer planner, written as a mixed-integer program.

Decision variables per player i and gameweek t (all 0/1):
    squad[i,t]  in the 15
    xi[i,t]     in the starting 11
    cap[i,t]    captain
    buy[i,t]    transferred in before gameweek t
    sell[i,t]   transferred out before gameweek t
plus, per gameweek, free transfers used, hits taken, free transfers available, and money
in the bank.

The objective is expected points over the horizon (later weeks discounted), with a
small weight on the bench, minus 4 per hit, plus a value for free transfers still
banked at the end. scipy's `milp` hands it to HiGHS, which solves a 4-week plan over a
~200-player shortlist in a few seconds.

Rules covered: 2/5/5/3 squad, 3 per club, valid formation, one captain, budget with
selling prices, free transfers rolling over to a maximum of 5, hits.
Not covered yet: chips, price changes inside the horizon, vice-captain logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .config import Settings

SQUAD_QUOTA = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
XI_LIMITS = {"GKP": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}
MAX_PER_CLUB = 3
MAX_FREE_TRANSFERS = 5


@dataclass
class SquadState:
    squad: list[int]  # 15 player ids; empty list = build a squad from scratch
    bank: int  # in tenths of a million, as the API reports it
    free_transfers: int
    selling_price: dict[int, int] = field(default_factory=dict)


@dataclass
class WeekPlan:
    gw: int
    buy: list[int]
    sell: list[int]
    hits: int
    xi: list[int]
    bench: list[int]  # in autosub order, goalkeeper first
    captain: int
    vice: int
    expected_points: float
    bank_after: int


class _Vars:
    """Hands out index ranges in one flat decision vector."""

    def __init__(self):
        self.size = 0
        self.blocks: dict[str, tuple[int, tuple[int, ...]]] = {}

    def add(self, name: str, *shape: int) -> None:
        self.blocks[name] = (self.size, shape)
        self.size += int(np.prod(shape))

    def __call__(self, name: str, *idx: int) -> int:
        start, shape = self.blocks[name]
        return start + int(np.ravel_multi_index(idx, shape))

    def slice(self, name: str) -> slice:
        start, shape = self.blocks[name]
        return slice(start, start + int(np.prod(shape)))


def shortlist(players: pd.DataFrame, xp: pd.DataFrame, state: SquadState, per_position: int) -> list[int]:
    """Current squad + best per position + a few cheap enablers. Keeps the MILP small."""
    total = xp.sum(axis=1).reindex(players.index).fillna(0)
    keep = set(state.squad)
    for pos in SQUAD_QUOTA:
        in_pos = players.index[players["position"] == pos]
        keep |= set(total.loc[in_pos].nlargest(per_position).index)
        keep |= set(players.loc[in_pos, "now_cost"].nsmallest(5).index)
    return sorted(keep)


def plan_transfers(players: pd.DataFrame, xp: pd.DataFrame, state: SquadState, settings: Settings,
                   captain_xp: pd.DataFrame | None = None) -> list[WeekPlan]:
    """
    players     index player_id; columns position, team_id, now_cost
    xp          index player_id; one column per gameweek, in order
    captain_xp  same shape; what a captaincy is worth (defaults to xp)
    """
    gws = list(xp.columns)
    ids = shortlist(players, xp, state, settings.pool_per_position)
    p = players.loc[ids]
    n, H = len(ids), len(gws)
    E = xp.reindex(ids).fillna(0).to_numpy()
    C = (captain_xp if captain_xp is not None else xp).reindex(ids).fillna(0).to_numpy()
    owned = np.isin(ids, state.squad).astype(float)
    buy_cost = p["now_cost"].to_numpy(dtype=float)
    sell_value = np.array([state.selling_price.get(i, c) for i, c in zip(ids, buy_cost)], dtype=float)
    weights = settings.decay ** np.arange(H)

    v = _Vars()
    for name in ("squad", "xi", "cap", "buy", "sell"):
        v.add(name, n, H)
    v.add("used_free", H)
    v.add("hits", H)
    v.add("ft", H + 1)
    v.add("bank", H)

    lb = np.zeros(v.size)
    ub = np.ones(v.size)
    integrality = np.ones(v.size)
    ub[v.slice("used_free")] = 15
    ub[v.slice("hits")] = settings.max_hits_per_gw if state.squad else 0
    ub[v.slice("ft")] = MAX_FREE_TRANSFERS
    # building from scratch (wildcard/first squad) = unlimited free changes this week
    ft0 = state.free_transfers if state.squad else 15
    lb[v("ft", 0)] = ub[v("ft", 0)] = ft0
    ub[v.slice("bank")] = np.inf
    integrality[v.slice("bank")] = 0

    # objective (we maximise, milp minimises)
    c = np.zeros(v.size)
    for t in range(H):
        w = weights[t]
        for i in range(n):
            c[v("xi", i, t)] -= w * (1 - settings.bench_weight) * E[i, t]
            c[v("squad", i, t)] -= w * settings.bench_weight * E[i, t]
            c[v("cap", i, t)] -= w * C[i, t]
            c[v("buy", i, t)] += 1e-3  # don't shuffle players for nothing
        c[v("hits", t)] += w * settings.hit_cost
    c[v("ft", H)] -= settings.ft_value

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0

    def add(terms, low, high):
        nonlocal r
        for col, val in terms:
            rows.append(r)
            cols.append(col)
            vals.append(val)
        lo.append(low)
        hi.append(high)
        r += 1

    positions = p["position"].to_numpy()
    clubs = p["team_id"].to_numpy()
    for t in range(H):
        for i in range(n):
            # squad flow: this week = last week + bought - sold
            terms = [(v("squad", i, t), 1), (v("buy", i, t), -1), (v("sell", i, t), 1)]
            if t == 0:
                add(terms, owned[i], owned[i])
            else:
                add(terms + [(v("squad", i, t - 1), -1)], 0, 0)
            add([(v("buy", i, t), 1), (v("sell", i, t), 1)], 0, 1)
            add([(v("xi", i, t), 1), (v("squad", i, t), -1)], -np.inf, 0)
            add([(v("cap", i, t), 1), (v("xi", i, t), -1)], -np.inf, 0)

        for pos, quota in SQUAD_QUOTA.items():
            members = np.where(positions == pos)[0]
            add([(v("squad", i, t), 1) for i in members], quota, quota)
            low, high = XI_LIMITS[pos]
            add([(v("xi", i, t), 1) for i in members], low, high)
        for club in np.unique(clubs):
            add([(v("squad", i, t), 1) for i in np.where(clubs == club)[0]], -np.inf, MAX_PER_CLUB)
        add([(v("xi", i, t), 1) for i in range(n)], 11, 11)
        add([(v("cap", i, t), 1) for i in range(n)], 1, 1)

        # transfers = free ones + hits; free ones limited by what's banked
        add([(v("buy", i, t), 1) for i in range(n)] + [(v("used_free", t), -1), (v("hits", t), -1)], 0, 0)
        if state.squad:
            add([(v("buy", i, t), 1) for i in range(n)], 0, settings.max_transfers_per_gw)
        add([(v("used_free", t), 1), (v("ft", t), -1)], -np.inf, 0)
        # next week's free transfers: unused ones roll over, +1 per week, capped at 5 by bounds
        add([(v("ft", t + 1), 1), (v("ft", t), -1), (v("used_free", t), 1)], -np.inf, 1)

        # money: bank after this week's moves
        terms = [(v("bank", t), 1)]
        terms += [(v("sell", i, t), -sell_value[i]) for i in range(n)]
        terms += [(v("buy", i, t), buy_cost[i]) for i in range(n)]
        if t == 0:
            add(terms, state.bank, state.bank)
        else:
            add(terms + [(v("bank", t - 1), -1)], 0, 0)

    A = coo_matrix((vals, (rows, cols)), shape=(r, v.size)).tocsr()
    res = milp(
        c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, lo, hi),
        options={"time_limit": settings.solver_time_limit, "mip_rel_gap": 1e-4},
    )
    if res.x is None:
        raise RuntimeError(f"Solver found no plan: {res.message}")

    x = np.round(res.x).astype(int)

    def grid(name):
        return x[v.slice(name)].reshape(n, H)

    squad, xi, cap, buy, sell = (grid(k) for k in ("squad", "xi", "cap", "buy", "sell"))
    hits = x[v.slice("hits")]
    bank = res.x[v.slice("bank")]

    plans = []
    for t, gw in enumerate(gws):
        idx_xi = np.where(xi[:, t])[0]
        idx_bench = np.where((squad[:, t] == 1) & (xi[:, t] == 0))[0]
        bench_gk = [i for i in idx_bench if positions[i] == "GKP"]
        bench_out = sorted((i for i in idx_bench if positions[i] != "GKP"), key=lambda i: -E[i, t])
        by_xp = sorted(idx_xi, key=lambda i: -C[i, t])
        captain = int(np.where(cap[:, t])[0][0])
        vice = next(i for i in by_xp if i != captain)
        points = E[idx_xi, t].sum() + C[captain, t] - settings.hit_cost * hits[t]
        plans.append(WeekPlan(
            gw=int(gw),
            buy=[ids[i] for i in np.where(buy[:, t])[0]],
            sell=[ids[i] for i in np.where(sell[:, t])[0]],
            hits=int(hits[t]),
            xi=[ids[i] for i in idx_xi],
            bench=[ids[i] for i in bench_gk + bench_out],
            captain=ids[captain],
            vice=ids[vice],
            expected_points=round(float(points), 2),
            bank_after=round(float(bank[t])),
        ))
    return plans
