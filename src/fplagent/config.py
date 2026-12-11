"""Run settings. Defaults live here; a TOML file can override any of them."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("data")
    # Seasons pulled from the vaastav/Fantasy-Premier-League archive for training.
    # xG columns only exist from 2022-23 onwards, so don't go further back.
    history_seasons: tuple[str, ...] = ("2022-23", "2023-24", "2024-25", "2025-26")
    current_season: str = "2026-27"

    # Transfer planner
    horizon: int = 4  # gameweeks to plan across
    decay: float = 0.85  # weight on each later gameweek; forecasts get worse with distance
    bench_weight: float = 0.1  # bench points matter a little (autosubs)
    hit_cost: float = 4.0
    max_transfers_per_gw: int = 1  # house rule: one transfer a week at most
    max_hits_per_gw: int = 0  # and never pay -4 for an extra one
    ft_value: float = 1.5  # worth of a free transfer still in the bank after the horizon
    pool_per_position: int = 45  # shortlist per position before the solver sees it
    solver_time_limit: float = 60.0

    # News claims: how much to believe them until the claim table is fitted from outcomes.
    # A 3B model's confidence scores aren't calibrated, so they count for half for now.
    claim_trust: float = 0.5
    # Off until the extractor has been scored against hand-labelled sentences. Claims are
    # still collected and shown in the email; they just don't move any numbers yet.
    use_claims: bool = False

    # Points model
    retrain_every: int = 4  # gameweeks between refits in the backtest
    random_state: int = 7

    @classmethod
    def from_toml(cls, path: str | Path) -> Settings:
        raw = tomllib.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown settings in {path}: {sorted(unknown)}")
        if "data_dir" in raw:
            raw["data_dir"] = Path(raw["data_dir"])
        if "history_seasons" in raw:
            raw["history_seasons"] = tuple(raw["history_seasons"])
        return replace(cls(), **raw)
