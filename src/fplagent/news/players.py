"""Find FPL players in free text.

Writers use whatever name they like: "Gibbs-White", "MGW", "Morgan Gibbs-White",
"Bruno", "Bruno Fernandes" (whose FPL name is Bruno Borges Fernandes). We build aliases
from the FPL player table and match the longest one first, so "Gabriel Martinelli"
isn't read as Arsenal's other Gabriel.

When an alias fits several players ("Jackson"), it goes to the most-owned one only if
he's far more owned than the next; otherwise it's left unmatched. Wrong links are worse
than missed ones, because a wrong link moves the wrong player's numbers.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

SPECIAL = str.maketrans({"ß": "ss", "ø": "o", "Ø": "o", "æ": "ae", "đ": "d", "ł": "l", "ı": "i",
                         "’": "'", "‘": "'"})


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text).translate(SPECIAL))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[^a-z0-9' ]+", " ", text.replace("-", " ").replace(".", " "))
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class Mention:
    player_id: int
    start: int  # character offsets in the normalised text
    end: int
    alias: str


class PlayerLinker:
    def __init__(self, players: pd.DataFrame, dominance: float = 5.0, min_len: int = 4):
        """players: index player_id; columns first_name/second_name or name, web_name,
        selected_by_percent."""
        owners = players.get("selected_by_percent", pd.Series(0.0, index=players.index)).fillna(0)
        candidates: dict[str, set[int]] = defaultdict(set)
        for pid, row in players.iterrows():
            for alias in self._aliases(row):
                if len(alias) >= min_len:
                    candidates[alias].add(pid)
        self.alias_to_id: dict[str, int] = {}
        for alias, ids in candidates.items():
            if len(ids) == 1:
                self.alias_to_id[alias] = next(iter(ids))
                continue
            ranked = sorted(ids, key=lambda i: -owners.get(i, 0))
            top, second = owners.get(ranked[0], 0), owners.get(ranked[1], 0)
            if top > 0 and top >= dominance * max(second, 0.1):
                self.alias_to_id[alias] = ranked[0]
        aliases = sorted(self.alias_to_id, key=len, reverse=True)
        self.pattern = re.compile(r"\b(" + "|".join(re.escape(a) for a in aliases) + r")\b")

    @staticmethod
    def _aliases(row) -> set[str]:
        names = set()
        full = norm(row.get("name", "") or f"{row.get('first_name', '')} {row.get('second_name', '')}")
        web = norm(row.get("web_name", ""))
        if full:
            names.add(full)
            parts = full.split()
            if len(parts) > 2:
                names.add(f"{parts[0]} {parts[-1]}")  # Bruno Borges Fernandes -> bruno fernandes
                for i in range(len(parts) - 1):  # Gabriel Martinelli Silva -> gabriel martinelli
                    names.add(f"{parts[i]} {parts[i + 1]}")
            names.add(parts[-1])
        if web:
            names.add(web)
            web_parts = web.split()
            if len(web_parts) > 1 and len(web_parts[0]) == 1:  # "n jackson" -> "jackson"
                names.add(" ".join(web_parts[1:]))
        return {n for n in names if n}

    def find(self, text: str) -> list[Mention]:
        t = norm(text)
        return [Mention(self.alias_to_id[m.group(1)], m.start(), m.end(), m.group(1))
                for m in self.pattern.finditer(t)]

    def players_in(self, text: str) -> set[int]:
        return {m.player_id for m in self.find(text)}


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'‘“])|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 15]
