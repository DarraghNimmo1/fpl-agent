"""Training data for the start predictor, labelled by what actually happened.

For every club news article published in the 4 days before an FPL deadline, take each
player it mentions, gather the sentences about him, and label the example with what he
did in that gameweek: started, came off the bench, or didn't play. The outcomes come
from FPL's public match data, so the whole dataset can be rebuilt by anyone.

This is distant supervision: the label is a fact about the match, not a reading of the
sentence. "Saka scored twice last week" gets the label "start" if he started. That's
fine, because the question the model learns is exactly the one we need answered: given
what's being written about him, will he start?

Leakage guards
- only articles published before the deadline they're paired with
- confirmed line-ups and live blogs are excluded when the URL list is built
- the split is by time: later gameweeks are never in training
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..news.claims import AVAILABILITY_WORDS
from ..news.fetch import ArticleStore
from ..news.players import PlayerLinker, sentences

log = logging.getLogger(__name__)

LABELS = ("start", "bench", "out")
PROMPT = ("Player: {player}\n{prior_line}News written before the deadline:\n{news}\n\n"
          "Will he start his team's next Premier League match? Answer start, bench or out.")
PRIOR_LINE = "Stats model's chance he starts (recent minutes only, no news): {p:.0%}\n"


@dataclass
class Example:
    season: str
    gw: int
    player_id: int
    player: str
    news: str
    label: str
    source_url: str
    hours_before: float
    prior: float | None = None  # stats model's P(start), if we give the LLM a starting point

    def prompt(self) -> str:
        line = PRIOR_LINE.format(p=self.prior) if self.prior is not None else ""
        return PROMPT.format(player=self.player, news=self.news, prior_line=line)


def outcomes(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per season, gameweek, player: start / bench / out (first fixture if a double)."""
    m = matches.sort_values("kickoff_time").groupby(["season", "gw", "player_id"]).first()
    started = (m["starts"].fillna((m["minutes"] >= 60).astype(float)) > 0)
    label = pd.Series("out", index=m.index)
    label[(m["minutes"] > 0) & ~started] = "bench"
    label[started] = "start"
    return label.rename("label").reset_index()


# premierleague.com URLs the training set was drawn from (club team news, injury
# updates, press conferences); the live reader keeps to the same kinds of article
TRAINING_URLS = re.compile(r"team-news|injur|press-conference|fitness|ruled-out|doubt"
                           r"|squad-news|predicted-line", re.IGNORECASE)
WINDOW_HOURS = 96  # articles this close to a deadline count as news for that gameweek


def mentions(text: str, linker: PlayerLinker, require_keyword: bool = False,
             max_sentences: int = 3, max_chars: int = 900) -> dict[int, str]:
    """player_id -> the article's sentences about him, as the model sees them.

    Shared by training and the live reader so the prompts match exactly."""
    per_player: dict[int, list[str]] = {}
    for sent in sentences(text):
        if require_keyword and not AVAILABILITY_WORDS.search(sent):
            continue
        for pid in linker.players_in(sent):
            per_player.setdefault(int(pid), []).append(sent)
    return {pid: " ".join(s[:max_sentences])[:max_chars] for pid, s in per_player.items()}


def build(articles_dir: Path, deadlines: pd.DataFrame, players: dict[str, pd.DataFrame],
          results: pd.DataFrame, max_sentences: int = 3, require_keyword: bool = True,
          prior: dict | None = None) -> list[Example]:
    """
    deadlines  season, gw, deadline (UTC)
    players    season -> FPL player table (index id; name, web_name, team short name...)
    results    season, gw, player_id, label
    prior      optional {(season, gw, player_id): P(start)} from the stats model, computed
               walk-forward so it only uses matches before that gameweek
    """
    linkers = {s: PlayerLinker(p) for s, p in players.items()}
    names = {s: (p["web_name"] + " (" + p["team_short"] + ")").to_dict() for s, p in players.items()}
    dl = deadlines.sort_values("deadline")
    outcome = results.set_index(["season", "gw", "player_id"])["label"]

    examples = []
    for art in ArticleStore(Path(articles_dir)).all():
        published = pd.Timestamp(art.published_at)
        nxt = dl[dl["deadline"] > published].head(1)
        if nxt.empty:
            continue
        season, gw, deadline = nxt.iloc[0]["season"], int(nxt.iloc[0]["gw"]), nxt.iloc[0]["deadline"]
        hours = (deadline - published).total_seconds() / 3600
        if hours > WINDOW_HOURS:
            continue
        for pid, news in mentions(art.text, linkers[season], require_keyword, max_sentences).items():
            label = outcome.get((season, gw, pid))
            if label is None:
                continue  # blank gameweek for his team, or he wasn't registered
            p0 = prior.get((season, gw, int(pid))) if prior is not None else None
            if prior is not None and p0 is None:
                continue
            examples.append(Example(season, gw, int(pid), names[season].get(pid, str(pid)),
                                    news, label, art.url, round(hours, 1), p0))
    return examples


def split(examples: list[Example], valid_from: tuple[str, int], test_from: tuple[str, int]):
    """Time split. A tuple (season, gw) marks where validation and test begin."""
    def key(e):
        return (e.season, e.gw)
    train = [e for e in examples if key(e) < valid_from]
    valid = [e for e in examples if valid_from <= key(e) < test_from]
    test = [e for e in examples if key(e) >= test_from]
    return train, valid, test


def write_jsonl(examples: list[Example], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for e in examples:
            fh.write(json.dumps({**e.__dict__, "prompt": e.prompt()}) + "\n")
