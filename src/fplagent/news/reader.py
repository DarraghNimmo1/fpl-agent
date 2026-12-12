"""The fine-tuned news reader, used live: P(start) for a player from what's been written.

finetune/ trains a LoRA adapter on Llama 3.2 3B to answer "start, bench or out?" given
the stats model's estimate and the sentences an article wrote about the player. This
module asks the same question in the weekly run, through llama.cpp on the Lambda.

Everything that shapes the prompt is shared with training (finetune/dataset.py) or
copied from it, so the live prompts match the training prompts token for token:
  - the same sentence gathering (dataset.mentions) and the same 96-hour window
  - the same chat template, including the "Today Date" line, frozen at the day the
    adapter was trained
  - the answer read off the first token of "start" / "bench" / "out"

The output is blended with the stats model by averaging the two in log-odds, the
weightless blend that was 11% better than stats alone on held-out gameweeks.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..finetune.dataset import LABELS, PRIOR_LINE, PROMPT, TRAINING_URLS, WINDOW_HOURS, mentions
from .fetch import Article

log = logging.getLogger(__name__)

# copied from finetune/train.py, which has to stay self-contained for SageMaker;
# tests/test_reader.py checks the two match
SYSTEM = ("You predict whether a Premier League player will start his team's next match, "
          "from news written before the Fantasy Premier League deadline.")
TRAINED_ON = "12 Dec 2026"
CHAT = ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "Cutting Knowledge Date: December 2023\nToday Date: {date}\n\n{system}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n")
SOURCE_ORDER = {"premierleague": 0}  # club news first; that's what it was trained on


def prompt_for(player: str, news: str, prior: float) -> str:
    return PROMPT.format(player=player, news=news, prior_line=PRIOR_LINE.format(p=prior))


def chat_text(prompt: str) -> str:
    return CHAT.format(date=TRAINED_ON, system=SYSTEM, user=prompt)


class LlamaReader:
    """Base GGUF plus the LoRA adapter (finetune/export.py), on CPU."""

    def __init__(self, model_path: str | Path, lora_path: str | Path, n_ctx: int = 1024,
                 n_threads: int | None = None):
        import llama_cpp

        start = time.time()
        self._lib = llama_cpp
        self.llm = llama_cpp.Llama(model_path=str(model_path), lora_path=str(lora_path),
                                   n_ctx=n_ctx, n_threads=n_threads or os.cpu_count(),
                                   verbose=False)
        self.answer_ids = [self.llm.tokenize(w.encode(), add_bos=False, special=False)[0]
                           for w in LABELS]
        assert len(set(self.answer_ids)) == 3, self.answer_ids
        self.name = f"{Path(model_path).stem}+{Path(lora_path).stem}"
        log.info("Loaded news reader %s in %.1fs", self.name, time.time() - start)

    def probs(self, prompt: str) -> tuple[float, float, float]:
        tokens = self.llm.tokenize(chat_text(prompt).encode(), add_bos=False, special=True)
        self.llm.reset()
        self.llm.eval(tokens)
        # logits for the last position only (no logits_all: that would be ~2x slower)
        ptr = self._lib.llama_get_logits_ith(self.llm._ctx.ctx, -1)
        logits = np.ctypeslib.as_array(ptr, shape=(self.llm.n_vocab(),))[self.answer_ids]
        e = np.exp(logits - logits.max())
        p = e / e.sum()
        return float(p[0]), float(p[1]), float(p[2])


@dataclass
class Reading:
    gw: int
    player_id: int
    player: str
    source: str
    url: str
    published_at: str
    news: str
    prior: float
    p_start: float
    p_bench: float
    p_out: float
    model: str
    read_at: str

    @property
    def key(self) -> tuple:
        return (self.gw, self.url, self.player_id, round(self.prior * 100))


def load_readings(path: Path) -> dict[tuple, Reading]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = Reading(**json.loads(line))
            out[r.key] = r
    return out


def _utc(text: str) -> datetime:
    t = datetime.fromisoformat(text)
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def blend(p_stats, p_news):
    """Equal-weight average in log-odds."""
    return 1 / (1 + np.exp(-(0.5 * _logit(p_stats) + 0.5 * _logit(p_news))))


class WeeklyReader:
    """Reads this gameweek's news for every player it mentions, with a time budget.

    Readings are cached in a JSONL file, so the run an hour before the deadline only
    reads what's new since the briefing, and every reading is kept for checking against
    what happened.
    """

    def __init__(self, reader, articles: list[Article], cache_path: Path,
                 budget_seconds: float = 300, sources: set[str] | None = None):
        self.reader = reader
        self.articles = articles
        self.cache_path = Path(cache_path)
        self.budget = budget_seconds
        self.sources = sources
        self.readings: list[Reading] = []
        self.skipped = 0

    def _window(self, deadline: datetime) -> list[Article]:
        start = deadline - timedelta(hours=WINDOW_HOURS)
        keep = []
        for a in self.articles:
            if not a.published_at or (self.sources and a.source not in self.sources):
                continue
            if a.source == "premierleague" and not TRAINING_URLS.search(a.url):
                continue  # e.g. The Scout's FPL tips: not the kind of article it learned from
            t = _utc(a.published_at)
            if start <= t < deadline:
                keep.append(a)
        # club news first, then newest first, so a tight time budget drops the least useful
        return sorted(keep, key=lambda a: (SOURCE_ORDER.get(a.source, 1),
                                           -_utc(a.published_at).timestamp()))

    def read(self, gw: int, deadline: datetime, prior: dict[int, float], linker,
             names: dict[int, str]) -> list[Reading]:
        cache = load_readings(self.cache_path)
        started = time.time()
        out, new = [], []
        for art in self._window(deadline):
            for pid, news in mentions(art.text, linker).items():
                if pid not in prior:
                    continue  # no fixture this gameweek
                p0 = float(prior[pid])
                key = (gw, art.url, pid, round(p0 * 100))
                if key in cache:
                    out.append(cache[key])
                    continue
                if time.time() - started > self.budget:
                    self.skipped += 1
                    continue
                ps, pb, po = self.reader.probs(prompt_for(names.get(pid, str(pid)), news, p0))
                r = Reading(gw, pid, names.get(pid, str(pid)), art.source, art.url,
                            art.published_at, news, p0, ps, pb, po,
                            getattr(self.reader, "name", "reader"),
                            datetime.now(deadline.tzinfo).isoformat(timespec="seconds"))
                out.append(r)
                new.append(r)
        if new:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a") as fh:
                for r in new:
                    fh.write(json.dumps(asdict(r)) + "\n")
        log.info("news reader: %d readings (%d new, %d skipped for time) in %.0fs",
                 len(out), len(new), self.skipped, time.time() - started)
        self.readings = out
        return out

    def adjust(self, nxt: pd.DataFrame, gw: int, deadline: datetime, linker,
               names: dict[int, str]) -> pd.DataFrame:
        """nxt: next gameweek's rows (player_id, p_start, p_sub). Returns, for the rows of
        players the news mentioned: p_start_news, p_sub_news, news_n, news_evidence."""
        prior = nxt.groupby("player_id")["p_start"].mean().to_dict()
        readings = self.read(gw, deadline, prior, linker, names)
        return news_adjustment(nxt, readings)


def news_adjustment(nxt: pd.DataFrame, readings: list[Reading]) -> pd.DataFrame:
    cols = ["p_start_news", "p_sub_news", "news_n", "news_evidence"]
    if not readings:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame([asdict(r) for r in readings])
    agg = df.groupby("player_id").agg(p_llm=("p_start", "mean"), b=("p_bench", "mean"),
                                      o=("p_out", "mean"), n=("url", "size"))
    latest = df.sort_values("published_at").groupby("player_id").last()
    rows = nxt[nxt["player_id"].isin(agg.index)]
    out = pd.DataFrame(index=rows.index, columns=cols)
    for idx, row in rows.iterrows():
        a = agg.loc[row["player_id"]]
        ps = float(blend(row["p_start"], a["p_llm"]))
        # how the rest splits between coming off the bench and not playing: half the
        # stats model's split, half the reader's
        q_stats = row["p_sub"] / max(1 - row["p_start"], 1e-6)
        q_news = a["b"] / max(a["b"] + a["o"], 1e-6)
        q = min(max(0.5 * q_stats + 0.5 * q_news, 0.0), 1.0)
        lt = latest.loc[row["player_id"]]
        out.loc[idx] = [ps, (1 - ps) * q, int(a["n"]),
                        f"{lt['source']} {lt['published_at'][:10]}: {lt['news'][:160]}"]
    return out.astype({"p_start_news": float, "p_sub_news": float, "news_n": int})
