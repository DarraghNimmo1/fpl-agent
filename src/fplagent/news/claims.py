"""Turn sentences about players into availability claims.

Two extractors with the same interface:

RuleExtractor  keyword patterns. Cheap, transparent, and the baseline the LLM has to beat.
LLMExtractor   asks a model (Llama on Bedrock) for structured JSON. Reads context the
               rules can't: "Konsa may start if Saliba plays on Wednesday" is a rotation
               risk for Konsa, not for Saliba.

Both only see sentences that mention a player we recognise, so the LLM bill scales
with the number of relevant sentences, not the length of the articles.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from ..availability import Claim, ClaimType
from .players import PlayerLinker, sentences

log = logging.getLogger(__name__)

RULES: list[tuple[ClaimType, re.Pattern]] = [
    (ClaimType.MINUTES_MANAGED, re.compile(
        r"manag\w* (his )?minutes|minutes (will be )?managed|cameo|eased back|limited minutes", re.IGNORECASE)),
    (ClaimType.FIT, re.compile(
        r"back in (full )?training|trained fully|fit again|available again|back from injury|"
        r"return(ed|s)? from injury|is back\b|has recovered", re.IGNORECASE)),
    (ClaimType.OUT, re.compile(
        r"ruled out|out injured|\bis out\b|\bare out\b|will miss|sidelined|suspended|\binjured\b|"
        r"out for (the|several|a few) (week|month)|serving a ban", re.IGNORECASE)),
    (ClaimType.DOUBT, re.compile(
        r"doubt|fitness test|touch and go|late (fitness )?check|\bknock\b|questionable|"
        r"assessed|game-time decision", re.IGNORECASE)),
    (ClaimType.ROTATION_RISK, re.compile(
        r"rotat|benched|on the bench|off the bench|dropped|rested|starts? (look|looks|is|are|seem) "
        r"uncertain|uncertain starts|playing time|minutes have (declined|dropped)|"
        r"struggl\w+ for (consistent )?(minutes|playing time)", re.IGNORECASE)),
    (ClaimType.EXPECTED_START, re.compile(
        r"expected to start|should start|will start|set to start|nailed|guaranteed (a )?start|"
        r"start(s|ed)? every|regular starter", re.IGNORECASE)),
]


@dataclass
class Context:
    source: str
    url: str
    published_at: datetime


class Extractor(Protocol):
    def extract(self, text: str, ctx: Context, linker: PlayerLinker) -> list[Claim]: ...


class RuleExtractor:
    confidence = 0.5

    def extract(self, text: str, ctx: Context, linker: PlayerLinker) -> list[Claim]:
        claims = []
        for sent in sentences(text):
            pids = linker.players_in(sent)
            if not pids or len(pids) > 3:  # lists of names are recommendations, not news
                continue
            for ctype, pattern in RULES:
                if pattern.search(sent):
                    for pid in pids:
                        claims.append(Claim(player_id=pid, claim=ctype, confidence=self.confidence,
                                            source=ctx.source, published_at=ctx.published_at,
                                            evidence=sent[:280]))
                    break  # first matching rule wins; order above is most to least specific
        return claims


class LLM(Protocol):
    def complete_json(self, system: str, user: str) -> str: ...


SYSTEM_PROMPT = """You read Fantasy Premier League articles and pull out facts about whether
named players will play in their next match. Only report what the text says or clearly
implies about availability or minutes. Ignore transfer advice, prices and opinions about
how many points someone will score.

claim must be one of:
  out              injured, suspended, ruled out, not in the squad
  doubt            fitness doubt, late test, knock
  fit              back in training, recovered, available again
  expected_start   expected or likely to start
  rotation_risk    may be rested or benched, starts uncertain, losing minutes
  minutes_managed  returning from injury, likely only a short appearance

confidence is how firmly the text states it: 0.9 for "ruled out", 0.5 for "could be
rotated", 0.3 for speculation.

Reply with JSON only: {"claims": [{"player": "<name as in the list>", "claim": "...",
"confidence": 0.0-1.0, "evidence": "<the key phrase, max 20 words>"}]}. Use an empty
list if there is nothing about availability."""


class LLMExtractor:
    def __init__(self, llm: LLM, max_chars: int = 3000):
        self.llm = llm
        self.max_chars = max_chars

    def _batches(self, text: str, linker: PlayerLinker):
        """Group relevant sentences into chunks small enough for one call."""
        batch, size, ids = [], 0, set()
        for sent in sentences(text):
            pids = linker.players_in(sent)
            if not pids:
                continue
            if size + len(sent) > self.max_chars and batch:
                yield " ".join(batch), ids
                batch, size, ids = [], 0, set()
            batch.append(sent)
            size += len(sent)
            ids |= pids
        if batch:
            yield " ".join(batch), ids

    def extract(self, text: str, ctx: Context, linker: PlayerLinker, names: dict[int, str] | None = None
                ) -> list[Claim]:
        names = names or {}
        claims = []
        for chunk, pids in self._batches(text, linker):
            listed = {names.get(pid, str(pid)): pid for pid in pids}
            user = ("Players mentioned: " + ", ".join(listed) + "\n\nText:\n" + chunk)
            try:
                raw = json.loads(_first_json(self.llm.complete_json(SYSTEM_PROMPT, user)))
            except (ValueError, KeyError) as exc:
                log.warning("Unparseable LLM reply for %s: %s", ctx.url, exc)
                continue
            for item in raw.get("claims", []):
                pid = listed.get(item.get("player")) or _match_one(item.get("player", ""), linker)
                try:
                    claims.append(Claim(player_id=pid, claim=ClaimType(item["claim"]),
                                        confidence=float(item.get("confidence", 0.5)),
                                        source=ctx.source, published_at=ctx.published_at,
                                        evidence=str(item.get("evidence", ""))[:280]))
                except (ValueError, TypeError, KeyError):
                    continue  # unknown claim type or player: drop it rather than guess
        return claims


def _first_json(text: str) -> str:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in reply")
    return text[start:end + 1]


def _match_one(name: str, linker: PlayerLinker) -> int | None:
    found = linker.players_in(name)
    return next(iter(found)) if len(found) == 1 else None
