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


# Cheap filter before the LLM: only sentences that name a player AND use a word that
# could be about availability. Llama then decides what, if anything, the sentence says.
# On a CPU, generating tokens is the slow part, so the reply format is kept tiny too.
AVAILABILITY_WORDS = re.compile(
    r"injur|\bfit\b|fitness|doubt|bench|\bstart|rotat|minutes|knock|ruled out|\bout\b|\bmiss|"
    r"return|train|suspen|\bban\b|available|rest(ed|ing)?\b|sidelined|hamstring|ankle|knee|"
    r"groin|calf|illness|cameo|dropped|recover|press conference", re.IGNORECASE)

SYSTEM_PROMPT = """You read numbered sentences from Fantasy Premier League articles and say
which ones state whether a named player will play in his next real match.

claim is one of:
  out              injured, suspended, ruled out, not in the squad
  doubt            fitness doubt, late test, knock
  fit              back in training, recovered, available again
  expected_start   expected or likely to start
  rotation_risk    may be rested or benched, starts uncertain, losing minutes
  minutes_managed  returning from injury, likely only a short appearance

Ignore transfer tips, captain picks, prices, points predictions, and anything about a
fantasy manager's own team ("he has Rogers on his bench" is NOT a real-life benching).
confidence: 0.9 stated as fact, 0.6 likely, 0.3 speculation.

Reply with JSON only, at most 8 items:
{"claims": [[sentence_number, "player name as listed", "claim", confidence]]}
Use {"claims": []} if no sentence is about real availability."""


class LLMExtractor:
    def __init__(self, llm: LLM, max_sentences: int = 25):
        self.llm = llm
        self.max_sentences = max_sentences

    def candidates(self, text: str, linker: PlayerLinker) -> list[tuple[str, set[int]]]:
        out = []
        for sent in sentences(text):
            if not AVAILABILITY_WORDS.search(sent):
                continue
            pids = linker.players_in(sent)
            if pids and len(pids) <= 4:
                out.append((sent, pids))
        return out[: self.max_sentences]

    def extract(self, text: str, ctx: Context, linker: PlayerLinker,
                names: dict[int, str] | None = None) -> list[Claim]:
        names = names or {}
        cands = self.candidates(text, linker)
        if not cands:
            return []  # no LLM call at all
        listed: dict[str, int] = {}
        lines = []
        for i, (sent, pids) in enumerate(cands, start=1):
            for pid in pids:
                listed[names.get(pid, str(pid))] = pid
            lines.append(f"{i}. {sent}")
        user = "Players: " + "; ".join(listed) + "\n\nSentences:\n" + "\n".join(lines)
        try:
            raw = json.loads(_first_json(self.llm.complete_json(SYSTEM_PROMPT, user)))
        except ValueError as exc:
            log.warning("Unparseable LLM reply for %s: %s", ctx.url, exc)
            return []
        claims = []
        for item in raw.get("claims", []):
            try:
                num, player, kind, conf = item[0], item[1], item[2], item[3]
                sent, pids = cands[int(num) - 1]
                pid = listed.get(player) or _match_one(player, linker)
                if pid not in pids:
                    continue  # the model named someone who isn't in that sentence
                claims.append(Claim(player_id=pid, claim=ClaimType(kind), confidence=float(conf),
                                    source=ctx.source, published_at=ctx.published_at,
                                    evidence=sent[:280]))
            except (ValueError, TypeError, KeyError, IndexError):
                continue  # malformed item: drop it rather than guess
        return claims


def _first_json(text: str) -> str:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in reply")
    return text[start:end + 1]


def _match_one(name: str, linker: PlayerLinker) -> int | None:
    found = linker.players_in(name)
    return next(iter(found)) if len(found) == 1 else None
