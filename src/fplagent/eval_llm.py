"""Side-by-side model comparison, run as its own Lambda so the live agent is untouched.

Two datasets, both rebuilt from public data so anyone can reproduce them:

fpl_news   FPL's own injury notes ("Hamstring injury - Expected back 26 Dec") with the
           status FPL attaches to them (injured, doubtful 75%, suspended...). That status
           is the answer key: no hand labelling.
sentences  sentences from this week's FPL articles that name a player. No answer key;
           used to compare what each model claims, how often, and how fast.

event: {"model_key": "models/x.gguf", "dataset": "fpl_news", "start": 0, "end": 40}
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import boto3

from .data.fpl_api import FPLClient, players_frame
from .llm import LlamaCpp
from .news.claims import Context, LLMExtractor
from .news.players import PlayerLinker

S3 = boto3.client("s3")
BUCKET = os.environ.get("BUCKET", "")


class Timed:
    """Wraps an LLM to record how long each call takes."""

    def __init__(self, llm):
        self.llm, self.calls = llm, []

    def complete_json(self, system, user):
        t = time.time()
        out = self.llm.complete_json(system, user)
        self.calls.append({"seconds": round(time.time() - t, 2), "prompt_chars": len(user),
                           "reply_chars": len(out), "prompt": user[:1500], "reply": out[:1500]})
        return out


def _load(key: str) -> list[dict]:
    body = S3.get_object(Bucket=BUCKET, Key=key)["Body"].read().decode()
    return [json.loads(line) for line in body.splitlines() if line.strip()]


def handler(event, context):
    model_key, dataset = event["model_key"], event["dataset"]
    start, end = int(event.get("start", 0)), int(event.get("end", 10_000))
    path = Path("/tmp") / Path(model_key).name
    if not path.exists():
        S3.download_file(BUCKET, model_key, str(path))
    t0 = time.time()
    llm = Timed(LlamaCpp(path))
    load_s = round(time.time() - t0, 1)

    players = players_frame(FPLClient().bootstrap())
    linker = PlayerLinker(players)
    names = players["name"].to_dict()
    extractor = LLMExtractor(llm)
    ctx = Context("eval", "eval", datetime.now(UTC))

    items = _load(f"data/eval/{dataset}.jsonl")
    groups = defaultdict(list)  # one LLM call per group, like the live pipeline does per article
    for it in items:
        groups[it["group"]].append(it)
    keys = sorted(groups)[start:end]

    rows = []
    for g in keys:
        if context and context.get_remaining_time_in_millis() < 60_000:
            break
        batch = groups[g]
        text = " ".join(dict.fromkeys(it["text"] for it in batch))
        claims = extractor.extract(text, ctx, linker, names)
        by_pair = {(c.player_id, c.evidence[:80]): c for c in claims}
        for it in batch:
            hit = next((c for (pid, ev), c in by_pair.items()
                        if pid == it["player_id"] and it["text"].startswith(ev[:60])), None)
            rows.append({**it, "pred": hit.claim.value if hit else "none",
                         "conf": hit.confidence if hit else None})

    out_key = f"data/eval/results/{Path(model_key).stem}/{dataset}_{start:04d}.jsonl"
    S3.put_object(Bucket=BUCKET, Key=out_key,
                  Body="\n".join(json.dumps(r) for r in rows).encode())
    S3.put_object(Bucket=BUCKET, Key=out_key.replace(".jsonl", "_timing.json"),
                  Body=json.dumps({"load_s": load_s, "calls": llm.calls,
                                   "groups_done": len({r["group"] for r in rows}),
                                   "groups_asked": len(keys)}).encode())
    return {"rows": len(rows), "calls": len(llm.calls), "key": out_key}
