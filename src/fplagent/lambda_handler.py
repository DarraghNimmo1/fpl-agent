"""AWS Lambda entry point. One function, three jobs, picked by event["task"]:

daily     snapshot FPL, collect news, extract claims with Llama, and book this
          gameweek's two one-off runs (2 hours and 1 hour before the deadline)
briefing  build the plan and email it
execute   rebuild the plan with the latest news and make the changes

An SSM parameter (/fpl-agent/mode) is the off switch: "auto" acts, "brief" only emails,
"off" does nothing. Change it in the AWS console (Systems Manager > Parameter Store).
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import boto3

from .account import FPLAccount, SSMTokenStore
from .agent import briefing, build_plan, execute, plan_to_dict
from .config import Settings
from .data.fpl_api import (
    FPLClient,
    deadline,
    load_snapshot,
    next_gameweek,
    players_frame,
    save_snapshot,
)
from .news.claims import LLMExtractor
from .news.collect import collect, load_claims, save_claims
from .news.fetch import ArticleStore
from .news.players import PlayerLinker
from .storage import S3Mirror

log = logging.getLogger()
log.setLevel(logging.INFO)

DATA = Path("/tmp/data")
ENV = os.environ.get


def _ssm(name: str, default: str) -> str:
    try:
        return boto3.client("ssm").get_parameter(Name=name)["Parameter"]["Value"]
    except Exception:  # noqa: BLE001
        return default


def _email(subject: str, body: str) -> None:
    boto3.client("sns").publish(TopicArn=ENV("TOPIC_ARN"), Subject=subject[:99], Message=body)


def _model_name() -> str:
    return Path(ENV("MODEL_KEY", "model.gguf")).stem


def handler(event, context):
    task = (event or {}).get("task", "daily")
    mode = _ssm("/fpl-agent/mode", "auto")
    log.info("task=%s mode=%s", task, mode)
    if mode == "off":
        return {"skipped": "mode is off"}

    mirror = S3Mirror(ENV("BUCKET"), DATA)
    settings = Settings(data_dir=DATA)
    mirror.pull("history/")
    mirror.pull("news/claims.jsonl")
    mirror.pull(f"cache/element_summary/{datetime.now(UTC):%Y-%m-%d}/")

    try:
        if task == "daily":
            result = daily(mirror, settings, context)
        elif task in ("briefing", "execute"):
            result = gameweek(task, mode, settings, preview=bool(event.get("preview")))
        else:
            raise ValueError(f"unknown task {task}")
    except Exception as exc:
        _email("FPL agent: something went wrong", f"Task {task} failed: {exc!r}")
        raise
    finally:
        for sub in ("history/", "news/", "cache/", "snapshots/", "actions.log", "plans/"):
            mirror.push(sub)
    return result


def daily(mirror: S3Mirror, settings: Settings, context) -> dict:
    bootstrap, _ = load_snapshot(save_snapshot(FPLClient(), settings.data_dir))

    # news: fetch what's new, then let Llama read anything it hasn't read yet
    mirror.pull("news/articles/", newer_than_days=8)
    mirror.pull("news/llm_done.txt")
    known = {k.split("news/articles/", 1)[1] for k in mirror.known("news/articles/")}
    collect(settings.data_dir, known=known)

    done_path = settings.data_dir / "news" / "llm_done.txt"
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    store = ArticleStore(settings.data_dir / "news" / "articles")
    # newest first, and club news (injuries, pressers, team news) before opinion pieces
    priority = {"premierleague": 0}
    todo = sorted((a for a in store.all() if a.key not in done),
                  key=lambda a: (priority.get(a.source, 1), -(datetime.fromisoformat(
                      a.published_at).timestamp() if a.published_at else 0)))

    n_claims = n_read = 0
    if todo:
        from .llm import LlamaCpp

        model_path = Path("/tmp") / Path(ENV("MODEL_KEY")).name
        if not model_path.exists():
            boto3.client("s3").download_file(ENV("BUCKET"), ENV("MODEL_KEY"), str(model_path))
        extractor = LLMExtractor(LlamaCpp(model_path))
        players = players_frame(bootstrap)
        linker = PlayerLinker(players)
        names = players["name"].to_dict()
        from .news.claims import Context

        budget = float(ENV("LLM_BUDGET_SECONDS", "480"))  # keeps runs inside the free tier
        started = time.time()
        for article in todo:
            out_of_time = context and context.get_remaining_time_in_millis() < 120_000
            if out_of_time or time.time() - started > budget:
                break  # leave the rest for the next run
            ctx = Context(article.source, article.url, datetime.fromisoformat(article.published_at))
            claims = extractor.extract(article.text, ctx, linker, names)
            save_claims(claims, settings.data_dir / "news" / "claims.jsonl", _model_name())
            done.add(article.key)
            done_path.write_text("\n".join(sorted(done)))
            n_claims += len(claims)
            n_read += 1

    booked = book_deadline_runs(bootstrap)
    return {"articles_read": n_read, "articles_left": len(todo) - n_read, "claims": n_claims,
            "booked": booked}


def book_deadline_runs(bootstrap: dict) -> list[str]:
    """One-off schedules 2h and 1h before the next deadline, if it's within 3 days."""
    gw = next_gameweek(bootstrap)
    dl = deadline(bootstrap, gw)
    now = datetime.now(UTC)
    if dl - now > timedelta(days=3):
        return []
    sched = boto3.client("scheduler")
    booked = []
    for task, before in (("briefing", 2), ("execute", 1)):
        when = dl - timedelta(hours=before)
        if when <= now + timedelta(minutes=5):
            continue
        name = f"fpl-gw{gw}-{task}"
        try:
            sched.create_schedule(
                Name=name, GroupName="default",
                ScheduleExpression=f"at({when:%Y-%m-%dT%H:%M:%S})", ScheduleExpressionTimezone="UTC",
                FlexibleTimeWindow={"Mode": "OFF"}, ActionAfterCompletion="DELETE",
                Target={"Arn": ENV("FUNCTION_ARN"), "RoleArn": ENV("SCHEDULER_ROLE_ARN"),
                        "Input": json.dumps({"task": task}),
                        "RetryPolicy": {"MaximumRetryAttempts": 1}},
            )
            booked.append(name)
        except sched.exceptions.ConflictException:
            pass  # already booked by an earlier daily run
    return booked


def gameweek(task: str, mode: str, settings: Settings, preview: bool = False) -> dict:
    entry = int(ENV("FPL_ENTRY_ID"))
    account = FPLAccount(entry, SSMTokenStore(ENV("TOKEN_PARAM", "/fpl-agent/refresh-token")))
    since = datetime.now(UTC) - timedelta(days=7)
    read = load_claims(settings.data_dir / "news" / "claims.jsonl", since, _model_name())
    use = os.environ.get("USE_CLAIMS", str(settings.use_claims)).lower() == "true"
    claims = [c.model_copy(update={"confidence": c.confidence * settings.claim_trust})
              for c in read if c.confidence >= 0.3] if use else []
    plan = build_plan(settings, entry, account=account, claims=claims)
    text = briefing(plan, shown_claims=read, claims_used=use)
    plans_dir = settings.data_dir / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now(UTC):%Y%m%dT%H%M}"
    (plans_dir / f"gw{plan.gw}-{task}-{stamp}.json").write_text(
        json.dumps(plan_to_dict(plan), default=str, indent=2))

    if preview:  # same email, clearly labelled, never acts
        _email(f"TEST preview: FPL GW{plan.gw} plan", f"This is a test of the email you'll get "
               f"2 hours before each deadline. Nothing has been changed.\n\n{text}")
        return {"gw": plan.gw, "preview": True}
    if task == "briefing":
        when = plan.deadline - timedelta(hours=1)
        note = ("It will make these changes at about " f"{when:%H:%M} UTC." if mode == "auto" else
                "Mode is 'brief', so it will NOT change your team.")
        _email(f"FPL GW{plan.gw}: the plan", f"{text}\n\n{note}\n"
               f"News claims used in the plan: {len(claims)} (read this week: {len(read)}).")
        return {"gw": plan.gw, "emailed": True}

    if mode != "auto":
        return {"gw": plan.gw, "executed": False, "reason": f"mode={mode}"}
    t = time.time()
    result = execute(plan, account, confirm=True, log_path=settings.data_dir / "actions.log")
    after = account.my_team()
    cap = next(p["element"] for p in after["picks"] if p["is_captain"])
    _email(f"FPL GW{plan.gw}: done",
           f"{text}\n\nApplied in {time.time() - t:.0f}s. FPL now shows captain "
           f"{plan.players.at[cap, 'name']}, {after['transfers']['made']} transfer(s) made, "
           f"bank £{after['transfers']['bank'] / 10:.1f}m.")
    return {"gw": plan.gw, "executed": True, "moves": result["moves"]}
