# fpl-agent

An FPL manager that I'm letting run my team for the rest of the 2026/27 season.

Most FPL models are decent at one question, *if he plays, how many points will he
get?*, and poor at another, *will he play?*. A Reuters analysis of AI-run teams this
season found they lose ground to good human managers mainly on captaincy, bench points
and predicting minutes. Minutes are also the thing press conferences, injury news and
well-connected FPL accounts tell you about first.

So this project splits expected points into those two parts, models both from the
stats, and then lets a local LLM read the news and adjust the first part. Then it
checks, every week, whether the news actually helped.

```
xP = P(start) × E[points | start] + P(sub) × E[points | sub]
       ^ news moves this                ^ stats only
```

## How it works

```mermaid
flowchart LR
    A[FPL API<br/>daily snapshots] --> F[Features<br/>leak-free rolling form,<br/>team strength]
    H[Past seasons<br/>vaastav archive] --> F
    F --> M[Points model<br/>P start / P sub /<br/>points if starts]
    N[News, pressers,<br/>podcasts] --> L[Local LLM<br/>extracts claims]
    L --> V[Availability layer<br/>claims + FPL flags<br/>adjust P start]
    M --> V
    V --> O[Transfer planner<br/>multi-week MILP]
    O --> P[Weekly plan<br/>transfers, XI, captain]
```

**Points model** (`model.py`). Three gradient-boosted models: a classifier for
didn't play / came off the bench / started, a regressor for points given a start, and
a 90th-percentile regressor for captaincy upside. Features are rolling player form over
3/6/12 matches (minutes, starts, xG, xA, BPS, defensive contributions...), rolling team
and opponent strength, price and ownership. Everything is lagged so a match never sees
its own result, and there's a test that changes a result and checks its features don't
move.

**Transfer planner** (`optimise.py`). A mixed-integer program over the next four
gameweeks: squad, starting XI, captain, buys and sells for every player and week.
Handles the 2/5/5/3 squad, max three per club, formations, budget, free transfers
rolling over (max five) and -4 hits. Solved with HiGHS through `scipy.optimize.milp`, a
few seconds per plan.

**Availability layer** (`availability.py`). Takes FPL's injury flags as a ceiling on
the chance of playing, and team-news claims (`OUT`, `DOUBT`, `FIT`, `EXPECTED_START`,
`ROTATION_RISK`, `MINUTES_MANAGED`) as nudges in log-odds space, weighted by how
confident the source sounded and how old the news is. The claim-to-probability table
starts as a guess and gets refitted from what actually happened.

## Evaluation

Two separate questions, tested separately.

**Is the points model any good?** Walk-forward backtest: for each gameweek, train
only on matches that kicked off before it, then score. Scored on players who've started
at least once in their last six (scoring the never-plays crowd flatters everyone).

| Season | Forecast | MAE | Rank corr. | Top-20 hit rate | Captain pts | Brier, P(start) |
|---|---|---|---|---|---|---|
| 2024/25 | model | **1.84** | **0.52** | **0.22** | **8.5** | 0.148 |
| 2024/25 | 6-match form | 1.96 | 0.40 | 0.17 | 8.0 | |
| 2025/26 | model | **1.97** | **0.50** | **0.16** | **6.8** | 0.142 |
| 2025/26 | 6-match form | 2.16 | 0.34 | 0.14 | 5.5 | |

"Captain pts" is what the top-ranked player actually scored (before doubling), averaged
over gameweeks 4-38. P(start) is well calibrated: when the model says 75%, players
started 76% of the time.

**The FPL baseline that wasn't.** The archive also stores FPL's own expected points
(`xP`), and on paper it crushes everything: 2024/25 captain picks averaging 12 points.
That's too good, so I checked whether it knows the result. Among defenders who played
90 minutes, a pre-match forecast should barely differ between those who went on to keep
a clean sheet and those who didn't. Mine differs by 0.35 points. The archived FPL
number differs by 1.61. Same story for attackers who scored. It was saved after the
gameweek, when FPL's form-based number already included that week's points, so it's
excluded as a baseline (`backtest.leak_check`). The fair FPL comparison comes from
`ep_next` in the pre-deadline snapshots this project now saves daily.

**Does reading the news help?** This one can't be backtested honestly. The LLM may
already know how last season went, and old tweets and articles weren't saved with
timestamps. So it runs live from now to the end of the season, with three shadow teams
making decisions from the same starting squad:

1. stats model only
2. stats model + FPL injury flags
3. everything, including the LLM's reading of the news

Every decision is logged with a timestamp before the deadline.

Results will go here as the season goes on.

## Running it

```bash
pip install -e ".[dev]"
fpl demo                 # whole pipeline on simulated data, no network needed
pytest

fpl history              # download past seasons
fpl backtest --test-season 2025-26 --mlflow
cp .env.example .env     # add your FPL team id
fpl plan --free-transfers 1
fpl snapshot             # run daily (cron / scheduler) to build the point-in-time record
```

## Layout

```
src/fplagent/
  data/          API client, snapshots, history loaders, simulator
  features.py    leak-free features
  model.py       P(start), P(sub), points given a start
  backtest.py    walk-forward evaluation
  availability.py  news claims + FPL flags -> adjusted probabilities
  optimise.py    multi-week transfer MILP
  pipeline.py    glue
  cli.py         `fpl ...` commands
tests/           including a fake-API run of the live path
```

## Status

Done: data pipeline, points model, backtest, availability layer, transfer planner.

Next: news ingestion and the LLM claim extractor (Llama via Ollama, running
locally), the chat interface over the agent's decisions, signed-in transfers, and a
weekly schedule.

## Notes

- Raw articles, posts and transcripts stay in `data/` and are never committed; they
  belong to the people who wrote them.
- FPL scoring changed in 2025/26 (defensive contributions), so the model sees that
  stat where it exists and recent seasons matter most.
- Historical data comes from [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League).
