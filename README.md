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
    N[Team news, injury<br/>updates, pressers] --> L[Fine-tuned Llama 3.2 3B<br/>reads the news]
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

**Does reading the news help?** I first assumed this couldn't be tested offline. Two
things changed my mind. Llama 3.2's training data stops at the end of 2023, so it has
never seen 2025/26 or this season. And the Premier League website dates every team-news
article, injury update and press-conference write-up. So for each article published
before a deadline, every player it mentions becomes one example, labelled with what FPL
says actually happened that gameweek: started, came off the bench, or didn't play. No
hand labelling, and anyone can rebuild the set (`finetune/dataset.py`).

That gave 2,038 examples from 1,333 articles. Training used 2025/26 plus gameweeks 1-4
of this season. Gameweeks 5-14 were held out.

Out of the box, Llama 3.2 3B was hopeless at this (3-class log loss 2.14, worse than
guessing). After a QLoRA fine-tune (`finetune/train.py`, about 45 minutes on a spot T4 GPU,
roughly $0.40) it dropped to 0.67. A first version that only saw the news, not the stats,
couldn't beat the stats model on its own and added almost nothing when blended with it
(+1.6%). The version that worked puts the stats model's own estimate into the prompt
("Stats model's chance he starts: 31%"), so the LLM learns to adjust a number rather
than guess from scratch.

Did he start? Brier score on the 483 held-out player-gameweeks where an article
mentioned the player, lower is better:

| Forecast | GW 5-14 | GW 5-8 | GW 9-14 |
|---|---|---|---|
| Always say 40% | 0.239 | | |
| Stats model | 0.126 | 0.157 | 0.107 |
| Fine-tuned Llama, on its own | 0.125 | 0.131 | 0.120 |
| Average of the two (log-odds) | **0.112** | **0.127** | **0.103** |

The blend has no fitted weights, so nothing was tuned on the test weeks. It's 11% better
than the stats model (90% interval 4% to 20%, bootstrapping whole gameweeks) and wins in
7 of 10 weeks. Most of the gain comes early in the season, when the stats model has
little current-season data to go on. From gameweek 9 on, the gain is about 4%.

**In the weekly run.** The adapter is exported to GGUF with a small numpy converter
(`finetune/export.py`) and loaded by llama.cpp on top of the same quantised base the
Lambda already uses, so only ~100 MB ships. On 60 held-out examples the Lambda's answers
match the GPU's at training time (correlation 0.98, mean difference 3.7 points), at about
4 seconds per player. Every reading is logged before the deadline with the stats
estimate it started from, so the live season becomes a second test set.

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

## Running on AWS

It runs my actual team, for less than $2 a month, set up entirely from a browser on a
tablet (`infra/`, one CloudFormation stack).

- **Lambda** (container image, 8 GB): the whole agent, plus Llama 3.2 3B Instruct
  (Q4_K_M) running on CPU through llama.cpp. No paid LLM API.
- **EventBridge Scheduler**: a daily run at 06:30 and 18:30 saves a snapshot, collects
  news and, when a deadline is close, books two one-off runs. Two hours before the
  deadline it emails me a briefing (SNS): the transfer, the XI, captain, bench order and
  the news it read. One hour before, it makes the transfer and sets the team.
- **House rules** on top of FPL's: at most one transfer a week and never a points hit.
- **Off switch**: an SSM parameter set to `auto`, `brief` (email only) or `off`.
- **Login**: FPL's refresh token lives in SSM as a SecureString. It rotates on every
  use, so the agent writes the new one back each time.
- **Spending cap**: an AWS Budget of $2 a month. If actual spend reaches it, a deny-all
  IAM policy is attached automatically to every role the stack uses, so it stops itself.
- **GitHub Actions** collects premierleague.com team news three times a day, because
  that site turns away requests from AWS (`.github/workflows/news.yml`). It signs in to
  AWS with GitHub's OIDC token, so there are no stored keys, and its role can only list
  and add files in one S3 folder, only from this repo's main branch.
- **CodeBuild** builds the image, so no Docker is needed locally. The fine-tune runs as
  a SageMaker training job on a spot GPU with a hard time limit.

One thing I learned the hard way: FPL's transfer endpoint has no dry run. A request
with `confirmed: false` still makes the transfer. `account.transfer` now refuses to send
anything unless it's explicitly confirmed.

## Layout

```
src/fplagent/
  data/          API client, snapshots, history loaders, simulator
  features.py    leak-free features
  model.py       P(start), P(sub), points given a start
  backtest.py    walk-forward evaluation
  availability.py  news claims + FPL flags -> adjusted probabilities
  optimise.py    multi-week transfer MILP
  news/          polite crawler, player linking, rule and LLM claim extractors
  finetune/      dataset from FPL outcomes, QLoRA training, SageMaker launch, evaluation
  account.py     signed-in FPL calls (team, transfers)
  agent.py       plan, briefing, execute
  lambda_handler.py  scheduled entry point
  pipeline.py    glue
  cli.py         `fpl ...` commands
infra/           CloudFormation, Dockerfile, CodeBuild spec
tests/           including a fake-API run of the live path
```

## Status

Done: points model and backtest, transfer planner, news collection, claim extraction,
the AWS deployment (live since GW15), and the fine-tuned news reader.

The news reader runs every gameweek in shadow mode: its numbers go in the email but not
into the plan yet (`/fpl-agent/news-reader` switches it). Next: check its logged readings
against what happened and switch it on if they hold up, get text out of the ~40% of club
news pages the extractor currently comes back empty on, and a chat page over the agent's
decisions.

## Notes

- Raw articles, posts and transcripts stay in `data/` and are never committed; they
  belong to the people who wrote them.
- FPL scoring changed in 2025/26 (defensive contributions), so the model sees that
  stat where it exists and recent seasons matter most.
- Historical data comes from [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League).
