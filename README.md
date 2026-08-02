# HN Time Capsule

![hero](hnhero.png)

A Hacker News time capsule that extracts falsifiable AI forecasts from historical discussions, researches what happened, and builds an evidence-linked predictor leaderboard. Also see [the original blog post](https://karpathy.bearblog.dev/auto-grade-hn/) for the idea behind the project.

## What it does

1. Searches HN story titles from February 14, 2015 through February 14, 2020 using a versioned set of artificial-intelligence, capability, application, and robotics terms.
2. Fetches the original article and complete comment tree, preserving immutable HN comment IDs.
3. Extracts atomic, falsifiable forecasts without usernames, engagement metadata, or hindsight evidence.
4. Builds a neutral outcome dossier using mandatory web search and a fixed evidence cutoff.
5. Runs two independent, identity-blind judgments and adjudicates disagreements.
6. Derives bounded scores locally, aggregates independent forecast units, and renders evidence-linked reports.

General opinions, ethical concerns, and technical explanations can be retained as unscored insights, but they do not affect forecast accuracy.

## Vibe code alert

99% of this repo was vibe coded in a few hours with Opus 4.5. Code is provided as is and I don't intend to support it.

## Setup

```bash
# Install dependencies
uv sync

# Set up OpenAI API key into a .env file
echo "OPENAI_API_KEY=your-key-here" > .env
```

## Usage

The main entry point is `pipeline.py`. The stages are resumable and cache paid API artifacts with model, prompt version, input hash, response ID, and evaluation cutoff metadata.

```bash
# Run a small end-to-end sample with a reproducible evidence cutoff
uv run python pipeline.py all --limit 20 --as-of 2026-08-01

# Non-paid collection and prompt generation
uv run python pipeline.py fetch --limit 20
uv run python pipeline.py prompt

# Paid model stages, runnable separately
uv run python pipeline.py extract
uv run python pipeline.py research --as-of 2026-08-01
uv run python pipeline.py judge --as-of 2026-08-01 --graders 2

# Materialize validated records and render static reports
uv run python pipeline.py parse
uv run python pipeline.py render

# Aggregate metered token, cache, web-search, and estimated USD costs.
# An optional unmetered_api_usage.json is disclosed separately, never priced as zero.
uv run python pipeline.py cost

# `analyze` is shorthand for extract + research + judge
uv run python pipeline.py analyze --as-of 2026-08-01

# Use an earlier inclusive story-search cutoff
uv run python pipeline.py all --date 2018-06-15 --as-of 2026-08-01 --limit 20

# Override models or use a separate adjudicator
uv run python pipeline.py judge --model gpt-5-mini --adjudicator-model gpt-5.6-luna --as-of 2026-08-01
```

`extract`, `research`, and `judge` make paid API calls. A full uncapped corpus can be expensive; use `--limit` while developing. Limited fetches are round-robin stratified across publication years and inferred topics rather than simply taking the most popular stories.
Analysis stages run up to 40 articles concurrently by default; use `--analysis-workers` to lower concurrency for stricter API quotas.
HN story discovery and selected article/comment fetching have an independent 40-worker default controlled by `--fetch-workers`.
Prompt generation uses the analysis worker limit, and each story's independent grader calls run concurrently before any required adjudication.
After an `all` run, the terminal prints a consolidated report with wall-clock time, estimated cost, API and web-search usage, story and forecast coverage, resolution and evidence metrics, adjudications, and the qualified leaderboard. When nobody qualifies, it shows the leading provisional records instead.
Long-running stages also stream detailed progress: every serial HN discovery request and response, every story fetch, and every analysis job start and completion. Paid-stage completion lines include cumulative API responses, web searches, estimated cost, and elapsed time. Run Python unbuffered (`python -u`) when output is being redirected or captured.

## Data Directory Structure

```
data/
  2020-02-14/
    frontpage.json              # cached, deduplicated story search
    search.json                 # versioned search terms and date bounds
    run.json                    # run-level reproducibility metadata
    all_claims.json             # materialized claim and insight corpus
    17022963/                   # directory per HN story ID
      meta.json                 # article metadata and topic
      article.txt               # extracted article content
      article_error.txt         # fetch error, when applicable
      comments.json             # comment tree with IDs and timestamps
      extraction_prompt.md      # identity-blind extraction input
      extraction.json           # validated atomic forecasts and insights
      evidence.json             # dated, web-grounded outcome dossier
      judgments.json            # grader votes, adjudication, consensus
      evaluation.json           # report-ready claim records

output/
  index.html
  hall-of-fame.html
  2020-02-14/
    index.html
```

## Methodology

- Extraction selects deterministic source-span IDs; quoted excerpts are reconstructed locally rather than copied by the model.
- Outcomes map symmetrically to `false=-1`, `mostly_false=-0.5`, `mixed=0`, `mostly_true=0.5`, and `true=1`. Unresolved claims are excluded.
- Lead time is displayed separately and never multiplies accuracy.
- Multiple claims by one user in the same article and topic are averaged into one forecast unit.
- Cumulative dated snapshots are deduplicated by source-derived claim identity.
- Track records use empirical-Bayes shrinkage and display an approximate 95% interval.
- Leaderboard eligibility requires five resolved units across at least three articles and three topics.
- Qualified users are ordered by the lower bound of their interval. Individual standout forecasts and provisional records are shown separately.
- Evidence marked sufficient requires at least two independent domains, known publication dates no later than `--as-of`, and URLs returned by the model's web-search tool.
- Evidence sources that fail provenance, date, or cutoff validation are omitted with audit warnings; a dossier with fewer than two remaining domains is downgraded to insufficient.
- Only sufficient-evidence claims are sent to the two graders. Insufficient claims are deterministically recorded as unresolved, and grader disagreements are adjudicated separately.

## Cache cleanup

Cached paid outputs are reused only when their reproducibility metadata matches. Metered response IDs are retained so a response that failed downstream validation can be retrieved and revalidated without another model charge. If an upstream input or cutoff changes, clean that stage and its downstream artifacts explicitly:

```bash
# Clean research, judgments, materialized claims, and reports for one story
uv run python pipeline.py clean --clean-stage research --article 17022963

# Clean extraction and every downstream stage for the date
uv run python pipeline.py clean --clean-stage extract
```

## Tests

The local suite does not call the network or OpenAI API:

```bash
uv run python -m unittest discover -s tests -v
```

## License

MIT