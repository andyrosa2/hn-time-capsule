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
Long-running stages also stream detailed progress: every serial HN discovery request and response, every story fetch, and every analysis job start and completion. Paid-stage completion lines include that item's elapsed time, whole-stage elapsed time, cumulative API responses, web searches, and estimated cost. Run Python unbuffered (`python -u`) when output is being redirected or captured.

## Measured model cost and speed

These are observed results from the local 300-story corpus on August 2, 2026. Luna and DeepSeek used 40 analysis workers; MiMo used 10. Each stage's Completed/Errors/Cost/Time/Throughput/Cost per story are scoped to that stage alone; **End-to-end** rolls the same six numbers up to only the stories that finished extraction, research, and judgment. Time is running time, not wall-clock span: it is the time between a stage's first and last billed record with idle gaps longer than 30 minutes removed, so a genuine stall (an API key budget limit, a manual resume) doesn't get counted as work, while normal lulls between concurrent workers finishing do. Errors counts distinct stories billed at that stage whose artifact does not currently exist (a story can be billed more than once before it produces a usable result, or not at all).

| Run | Effort | Stage | Completed | Errors | Cost | Time | Throughput | Cost / story |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt-5.6-luna` | medium | Extract | 300 | 0 | $3.059 | 0.33 hr | 897/hr | $0.010 |
| `gpt-5.6-luna` | medium | Research | 300 | 0 | $26.440 | 0.43 hr | 703/hr | $0.088 |
| `gpt-5.6-luna` | medium | Judge | 300 | 0 | $0.924 | 0.39 hr | 776/hr | $0.003 |
| `gpt-5.6-luna` | medium | **End-to-end** | **300** | **0** | **$30.424** | **0.52 hr** | **574/hr** | **$0.101** |
| `deepseek/deepseek-v4-pro` | xhigh | Extract | 131 | 9 | $6.277 | 1.33 hr | 98/hr | $0.048 |
| `deepseek/deepseek-v4-pro` | xhigh | Research | 114 | 5 | $11.387 | 1.17 hr | 98/hr | $0.100 |
| `deepseek/deepseek-v4-pro` | xhigh | Judge | 114 | 0 | $1.385 | 0.15 hr | 782/hr | $0.012 |
| `deepseek/deepseek-v4-pro` | xhigh | **End-to-end** | **114** | **186** | **$18.084** | **2.67 hr** | **43/hr** | **$0.159** |
| `xiaomi/mimo-v2.5` | provider default | Extract | 120 | 179 | $1.044 | 2.72 hr | 44/hr | $0.009 |
| `xiaomi/mimo-v2.5` | provider default | Research | 120 | 16 | $2.033 | 0.39 hr | 306/hr | $0.017 |
| `xiaomi/mimo-v2.5` | provider default | Judge | 120 | 0 | $0.115 | 0.10 hr | 1,262/hr | $0.001 |
| `xiaomi/mimo-v2.5` | provider default | **End-to-end** | **120** | **180** | **$3.192** | **3.58 hr** | **34/hr** | **$0.027** |

The rows are not a quality comparison; they measure completion and cost, not forecast accuracy. `gpt-5.6-luna` finished the full 300-story corpus cleanly (0 errors at every stage) with no gap over 30 minutes anywhere. `deepseek/deepseek-v4-pro` finished 114 stories end to end. It produced 131 extraction artifacts, but 17 did not receive evidence: five had billed research attempts without a usable artifact and 12 were not admitted before the cost cap. Those 17 were left incomplete rather than mixed into the final cohort because the evidence prompt changed from v3.0 to v3.1 before retries. All 114 completed stories use the v3.0 evidence prompt and produced 820 claims, including 359 resolved claims. DeepSeek's full ledger cost was $20.927; the End-to-end row attributes $18.084 to the 114 completed stories, while stage rows similarly exclude spend on stories without that stage's artifact.

`xiaomi/mimo-v2.5` stopped partway through the corpus: the OpenRouter key hit its budget limit during the first research pass (widespread `403 Forbidden` responses), on top of some earlier malformed/incomplete extractions. 120 stories finished all three stages; the other 180 were deliberately trimmed back to only their (free) fetched article and generated prompt, so a future run that adds more MiMo stories does full fresh work rather than reusing partially-paid-for pieces. That trim is why MiMo's Extract row shows 179 errors: it blends genuinely failed extraction attempts with the extractions that succeeded but were discarded because research or judgment never completed for that story. MiMo's Extract row excludes a roughly 3.4-hour gap within the extraction records themselves (07:40-10:24, then nothing until 13:46, most likely spanning the OpenRouter budget-limit period); a later, separate, since-stopped attempt to resume the run only added about 12 more seconds at the very end of that window. Its smoke test (a separate single-story run, not part of the 300-story corpus above) completed one story end to end in 3m17s for $0.093, with nothing failing.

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
- Research records `decidable_at`, the earliest time an outcome could be established from public evidence. Claims demonstrably decidable on or before their comment time are marked `already_decided`, remain visible for audit, and are excluded from accuracy scores and lead-time statistics. Same-day claims require timezone-aware timestamps to establish ordering; otherwise they remain insufficient rather than being falsely excluded.
- Evidence sources that fail provenance, date, or cutoff validation are omitted with audit warnings; a dossier with fewer than two remaining domains is downgraded to insufficient.
- Only sufficient-evidence claims that became decidable after they were written are sent to the two graders. Insufficient claims are deterministically recorded as unresolved, already-decided claims are deterministically excluded, and grader disagreements are adjudicated separately.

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
