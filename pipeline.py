"""
HN Time Capsule Pipeline

Stages:
1. fetch    - Search stories and fetch articles/comments
2. prompt   - Build identity-blind extraction prompts
3. extract  - Extract atomic forecasts without hindsight
4. research - Build cited outcome dossiers
5. judge    - Run independent judgments and adjudication
6. parse    - Materialize claim-level evaluations
7. render   - Generate HTML reports
"""

import html
import hashlib
import json
import math
import os
import re
import shutil
import threading
import time
import urllib.request
import urllib.error
import urllib.parse
from calendar import monthrange
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import requests


# -----------------------------------------------------------------------------
# Data structures
# -----------------------------------------------------------------------------

@dataclass
class Article:
    rank: int
    title: str
    url: str
    hn_url: str
    points: int
    author: str
    comment_count: int
    item_id: str
    published_at: str = ""
    topic: str = "general"


@dataclass
class Comment:
    id: str
    author: str
    text: str
    created_at: str = ""
    children: list = field(default_factory=list)

    def to_dict(self):
        return {
            'id': self.id,
            'author': self.author,
            'text': self.text,
            'created_at': self.created_at,
            'children': [c.to_dict() for c in self.children]
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            id=d['id'],
            author=d['author'],
            text=d['text'],
            created_at=d.get('created_at', ''),
            children=[cls.from_dict(c) for c in d.get('children', [])]
        )


SCHEMA_VERSION = 3
EXTRACTION_PROMPT_VERSION = "3.2"
EVIDENCE_PROMPT_VERSION = "3.1"
NO_SEARCH_EVIDENCE_PROMPT_VERSION = "1.0"
JUDGMENT_PROMPT_VERSION = "3.2"
MIN_RESOLVED_FORECASTS = 5
MIN_DISTINCT_ARTICLES = 3
MIN_DISTINCT_TOPICS = 3
PRIOR_STRENGTH = 5.0
RESEARCH_SCOPE_ALL = "all_claims"
RESEARCH_SCOPE_LEADERBOARD = "leaderboard_relevant"
RESEARCH_METHOD_WEB = "web_search"
RESEARCH_METHOD_NO_SEARCH = "model_knowledge"
DEFAULT_NO_SEARCH_MODEL = "gpt-5.6-sol"
LONG_CONTEXT_THRESHOLD = 272_000
WEB_SEARCH_COST_USD = 0.01
PRICING_VERSION = "2026-08-01"
MODEL_PRICING = {
    "gpt-5.6-luna": {
        "short": {"input": 0.20, "cached": 0.02, "cache_write": 0.25, "output": 1.20},
        "long": {"input": 0.40, "cached": 0.04, "cache_write": 0.50, "output": 1.80},
    },
    "gpt-5.6-terra": {
        "short": {"input": 2.00, "cached": 0.20, "cache_write": 2.50, "output": 12.00},
        "long": {"input": 4.00, "cached": 0.40, "cache_write": 5.00, "output": 18.00},
    },
    "gpt-5.6-sol": {
        "short": {"input": 5.00, "cached": 0.50, "cache_write": 6.25, "output": 30.00},
        "long": {"input": 10.00, "cached": 1.00, "cache_write": 12.50, "output": 45.00},
    },
}
API_USAGE_LOCK = threading.Lock()
DATA_ROOT = Path("data")
OUTPUT_ROOT = Path("output")
STOP_AFTER_COST_USD = None

FORECAST_CATEGORIES = (
    "capabilities",
    "adoption",
    "economics",
    "labor",
    "safety",
    "governance",
    "hardware",
    "robotics",
    "media",
    "other",
)

OUTCOME_SCORES = {
    "false": -1.0,
    "mostly_false": -0.5,
    "mixed": 0.0,
    "mostly_true": 0.5,
    "true": 1.0,
}

OPENROUTER_MODEL_PREFIXES = ("deepseek/", "xiaomi/")


def is_openrouter_model(model: str) -> bool:
    """Return whether a model is served through the OpenRouter adapter."""
    return model.startswith(OPENROUTER_MODEL_PREFIXES)


def normalize_text(value: str) -> str:
    """Normalize whitespace for deterministic IDs and exact-quote checks."""
    return re.sub(r"\s+", " ", value).strip()


def source_spans(value: str) -> list[str]:
    """Split source text into stable sentence-like spans for model selection."""
    normalized = normalize_text(value)
    if not normalized:
        return []
    return [
        span for span in re.split(r"(?<=[.!?;:])\s+(?=\S)", normalized)
        if span
    ]


def text_digest(value: str) -> str:
    """Hash an exact paid-stage input for cache invalidation."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def stable_claim_id(comment_id: str, quote: str) -> str:
    """Build a source-derived identity that survives model paraphrase changes."""
    digest = text_digest(normalize_text(quote).casefold())[:16]
    return f"{comment_id}:{digest}"


def canonical_url(value: str) -> str:
    """Normalize a web URL for citation membership and duplicate checks."""
    parsed = urllib.parse.urlsplit(normalize_text(value))
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid URL: {value!r}")
    path = parsed.path.rstrip("/") or "/"
    return urllib.parse.urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), path, parsed.query, ""))


def source_url_key(value: str) -> tuple[str, str, str]:
    """Match equivalent HTTP source URLs across scheme and www redirects."""
    parsed = urllib.parse.urlsplit(canonical_url(value))
    hostname = (parsed.hostname or "").casefold().removeprefix("www.")
    port = f":{parsed.port}" if parsed.port else ""
    return f"{hostname}{port}", parsed.path, parsed.query


def source_url_fingerprints(value: str) -> set[tuple[str, ...]]:
    """Build strict URL keys plus host-scoped stable content identifiers."""
    hostname, path, query = source_url_key(value)
    fingerprints = {("url", hostname, path, query)}
    content_ids = re.findall(r"(?i)(?<![0-9a-f])[0-9a-f]{16,}(?![0-9a-f])", path)
    fingerprints.update(("content-id", hostname, content_id.casefold()) for content_id in content_ids)
    return fingerprints


def source_url_was_consulted(value: str, consulted_urls: set[tuple[str, ...]]) -> bool:
    return not source_url_fingerprints(value).isdisjoint(consulted_urls)


def api_usage_record(raw_response: dict, context: dict | None = None) -> dict:
    """Extract billable usage and estimate standard-tier cost at published rates."""
    usage = raw_response.get("usage") or {}
    input_details = usage.get("input_tokens_details") or {}
    input_tokens = int(usage.get("input_tokens") or 0)
    cached_tokens = int(input_details.get("cached_tokens") or 0)
    cache_write_tokens = int(input_details.get("cache_write_tokens") or 0)
    uncached_input_tokens = max(0, input_tokens - cached_tokens - cache_write_tokens)
    output_tokens = int(usage.get("output_tokens") or 0)
    server_tool_use = usage.get("server_tool_use_details") or usage.get("server_tool_use") or {}
    web_search_calls = int(server_tool_use.get("web_search_requests") or sum(
        output.get("type") in {"web_search_call", "openrouter:web_search"}
        for output in raw_response.get("output", [])
    ))
    model = str(raw_response.get("model") or "")
    service_tier = str(raw_response.get("service_tier") or "default")
    rate_key = next((key for key in MODEL_PRICING if model.startswith(key)), None)
    estimated_cost = None
    context_band = "long" if input_tokens > LONG_CONTEXT_THRESHOLD else "short"
    if isinstance(usage.get("cost"), (int, float)):
        estimated_cost = float(usage["cost"])
    elif rate_key and service_tier in {"default", "auto"}:
        rates = MODEL_PRICING[rate_key][context_band]
        estimated_cost = (
            uncached_input_tokens * rates["input"]
            + cached_tokens * rates["cached"]
            + cache_write_tokens * rates["cache_write"]
            + output_tokens * rates["output"]
        ) / 1_000_000 + web_search_calls * WEB_SEARCH_COST_USD

    return {
        **(context or {}),
        "response_id": raw_response.get("id"),
        "model": model,
        "service_tier": service_tier,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pricing_version": PRICING_VERSION,
        "context_band": context_band,
        "input_tokens": input_tokens,
        "uncached_input_tokens": uncached_input_tokens,
        "cached_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": int(
            (usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
        ),
        "web_search_calls": web_search_calls,
        "estimated_cost_usd": round(estimated_cost, 8) if estimated_cost is not None else None,
    }


def append_api_usage(path: Path, record: dict) -> None:
    """Append one response's usage before downstream validation can fail."""
    with API_USAGE_LOCK:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")


def enforce_api_budget(usage_log: Path) -> None:
    """Apply a soft admission limit using only spend already recorded in the ledger."""
    if STOP_AFTER_COST_USD is None:
        return
    with API_USAGE_LOCK:
        spent = summarize_api_usage(usage_log)["totals"]["estimated_cost_usd"]
    if spent >= STOP_AFTER_COST_USD:
        raise RuntimeError(
            f"API cost limit reached: recorded=${spent:.6f}, "
            f"stop-after=${STOP_AFTER_COST_USD:.2f}"
        )


def summarize_api_usage(path: Path, unmetered_path: Path | None = None) -> dict:
    """Aggregate an append-only API usage ledger by stage."""
    records = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
    totals = {
        "responses": len(records),
        "input_tokens": sum(item["input_tokens"] for item in records),
        "cached_tokens": sum(item["cached_tokens"] for item in records),
        "cache_write_tokens": sum(item["cache_write_tokens"] for item in records),
        "output_tokens": sum(item["output_tokens"] for item in records),
        "reasoning_tokens": sum(item["reasoning_tokens"] for item in records),
        "web_search_calls": sum(item["web_search_calls"] for item in records),
        "estimated_cost_usd": round(sum(
            item["estimated_cost_usd"] or 0 for item in records
        ), 6),
        "unpriced_responses": sum(item["estimated_cost_usd"] is None for item in records),
    }
    stages = {}
    for record in records:
        stage = record.get("stage", "unknown")
        bucket = stages.setdefault(stage, {"responses": 0, "estimated_cost_usd": 0.0})
        bucket["responses"] += 1
        bucket["estimated_cost_usd"] += record["estimated_cost_usd"] or 0
    for bucket in stages.values():
        bucket["estimated_cost_usd"] = round(bucket["estimated_cost_usd"], 6)
    summary = {
        "pricing_version": PRICING_VERSION,
        "pricing_source": "https://developers.openai.com/api/docs/pricing",
        "totals": totals,
        "stages": stages,
    }
    if unmetered_path and unmetered_path.exists():
        with open(unmetered_path, encoding="utf-8") as f:
            summary["unmetered"] = json.load(f)
    return summary


def latest_api_usage_records(path: Path, stage: str, model: str) -> dict[str, dict]:
    """Index the latest metered responses for a stage without charging again."""
    latest = {}
    if not path.exists():
        return latest
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            article_id = record.get("article_id")
            if (
                record.get("stage") == stage
                and article_id
                and str(record.get("model", "")).startswith(model)
                and record.get("response_id")
            ):
                latest[str(article_id)] = record
    return latest


def load_api_usage_records(path: Path) -> list[dict]:
    """Load a stable usage-ledger snapshot for concurrent resume checks."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def latest_matching_api_usage(records: list[dict], stage: str, model: str,
                              **context) -> dict | None:
    """Find the latest response matching a precise stage context."""
    for record in reversed(records):
        if (
            record.get("stage") == stage
            and str(record.get("model", "")).startswith(model)
            and record.get("response_id")
            and all(record.get(key) == value for key, value in context.items())
        ):
            return record
    return None


def iter_comments(comments: list[Comment]):
    """Yield a comment tree depth-first."""
    for comment in comments:
        yield comment
        yield from iter_comments(comment.children)


def comment_index(comments: list[Comment]) -> dict[str, Comment]:
    """Index comments by immutable HN item ID and reject corrupt caches."""
    result = {}
    for comment in iter_comments(comments):
        if not comment.id or comment.id in result:
            raise ValueError(f"Duplicate or missing comment ID: {comment.id!r}")
        result[comment.id] = comment
    return result


class ArticleTextParser(HTMLParser):
    """Extract main text content from article HTML."""

    def __init__(self):
        super().__init__()
        self.text_parts = []
        self.skip_tags = {'script', 'style', 'nav', 'header', 'footer', 'aside', 'noscript', 'iframe'}
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.skip_tags:
            self.skip_depth += 1
        if tag == 'br':
            self.text_parts.append('\n')

    def handle_endtag(self, tag):
        if tag in self.skip_tags and self.skip_depth > 0:
            self.skip_depth -= 1
        if tag in ('p', 'div', 'article', 'section', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6'):
            self.text_parts.append('\n\n')

    def handle_data(self, data):
        if self.skip_depth > 0:
            return
        text = data.strip()
        if text:
            self.text_parts.append(text + ' ')

    def get_text(self) -> str:
        text = ''.join(self.text_parts)
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' +\n', '\n', text)
        return text.strip()


SEARCH_TERMS = (
    "ai",
    '"artificial intelligence"',
    '"machine learning"',
    '"deep learning"',
    '"neural network"',
    '"language model"',
    "gpt",
    "transformer",
    "robot",
    '"self-driving"',
)
SEARCH_VERSION = "3.2"
GPT2_LAUNCH_DATE = date(2019, 2, 14)
SEARCH_END_DATE = GPT2_LAUNCH_DATE.replace(year=GPT2_LAUNCH_DATE.year + 1)
SEARCH_START_DATE = SEARCH_END_DATE.replace(year=SEARCH_END_DATE.year - 5)
AI_TITLE_PATTERN = re.compile(
    r"\b(?:AI|artificial intelligence|machine learning|deep learning|neural networks?|"
    r"language models?|GPT(?:-?\d+)?|transformers?|robot(?:s|ics)?|self-driving"
    r")\b",
    re.IGNORECASE,
)

STORY_TOPIC_PATTERNS = (
    ("safety", re.compile(r"\b(?:alignment|existential|catastroph|AI safety|bias|misinformation)\b", re.I)),
    ("governance", re.compile(r"\b(?:regulat|policy|ethic|surveillance|privacy|weapon)\w*\b", re.I)),
    ("labor", re.compile(r"\b(?:job|labor|labour|work|employment|automation|wage)\w*\b", re.I)),
    ("hardware", re.compile(r"\b(?:GPU|TPU|chip|hardware|compute|semiconductor)\w*\b", re.I)),
    ("robotics", re.compile(r"\b(?:robot|self-driving|autonomous vehicle|drone)\w*\b", re.I)),
    ("media", re.compile(r"\b(?:voice|image|video|music|deepfake|generative|art)\w*\b", re.I)),
    ("capabilities", re.compile(r"\b(?:GPT|transformer|language model|deep learning|neural|benchmark|chess|Go)\w*\b", re.I)),
    ("adoption", re.compile(r"\b(?:product|startup|business|application|assistant)\w*\b", re.I)),
)


def infer_story_topic(title: str) -> str:
    """Classify a title into a stable sampling stratum."""
    for topic, pattern in STORY_TOPIC_PATTERNS:
        if pattern.search(title):
            return topic
    return "general"


def stratified_articles(articles: list[Article], limit: int) -> list[Article]:
    """Round-robin across publication years and topics for limited runs."""
    if limit <= 0:
        return []
    strata = {}
    for article in articles:
        year = article.published_at[:4] or "unknown"
        strata.setdefault((year, article.topic), []).append(article)

    selected = []
    keys = sorted(strata)
    while len(selected) < limit:
        added = False
        for key in keys:
            if strata[key] and len(selected) < limit:
                selected.append(strata[key].pop(0))
                added = True
        if not added:
            break
    return sorted(selected, key=lambda article: article.rank)


def search_hn_stories(end_date: date = SEARCH_END_DATE, max_workers: int = 40) -> list[Article]:
    """Search HN story titles for AI terms in the five years ending one year after GPT-2."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    jobs = []
    month_start = SEARCH_START_DATE
    while month_start <= end_date:
        if month_start.month == 12:
            next_month = date(month_start.year + 1, 1, 1)
        else:
            next_month = date(month_start.year, month_start.month + 1, 1)

        window_start = max(month_start, SEARCH_START_DATE)
        window_end = min(next_month, end_date)
        start_timestamp = int(datetime.combine(window_start, datetime.min.time(), tzinfo=timezone.utc).timestamp())
        end_timestamp = int(datetime.combine(window_end, datetime.min.time(), tzinfo=timezone.utc).timestamp())
        if next_month > end_date:
            end_timestamp += 86400
        for term in SEARCH_TERMS:
            jobs.append((len(jobs) + 1, window_start, window_end, start_timestamp, end_timestamp, term))
        month_start = next_month

    started_at = time.perf_counter()
    print(
        f"Discovery plan: {len(jobs) // len(SEARCH_TERMS)} monthly windows x "
        f"{len(SEARCH_TERMS)} terms = {len(jobs)} queries with {max_workers} workers",
        flush=True,
    )

    def search_job(job):
        query_number, window_start, window_end, start_timestamp, end_timestamp, term = job
        hits = []
        page = 0
        while True:
            request_started_at = time.perf_counter()
            print(
                f"[discovery {query_number}/{len(jobs)}] "
                f"window={window_start.isoformat()}..{window_end.isoformat()} "
                f"term={term!r} page={page + 1} requesting...",
                flush=True,
            )
            response = requests.get(
                "https://hn.algolia.com/api/v1/search_by_date",
                params={
                    "query": term,
                    "tags": "story",
                    "restrictSearchableAttributes": "title",
                    "numericFilters": f"created_at_i>={start_timestamp},created_at_i<{end_timestamp}",
                    "hitsPerPage": 100,
                    "page": page,
                },
                timeout=30,
            )
            response.raise_for_status()
            result = response.json()
            page_hits = result.get("hits", [])
            hits.extend(page_hits)
            page += 1
            print(
                f"[discovery {query_number}/{len(jobs)}] received "
                f"hits={len(page_hits)} pages={page}/{result.get('nbPages', 0)} "
                f"request={time.perf_counter() - request_started_at:.1f}s "
                f"elapsed={format_duration(time.perf_counter() - started_at)}",
                flush=True,
            )
            if page >= result.get("nbPages", 0):
                return query_number, hits, page

    results = {}
    candidate_ids = set()
    pages_fetched = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(search_job, job) for job in jobs]
        for completed, future in enumerate(as_completed(futures), start=1):
            query_number, hits, page_count = future.result()
            results[query_number] = hits
            pages_fetched += page_count
            candidate_ids.update(
                str(hit["objectID"])
                for hit in hits
                if AI_TITLE_PATTERN.search(hit.get("title") or "")
                and (hit.get("num_comments") or 0) > 0
            )
            print(
                f"[discovery done {completed}/{len(jobs)}] query={query_number} "
                f"candidates={len(candidate_ids)} pages={pages_fetched} "
                f"elapsed={format_duration(time.perf_counter() - started_at)}",
                flush=True,
            )

    stories = {}
    for query_number in sorted(results):
        for hit in results[query_number]:
            title = hit.get("title") or ""
            comment_count = hit.get("num_comments") or 0
            if not AI_TITLE_PATTERN.search(title) or comment_count == 0:
                continue
            item_id = str(hit["objectID"])
            hn_url = f"https://news.ycombinator.com/item?id={item_id}"
            stories[item_id] = Article(
                rank=0,
                title=title,
                url=hit.get("url") or hn_url,
                hn_url=hn_url,
                points=hit.get("points") or 0,
                author=hit.get("author") or "[deleted]",
                comment_count=comment_count,
                item_id=item_id,
                published_at=hit.get("created_at") or "",
                topic=infer_story_topic(title),
            )

    articles = sorted(
        stories.values(),
        key=lambda article: (-article.points, -article.comment_count, article.published_at),
    )
    for rank, article in enumerate(articles, start=1):
        article.rank = rank
    print(
        f"Discovery complete: {len(articles)} unique candidates from {pages_fetched} pages "
        f"in {format_duration(time.perf_counter() - started_at)}",
        flush=True,
    )
    return articles


def search_cache_metadata(end_date: date) -> dict:
    """Describe the query semantics that produced a cached story index."""
    return {
        "search_version": SEARCH_VERSION,
        "start_date": SEARCH_START_DATE.isoformat(),
        "end_date": end_date.isoformat(),
        "terms": list(SEARCH_TERMS),
    }


def fetch_comments(item_id: str) -> list[Comment]:
    """Fetch all comments for an HN item using Algolia API."""
    url = f"https://hn.algolia.com/api/v1/items/{item_id}"
    print(f"  Fetching comments: {item_id}")
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=30) as response:
        data = json.loads(response.read().decode("utf-8"))

    def parse_children(children) -> list[Comment]:
        comments = []
        for child in children:
            if child.get("type") != "comment" or child.get("text") is None:
                continue
            comment = Comment(
                id=str(child.get("id", "")),
                author=child.get("author") or "[deleted]",
                text=clean_html_to_text(child.get("text", "")),
                created_at=child.get("created_at") or "",
                children=parse_children(child.get("children", [])),
            )
            comments.append(comment)
        return comments

    return parse_children(data.get("children", []))


MAX_ARTICLE_CHARS = 15000


def fetch_article_content(url: str) -> tuple[str, str | None]:
    """Fetch and extract text from article URL. Returns (text, error)."""
    if not url.startswith(('http://', 'https://')):
        return "", "Not a web URL"
    if any(x in url for x in ['.pdf', 'youtube.com', 'youtu.be', 'twitter.com', 'x.com']):
        return "", f"Skipped URL type"

    print(f"  Fetching article: {url[:60]}...")
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as response:
            content_type = response.headers.get('Content-Type', '')
            if 'text/html' not in content_type and 'application/xhtml' not in content_type:
                return "", f"Not HTML: {content_type}"
            data = response.read(5 * 1024 * 1024)
            try:
                page_html = data.decode('utf-8')
            except UnicodeDecodeError:
                page_html = data.decode('latin-1', errors='replace')

        page_html = html.unescape(page_html)
        parser = ArticleTextParser()
        parser.feed(page_html)
        text = parser.get_text()

        if len(text) < 100:
            return "", "Article too short or failed to extract"

        if len(text) > MAX_ARTICLE_CHARS:
            truncate_at = text.rfind('. ', MAX_ARTICLE_CHARS - 500, MAX_ARTICLE_CHARS)
            if truncate_at == -1:
                truncate_at = MAX_ARTICLE_CHARS
            text = text[:truncate_at + 1] + "\n\n[TRUNCATED]"

        return text, None

    except urllib.error.HTTPError as e:
        return "", f"HTTP {e.code}"
    except urllib.error.URLError as e:
        return "", f"URL error: {e.reason}"
    except Exception as e:
        return "", f"{type(e).__name__}: {e}"


def clean_html_to_text(text: str) -> str:
    """Convert HN comment HTML to clean text."""
    text = html.unescape(text)
    text = re.sub(r'<a href="([^"]+)"[^>]*>([^<]+)</a>', r'[\2](\1)', text)
    text = re.sub(r'<i>([^<]+)</i>', r'*\1*', text)
    text = re.sub(r'<b>([^<]+)</b>', r'**\1**', text)
    text = re.sub(r'<code>([^<]+)</code>', r'`\1`', text)
    text = text.replace("<p>", "\n\n").replace("</p>", "")
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


# -----------------------------------------------------------------------------
# Prompt generation
# -----------------------------------------------------------------------------

PROMPT_TEMPLATE = """Extract forecasts from this historical article and discussion using only information
that was available when each comment was written. This is an extraction pass, not a hindsight evaluation.

Rules:
- Extract every explicit, falsifiable claim about a future AI-related outcome.
- Split comments containing multiple independent forecasts into atomic claims.
- Select the shortest ordered sequence of supplied span_ids that expresses each claim.
- Use a distinct source span sequence for each forecast extracted from the same comment.
- Return only supplied comment_id and span_ids values; never emit or infer a username.
- Do not turn advice, ethical concern, technical explanation, hope, or general opinion into a forecast.
- Put valuable non-forecast observations in insights instead; insights are never scored.
- Use an empty list when no qualifying forecasts or insights exist.
- Do not assess whether a forecast later proved correct.
"""


def strict_object(properties: dict) -> dict:
    """Build the strict object shape required by Responses structured output."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


CLAIM_EXTRACTION_SCHEMA = strict_object({
    "summary": {"type": "string"},
    "interestingness": {"type": "integer", "minimum": 0, "maximum": 10},
    "claims": {
        "type": "array",
        "items": strict_object({
            "comment_id": {"type": "string"},
            "span_ids": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
            },
            "claim": {"type": "string"},
            "category": {"type": "string", "enum": list(FORECAST_CATEGORIES)},
            "horizon": {"type": "string"},
        }),
    },
    "insights": {
        "type": "array",
        "items": strict_object({
            "comment_id": {"type": "string"},
            "span_ids": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
            },
            "insight": {"type": "string"},
            "kind": {
                "type": "string",
                "enum": ["technical_analysis", "ethical_concern", "contemporaneous_fact", "other"],
            },
        }),
    },
})


def comments_to_markdown(comments: list[Comment], indent: int = 0) -> str:
    """Convert comments to anonymous markdown while preserving immutable IDs."""
    lines = []
    for comment in comments:
        prefix = "  " * indent
        created_at = f", created_at={comment.created_at}" if comment.created_at else ""
        lines.append(f"{prefix}- [comment_id={comment.id}{created_at}]")
        lines.extend(
            f"{prefix}  - [span_id=s{index}] {span}"
            for index, span in enumerate(source_spans(comment.text), start=1)
        )
        if comment.children:
            lines.append(comments_to_markdown(comment.children, indent + 1))
    return "\n\n".join(lines)


def generate_prompt(article: Article, article_text: str, article_error: str | None,
                    comments: list[Comment]) -> str:
    """Generate an identity-blind, ex-ante forecast extraction prompt."""
    lines = [
        PROMPT_TEMPLATE,
        f"# {article.title}",
        "",
        "## Article Info",
        "",
        f"- **Original URL**: {article.url}",
        f"- **HN Discussion**: {article.hn_url}",
        f"- **Published**: {article.published_at or 'Unknown'}",
        "",
        "## Article Content",
        "",
    ]

    if article_error:
        lines.append(f"*Could not fetch article: {article_error}*")
    else:
        lines.append(article_text)

    lines.extend([
        "",
        "## HN Discussion",
        "",
        comments_to_markdown(comments),
    ])

    return "\n".join(lines)


def _validated_comment_reference(
        raw: dict, comments_by_id: dict[str, Comment]) -> tuple[Comment, str]:
    comment_id = str(raw.get("comment_id", ""))
    comment = comments_by_id.get(comment_id)
    if comment is None:
        raise ValueError(f"Unknown comment_id in extraction: {comment_id!r}")

    span_ids = raw.get("span_ids")
    if not isinstance(span_ids, list) or not span_ids:
        raise ValueError(f"Missing source spans for comment_id {comment_id}")
    spans = source_spans(comment.text)
    expected_ids = [f"s{index}" for index in range(1, len(spans) + 1)]
    try:
        positions = [expected_ids.index(str(span_id)) for span_id in span_ids]
    except ValueError as exc:
        unknown_ids = [str(span_id) for span_id in span_ids if str(span_id) not in expected_ids]
        raise ValueError(
            f"Unknown source spans {unknown_ids} for comment_id {comment_id}; "
            f"valid span_ids are {expected_ids}"
        ) from exc
    if positions != sorted(set(positions)):
        raise ValueError(f"Source spans must be unique and ordered for comment_id {comment_id}")
    quote_parts = [spans[positions[0]]]
    for previous, position in zip(positions, positions[1:]):
        separator = " " if position == previous + 1 else " [...] "
        quote_parts.extend([separator, spans[position]])
    quote = "".join(quote_parts)
    return comment, quote


def validate_extraction(payload: dict, comments: list[Comment], article: Article,
                        allow_invalid_insights: bool = False,
                        allow_invalid_claims: bool = False) -> dict:
    """Join model output to source identities and reject hallucinated records."""
    if not isinstance(payload, dict):
        raise ValueError("Extraction must be a JSON object")
    if isinstance(payload.get("interestingness"), bool) or not isinstance(payload.get("interestingness"), int):
        raise ValueError("interestingness must be an integer")
    if not 0 <= payload["interestingness"] <= 10:
        raise ValueError("interestingness must be between 0 and 10")

    comments_by_id = comment_index(comments)
    claims = []
    seen_claim_ids = set()
    warnings = []
    for raw in payload.get("claims", []):
        try:
            comment, quote = _validated_comment_reference(raw, comments_by_id)
            claim = normalize_text(str(raw.get("claim", "")))
            category = raw.get("category")
            if not claim or category not in FORECAST_CATEGORIES:
                raise ValueError(f"Invalid claim for comment_id {comment.id}")
            claim_id = stable_claim_id(comment.id, quote)
            if claim_id in seen_claim_ids:
                raise ValueError(f"Duplicate extracted claim: {claim_id}")
        except ValueError as exc:
            if not allow_invalid_claims:
                raise
            warnings.append(f"Skipped invalid claim: {exc}")
            continue
        seen_claim_ids.add(claim_id)
        claims.append({
            "claim_id": claim_id,
            "comment_id": comment.id,
            "author": comment.author,
            "comment_created_at": comment.created_at or article.published_at,
            "quote": quote,
            "claim": claim,
            "category": category,
            "horizon": normalize_text(str(raw.get("horizon", ""))),
        })

    insights = []
    seen_insight_ids = set()
    for raw in payload.get("insights", []):
        try:
            comment, quote = _validated_comment_reference(raw, comments_by_id)
        except ValueError as exc:
            if not allow_invalid_insights:
                raise
            warnings.append(f"Skipped invalid insight: {exc}")
            continue
        insight = normalize_text(str(raw.get("insight", "")))
        if not insight:
            raise ValueError(f"Empty insight for comment_id {comment.id}")
        insight_id = stable_claim_id(comment.id, f"insight:{quote}")
        if insight_id in seen_insight_ids:
            if not allow_invalid_insights:
                raise ValueError(f"Duplicate extracted insight: {insight_id}")
            warnings.append(f"Skipped duplicate extracted insight: {insight_id}")
            continue
        seen_insight_ids.add(insight_id)
        insights.append({
            "insight_id": insight_id,
            "comment_id": comment.id,
            "author": comment.author,
            "quote": quote,
            "insight": insight,
            "kind": raw["kind"],
        })

    result = {
        "schema_version": SCHEMA_VERSION,
        "article_id": article.item_id,
        "summary": normalize_text(str(payload.get("summary", ""))),
        "interestingness": payload["interestingness"],
        "claims": claims,
        "insights": insights,
    }
    if warnings:
        result["warnings"] = warnings
    return result


def build_extraction_repair_prompt(prompt: str, payload: dict, error: ValueError) -> str:
    """Request one complete correction while preserving the original source prompt."""
    return (
        f"{prompt}\n\n"
        "## Correct a rejected extraction\n\n"
        f"Validation error: {error}\n\n"
        "Return the complete extraction again after correcting that error. Use only span_ids listed "
        "under the same comment_id, and never reuse one span sequence for multiple records. "
        "Do not omit otherwise valid records.\n\n"
        "Rejected JSON:\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


SOURCE_SCHEMA = strict_object({
    "url": {"type": "string"},
    "title": {"type": "string"},
    "published_at": {"type": "string"},
    "excerpt": {"type": "string"},
})

EVIDENCE_SCHEMA = strict_object({
    "claims": {
        "type": "array",
        "items": strict_object({
            "claim_id": {"type": "string"},
            "research_status": {
                "type": "string",
                "enum": ["sufficient", "insufficient", "already_decided"],
            },
            "outcome_summary": {"type": "string"},
            "decidable_at": {"type": ["string", "null"]},
            "resolution_date": {"type": ["string", "null"]},
            "sources": {"type": "array", "items": SOURCE_SCHEMA},
        }),
    },
})

JUDGMENT_SCHEMA = strict_object({
    "judgments": {
        "type": "array",
        "items": strict_object({
            "claim_id": {"type": "string"},
            "outcome": {
                "type": "string",
                "enum": [*OUTCOME_SCORES, "unresolved"],
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "resolution_date": {"type": ["string", "null"]},
            "rationale": {"type": "string"},
        }),
    },
})


def parse_date_value(value: str | None, field_name: str) -> date | None:
    """Parse a model-supplied ISO date without accepting free-form dates."""
    if value in (None, ""):
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError as exc:
        raise ValueError(f"Invalid {field_name}: {value!r}") from exc


def compare_temporal_values(left: str, right: str) -> int | None:
    """Compare dated values, returning None when same-day ordering lacks precise times."""
    left_date = parse_date_value(left, "left temporal value")
    right_date = parse_date_value(right, "right temporal value")
    if left_date < right_date:
        return -1
    if left_date > right_date:
        return 1

    def precise_datetime(value: str) -> datetime | None:
        normalized = normalize_text(value)
        if not re.match(r"^\d{4}-\d{2}-\d{2}[T ]", normalized):
            return None
        try:
            parsed = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return None
        return parsed.astimezone(timezone.utc)

    left_time = precise_datetime(left)
    right_time = precise_datetime(right)
    if left_time is None or right_time is None:
        return None
    return (left_time > right_time) - (left_time < right_time)


def source_date_upper_bound(value: str, field_name: str) -> date:
    """Parse source dates conservatively when search metadata has month/year precision."""
    normalized = normalize_text(value)
    try:
        if re.fullmatch(r"\d{4}", normalized):
            return date(int(normalized), 12, 31)
        if re.fullmatch(r"\d{4}-\d{2}", normalized):
            year, month = map(int, normalized.split("-"))
            return date(year, month, monthrange(year, month)[1])
        return date.fromisoformat(normalized[:10])
    except ValueError as exc:
        raise ValueError(f"Invalid {field_name}: {value!r}") from exc


def _validate_exact_ids(records: list[dict], expected_ids: set[str], kind: str) -> None:
    record_ids = [str(record.get("claim_id", "")) for record in records]
    if len(record_ids) != len(set(record_ids)):
        raise ValueError(f"Duplicate claim_id in {kind}")
    if set(record_ids) != expected_ids:
        missing = sorted(expected_ids - set(record_ids))
        unknown = sorted(set(record_ids) - expected_ids)
        raise ValueError(f"Wrong claim IDs in {kind}; missing={missing}, unknown={unknown}")


def repair_unique_record_ids(records: list[dict], expected_ids: set[str]) -> tuple[list[dict], list[str]]:
    """Repair only unambiguous malformed IDs using the source comment boundary."""
    def edit_distance(left: str, right: str) -> int:
        previous = list(range(len(right) + 1))
        for left_index, left_character in enumerate(left, 1):
            current = [left_index]
            for right_index, right_character in enumerate(right, 1):
                current.append(min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_character != right_character),
                ))
            previous = current
        return previous[-1]

    record_ids = [str(record.get("claim_id", "")) for record in records]
    missing = expected_ids - set(record_ids)
    unknown = set(record_ids) - expected_ids
    replacements = {}
    for unknown_id in unknown:
        candidates = [
            expected_id for expected_id in missing
            if expected_id.partition(":")[0] == unknown_id.partition(":")[0]
            and edit_distance(expected_id, unknown_id) <= 2
        ]
        if not candidates:
            same_comment = [
                expected_id for expected_id in missing
                if expected_id.partition(":")[0] == unknown_id.partition(":")[0]
            ]
            if len(same_comment) == 1:
                candidates = same_comment
        if len(candidates) == 1:
            replacements[unknown_id] = candidates[0]
    if len(replacements) != len(unknown) or len(set(replacements.values())) != len(replacements):
        return records, []

    repaired = []
    warnings = []
    for record in records:
        original_id = str(record.get("claim_id", ""))
        repaired_id = replacements.get(original_id, original_id)
        repaired.append({**record, "claim_id": repaired_id})
        if repaired_id != original_id:
            warnings.append(f"Repaired claim_id {original_id!r} to {repaired_id!r}")
    return repaired, warnings


def validate_evidence(payload: dict, claims: list[dict], as_of: date,
                      consulted_sources: list[dict], fill_missing: bool = False,
                      require_sources: bool = True) -> dict:
    """Validate outcome coverage, dates, and optional web-source provenance."""
    records = payload.get("claims", []) if isinstance(payload, dict) else []
    expected_ids = {claim["claim_id"] for claim in claims}
    records, warnings = repair_unique_record_ids(records, expected_ids)
    if fill_missing:
        unique_records = []
        seen_ids = set()
        for record in records:
            claim_id = str(record.get("claim_id", ""))
            if claim_id in seen_ids:
                warnings.append(f"Discarded duplicate evidence claim {claim_id!r}")
                continue
            seen_ids.add(claim_id)
            unique_records.append(record)
        records = unique_records
        present_ids = {str(record.get("claim_id", "")) for record in records}
        for claim_id in sorted(expected_ids - present_ids):
            records.append({
                "claim_id": claim_id,
                "research_status": "insufficient",
                "outcome_summary": "The research response omitted this forecast.",
                "decidable_at": None,
                "resolution_date": None,
                "sources": [],
            })
            warnings.append(f"Filled omitted evidence claim {claim_id!r} as insufficient")
    _validate_exact_ids(records, expected_ids, "evidence")
    consulted_urls = {
        fingerprint
        for source in consulted_sources
        if isinstance(source, dict) and source.get("url")
        for fingerprint in source_url_fingerprints(source["url"])
    }

    claims_by_id = {claim["claim_id"]: claim for claim in claims}
    validated = []
    for record in records:
        sources = []
        source_urls = set()
        source_domains = set()
        for source in record.get("sources", []):
            url = normalize_text(str(source.get("url", "")))
            try:
                canonical_source_url = canonical_url(url)
                parsed_url = urllib.parse.urlparse(canonical_source_url)
                source_key = source_url_key(url)
                if not source_url_was_consulted(url, consulted_urls):
                    raise ValueError("URL was not returned by web search")
                if source_key in source_urls:
                    raise ValueError("duplicate URL")
                published_at = normalize_text(str(source.get("published_at", "")))
                if not published_at:
                    raise ValueError("no verifiable publication date")
                if source_date_upper_bound(published_at, "source published_at") > as_of:
                    raise ValueError(f"published after cutoff {as_of}")
            except ValueError as exc:
                warnings.append(f"Skipped evidence source {url!r}: {exc}")
                continue
            source_urls.add(source_key)
            source_domains.add(parsed_url.netloc.casefold().removeprefix("www."))
            sources.append({
                "url": url,
                "title": normalize_text(str(source.get("title", ""))),
                "published_at": published_at,
                "excerpt": normalize_text(str(source.get("excerpt", ""))),
            })

        research_status = record.get("research_status")
        if research_status not in {"sufficient", "insufficient", "already_decided"}:
            raise ValueError(f"Invalid research status for {record.get('claim_id')}")

        if (
            require_sources
            and research_status in {"sufficient", "already_decided"}
            and len(source_domains) < 2
        ):
            research_status = "insufficient"
            warnings.append(
                f"Downgraded {record['claim_id']!r} to insufficient: fewer than two domains"
            )

        prediction_value = claims_by_id[record["claim_id"]].get("comment_created_at")
        prediction_date = parse_date_value(prediction_value, "comment_created_at")
        decidable_value = normalize_text(str(record.get("decidable_at") or "")) or None
        try:
            decidable_at = parse_date_value(decidable_value, "decidable_at")
            if decidable_at and decidable_at > as_of:
                raise ValueError(f"newer than cutoff {as_of}")
        except ValueError as exc:
            warnings.append(f"Removed invalid decidable_at for {record['claim_id']!r}: {exc}")
            decidable_at = None
            research_status = "insufficient"

        if research_status == "sufficient":
            if decidable_at is None:
                research_status = "insufficient"
                warnings.append(
                    f"Downgraded {record['claim_id']!r} to insufficient: no decidable_at"
                )
            elif prediction_date is None:
                research_status = "insufficient"
                warnings.append(
                    f"Downgraded {record['claim_id']!r} to insufficient: no prediction date"
                )
            else:
                temporal_order = compare_temporal_values(decidable_value, prediction_value)
                if temporal_order is None:
                    research_status = "insufficient"
                    warnings.append(
                        f"Downgraded {record['claim_id']!r} to insufficient: decidable_at and "
                        "prediction are on the same date without precise, timezone-aware ordering"
                    )
                elif temporal_order <= 0:
                    research_status = "already_decided"
                    warnings.append(
                        f"Excluded {record['claim_id']!r}: publicly decidable at "
                        f"{decidable_value}, not after prediction time {prediction_value}"
                    )
        elif research_status == "already_decided":
            if decidable_at is None or prediction_date is None:
                research_status = "insufficient"
                warnings.append(
                    f"Downgraded {record['claim_id']!r} to insufficient: "
                    "already_decided requires both decidable_at and prediction date"
                )
            else:
                temporal_order = compare_temporal_values(decidable_value, prediction_value)
                if temporal_order is None:
                    research_status = "insufficient"
                    warnings.append(
                        f"Downgraded {record['claim_id']!r} to insufficient: same-day "
                        "already_decided status requires precise, timezone-aware ordering"
                    )
                elif temporal_order > 0:
                    research_status = "insufficient"
                    warnings.append(
                        f"Downgraded {record['claim_id']!r} to insufficient: decidable_at "
                        f"{decidable_value} is after prediction time {prediction_value}"
                    )

        try:
            resolution_date = parse_date_value(record.get("resolution_date"), "resolution_date")
            if resolution_date and resolution_date > as_of:
                raise ValueError(f"newer than cutoff {as_of}")
        except ValueError as exc:
            warnings.append(f"Removed invalid resolution date for {record['claim_id']!r}: {exc}")
            resolution_date = None
            research_status = "insufficient"
        validated.append({
            "claim_id": record["claim_id"],
            "research_status": research_status,
            "outcome_summary": normalize_text(str(record.get("outcome_summary", ""))),
            "decidable_at": decidable_value if decidable_at else None,
            "resolution_date": resolution_date.isoformat() if resolution_date else None,
            "sources": sources,
        })

    result = {"claims": validated}
    if warnings:
        result["warnings"] = warnings
    return result


def validate_judgments(payload: dict, claims: list[dict], as_of: date) -> dict:
    """Validate a complete, duplicate-free judgment set for known claims."""
    records = payload.get("judgments", []) if isinstance(payload, dict) else []
    expected_ids = {claim["claim_id"] for claim in claims}
    records, warnings = repair_unique_record_ids(records, expected_ids)
    _validate_exact_ids(records, expected_ids, "judgments")

    validated = []
    for record in records:
        outcome = record.get("outcome")
        if outcome not in {*OUTCOME_SCORES, "unresolved"}:
            raise ValueError(f"Invalid outcome for {record.get('claim_id')}")
        confidence = record.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError(f"Invalid confidence for {record.get('claim_id')}")
        if not 0 <= confidence <= 1:
            raise ValueError(f"Confidence outside [0, 1] for {record.get('claim_id')}")
        try:
            resolution_date = parse_date_value(record.get("resolution_date"), "resolution_date")
            if resolution_date and resolution_date > as_of:
                raise ValueError(f"newer than cutoff {as_of}")
        except ValueError as exc:
            warnings.append(f"Changed {record['claim_id']!r} to unresolved: {exc}")
            outcome = "unresolved"
            resolution_date = None
        if outcome == "unresolved" and resolution_date:
            warnings.append(f"Removed resolution date from unresolved claim {record['claim_id']!r}")
            resolution_date = None
        if outcome != "unresolved" and resolution_date is None:
            warnings.append(
                f"Changed {record['claim_id']!r} to unresolved: no resolution date"
            )
            outcome = "unresolved"
        validated.append({
            "claim_id": record["claim_id"],
            "outcome": outcome,
            "confidence": round(float(confidence), 3),
            "resolution_date": resolution_date.isoformat() if resolution_date else None,
            "rationale": normalize_text(str(record.get("rationale", ""))),
        })
    result = {"judgments": validated}
    if warnings:
        result["warnings"] = warnings
    return result


def run_structured_response(client, model: str, prompt: str, schema: dict, name: str,
                            use_web: bool = False, usage_log: Path | None = None,
                            usage_context: dict | None = None,
                            reasoning_effort: str | None = None) -> tuple[dict, dict]:
    """Call Responses with strict JSON and retain a reproducibility manifest."""
    if is_openrouter_model(model):
        return run_openrouter_structured_response(
            model, prompt, schema, name, use_web, usage_log, usage_context,
            reasoning_effort,
        )
    request = {
        "model": model,
        "input": prompt,
        "service_tier": "default",
        "reasoning": {"effort": reasoning_effort or "medium"},
        "text": {
            "format": {
                "type": "json_schema",
                "name": name,
                "schema": schema,
                "strict": True,
            },
        },
    }
    if use_web:
        request.update({
            "tools": [{"type": "web_search", "search_context_size": "high"}],
            "tool_choice": "required",
            "include": ["web_search_call.action.sources"],
        })

    if usage_log is not None:
        enforce_api_budget(usage_log)
    response = client.responses.create(**request)
    raw_response = response.model_dump(warnings=False)
    usage = api_usage_record(raw_response, usage_context)
    if usage_log is not None:
        append_api_usage(usage_log, usage)
    if response.status != "completed":
        reason = getattr(response.incomplete_details, "reason", "unknown")
        raise RuntimeError(f"Incomplete model response: {reason}")
    for output in response.output:
        if getattr(output, "type", None) != "message":
            continue
        for content in getattr(output, "content", []):
            if getattr(content, "type", None) == "refusal":
                raise RuntimeError(f"Model refused request: {content.refusal}")

    consulted_sources = response_consulted_sources(response)

    return json.loads(response.output_text), {
        "response_id": response.id,
        "requested_model": model,
        "response_model": response.model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "consulted_sources": consulted_sources,
        "usage": usage,
    }


def model_runtime_metadata(model: str) -> dict:
    """Return cache-sensitive provider settings for a model."""
    if is_openrouter_model(model):
        return {
            "provider": "openrouter",
            "web_search_engine": "exa",
        }
    return {}


def create_api_client(model: str):
    """Create the SDK client used by the selected provider."""
    if is_openrouter_model(model):
        return None
    from openai import OpenAI
    return OpenAI(api_key=os.environ["DFC_OPENAI_API_KEY"])


def raw_response_output_text(raw_response: dict) -> str:
    """Read assistant text from a normalized Responses payload."""
    return "".join(
        str(content.get("text", ""))
        for output in raw_response.get("output", [])
        if output.get("type") == "message"
        for content in output.get("content", [])
        if content.get("type") == "output_text"
    )


def raw_response_consulted_sources(raw_response: dict) -> list[dict]:
    """Read all search-result and citation URLs from a raw Responses payload."""
    sources = []
    for output in raw_response.get("output", []):
        if output.get("type") in {"web_search_call", "openrouter:web_search"}:
            for source in (output.get("action") or {}).get("sources", []):
                if source.get("url"):
                    sources.append({"url": source["url"], "title": source.get("title", "")})
        if output.get("type") == "message":
            for content in output.get("content", []):
                for annotation in content.get("annotations", []):
                    citation = annotation.get("url_citation", annotation)
                    if annotation.get("type") == "url_citation" and citation.get("url"):
                        sources.append({
                            "url": citation["url"],
                            "title": citation.get("title", ""),
                        })
    return sources


def post_openrouter_response(body: dict) -> dict:
    """Submit one non-streaming request to OpenRouter's Responses API."""
    api_key = os.environ.get("DFC_OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("DFC_OPENROUTER_API_KEY is required for OpenRouter models")
    response = requests.post(
        "https://openrouter.ai/api/v1/responses",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=body,
        timeout=900,
    )
    response.raise_for_status()
    try:
        return response.json()
    except requests.exceptions.JSONDecodeError as exc:
        prefix = response.text[:200].replace("\r", " ").replace("\n", " ")
        suffix = response.text[-200:].replace("\r", " ").replace("\n", " ")
        raise RuntimeError(
            f"OpenRouter returned malformed JSON ({len(response.content)} bytes); "
            f"prefix={prefix!r}; suffix={suffix!r}"
        ) from exc


def cache_openrouter_response(usage_log: Path, raw_response: dict) -> Path:
    """Persist a paid stateless response before downstream parsing or validation."""
    response_dir = usage_log.parent / "api_responses"
    response_dir.mkdir(parents=True, exist_ok=True)
    response_file = response_dir / f"{raw_response['id']}.json"
    write_json(response_file, raw_response)
    return response_file


def run_openrouter_structured_response(model: str, prompt: str, schema: dict, name: str,
                                       use_web: bool, usage_log: Path | None,
                                       usage_context: dict | None,
                                       reasoning_effort: str | None = None) -> tuple[dict, dict]:
    """Run an OpenRouter model with recoverable agentic web research."""
    if usage_log is None:
        raise ValueError("OpenRouter responses require a usage log for recovery")
    body = {
        "model": model,
        "input": prompt,
        "stream": False,
        "text": {
            "format": {
                "type": "json_schema",
                "name": name,
                "schema": schema,
                "strict": True,
            },
        },
    }
    if reasoning_effort is not None:
        body["reasoning"] = {"effort": reasoning_effort}
    if use_web:
        body.update({
            "input": (
                f"{prompt}\n\nReturn only JSON matching this schema; do not use Markdown fences:\n"
                f"{json.dumps(schema, separators=(',', ':'))}"
            ),
            "tools": [{
                "type": "openrouter:web_search",
                "parameters": {
                    "engine": "exa",
                    "max_results": 5,
                    "max_uses": 15,
                    "max_total_results": 75,
                    "search_context_size": "high",
                },
            }],
            "max_tool_calls": 15,
        })

    enforce_api_budget(usage_log)
    raw_response = post_openrouter_response(body)
    response_file = cache_openrouter_response(usage_log, raw_response)
    usage = api_usage_record(raw_response, {**(usage_context or {}), "provider": "openrouter"})
    usage["response_cache"] = str(response_file)
    append_api_usage(usage_log, usage)
    if raw_response.get("status") != "completed":
        raise RuntimeError(f"Incomplete OpenRouter response: {raw_response.get('status')}")
    output_text = raw_response_output_text(raw_response)
    formatter_metadata = None
    try:
        payload = json.loads(output_text)
    except json.JSONDecodeError:
        formatter_body = {
            "model": model,
            "stream": False,
            "input": (
                "Convert the model response below to JSON matching the supplied schema. "
                "Preserve its claims, dates, source URLs, and uncertainty exactly; add no facts.\n\n"
                f"Schema:\n{json.dumps(schema)}\n\nModel response:\n{output_text}"
            ),
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": name,
                    "schema": schema,
                    "strict": True,
                },
            },
        }
        if reasoning_effort is not None:
            formatter_body["reasoning"] = {"effort": reasoning_effort}
        enforce_api_budget(usage_log)
        formatter_response = post_openrouter_response(formatter_body)
        formatter_file = cache_openrouter_response(usage_log, formatter_response)
        formatter_context = {
            **(usage_context or {}),
            "stage": f"{(usage_context or {}).get('stage', 'unknown')}_format",
            "provider": "openrouter",
        }
        formatter_usage = api_usage_record(formatter_response, formatter_context)
        formatter_usage["response_cache"] = str(formatter_file)
        append_api_usage(usage_log, formatter_usage)
        if formatter_response.get("status") != "completed":
            raise RuntimeError(
                f"Incomplete OpenRouter formatter response: {formatter_response.get('status')}"
            )
        output_text = raw_response_output_text(formatter_response)
        payload = json.loads(output_text)
        raw_response["normalized_output_text"] = output_text
        write_json(response_file, raw_response)
        formatter_metadata = {
            "response_id": formatter_response["id"],
            "usage": formatter_usage,
        }

    return payload, {
        "response_id": raw_response["id"],
        "requested_model": model,
        "response_model": raw_response.get("model"),
        "generated_at": usage["generated_at"],
        "consulted_sources": raw_response_consulted_sources(raw_response),
        "usage": usage,
        "formatter": formatter_metadata,
    }


def response_consulted_sources(response) -> list[dict]:
    """Read web provenance from SDK objects without lossy union serialization."""
    consulted_sources = []
    for output in response.output:
        if getattr(output, "type", None) == "web_search_call":
            action = getattr(output, "action", None)
            for source in getattr(action, "sources", None) or []:
                url = getattr(source, "url", None)
                if url:
                    consulted_sources.append({"url": url, "title": ""})
        elif getattr(output, "type", None) == "message":
            for content in getattr(output, "content", []):
                for annotation in getattr(content, "annotations", []):
                    if getattr(annotation, "type", None) == "url_citation":
                        url = getattr(annotation, "url", None)
                        if url:
                            consulted_sources.append({
                                "url": url,
                                "title": getattr(annotation, "title", ""),
                            })
    return consulted_sources


def retrieve_structured_response(client, usage: dict, requested_model: str,
                                 include_web_sources: bool = True) -> tuple[dict, dict]:
    """Retrieve and decode a previously metered web-grounded response."""
    if usage.get("provider") == "openrouter" or is_openrouter_model(requested_model):
        response_file = Path(usage["response_cache"])
        raw_response = read_json(response_file)
        if raw_response.get("status") != "completed":
            raise RuntimeError(
                f"Stored OpenRouter response is not complete: {raw_response.get('status')}"
            )
        output_text = raw_response.get("normalized_output_text") or raw_response_output_text(raw_response)
        return json.loads(output_text), {
            "response_id": raw_response["id"],
            "requested_model": requested_model,
            "response_model": raw_response.get("model"),
            "generated_at": usage["generated_at"],
            "consulted_sources": raw_response_consulted_sources(raw_response),
            "usage": usage,
            "recovered_from_ledger": True,
        }
    retrieve_options = {}
    if include_web_sources:
        retrieve_options["include"] = ["web_search_call.action.sources"]
    response = client.responses.retrieve(usage["response_id"], **retrieve_options)
    if response.status != "completed":
        raise RuntimeError(f"Stored response is not complete: {response.status}")
    return json.loads(response.output_text), {
        "response_id": response.id,
        "requested_model": requested_model,
        "response_model": response.model,
        "generated_at": usage["generated_at"],
        "consulted_sources": response_consulted_sources(response),
        "usage": usage,
        "recovered_from_ledger": True,
    }


def public_claim(claim: dict) -> dict:
    """Strip identity fields before research or grading."""
    return {
        "claim_id": claim["claim_id"],
        "comment_created_at": claim["comment_created_at"],
        "quote": claim["quote"],
        "claim": claim["claim"],
        "category": claim["category"],
        "horizon": claim["horizon"],
    }


def public_evidence(evidence: dict) -> dict:
    """Keep only the neutral, validated outcome dossier for graders."""
    return {
        "claims": [{
            "claim_id": item["claim_id"],
            "research_status": item["research_status"],
            "outcome_summary": item["outcome_summary"],
            "decidable_at": item.get("decidable_at"),
            "resolution_date": item["resolution_date"],
            "sources": item["sources"],
        } for item in evidence["claims"]],
    }


def leaderboard_research_selection(extractions: list[dict]) -> dict:
    """Select every claim from authors who could structurally qualify for the leaderboard."""
    claims = [
        (extraction["article_id"], claim)
        for extraction in extractions
        for claim in extraction.get("claims", [])
    ]
    author_units = {}
    author_articles = {}
    author_categories = {}
    for article_id, claim in claims:
        author = claim.get("author")
        if not is_attributable_author(author):
            continue
        author_units.setdefault(author, set()).add((article_id, claim["category"]))
        author_articles.setdefault(author, set()).add(article_id)
        author_categories.setdefault(author, set()).add(claim["category"])

    selected_authors = {
        author
        for author, units in author_units.items()
        if len(units) >= MIN_RESOLVED_FORECASTS
        and len(author_articles[author]) >= MIN_DISTINCT_ARTICLES
        and len(author_categories[author]) >= MIN_DISTINCT_TOPICS
    }
    selected_claim_ids = {
        claim["claim_id"]
        for _, claim in claims
        if claim.get("author") in selected_authors
    }
    selected_article_ids = {
        article_id
        for article_id, claim in claims
        if claim["claim_id"] in selected_claim_ids
    }
    return {
        "selected_authors": selected_authors,
        "selected_claim_ids": selected_claim_ids,
        "selected_article_ids": selected_article_ids,
        "total_authors": len(author_units),
        "total_claims": len(claims),
    }


def complete_research_scope(claims: list[dict], evidence: dict, research_scope: str) -> dict:
    """Preserve unselected claims as explicit, deterministic, unscored records."""
    evidence_by_id = {item["claim_id"]: item for item in evidence["claims"]}
    completed = []
    for claim in claims:
        claim_id = claim["claim_id"]
        if claim_id in evidence_by_id:
            completed.append(evidence_by_id[claim_id])
            continue
        if research_scope != RESEARCH_SCOPE_LEADERBOARD:
            raise ValueError(f"Research omitted in-scope claim {claim_id}")
        completed.append({
            "claim_id": claim_id,
            "research_status": "not_researched",
            "outcome_summary": (
                "Not selected by the leaderboard-relevant research scope because this "
                "forecaster cannot structurally meet the leaderboard eligibility thresholds."
            ),
            "decidable_at": None,
            "resolution_date": None,
            "sources": [],
        })
    result = {"claims": completed}
    if evidence.get("warnings"):
        result["warnings"] = evidence["warnings"]
    return result


def build_research_prompt(article: Article, claims: list[dict], as_of: date) -> str:
    """Build a web-grounding request without commenter identities."""
    return "\n".join([
        "Research what happened to each historical forecast below.",
        f"Use only evidence published on or before {as_of.isoformat()}.",
        "Search the web. Prefer primary, official, peer-reviewed, or high-quality reporting sources.",
        "Mark evidence sufficient only when at least two independent domains support an assessment.",
        "For each claim, report decidable_at as the earliest date its outcome could be established "
        "from public evidence; this can differ from the event's resolution_date.",
        "When decidable_at is on the same calendar date as comment_created_at, provide a "
        "timezone-aware ISO 8601 timestamp if public evidence establishes the ordering; otherwise "
        "mark the evidence insufficient.",
        "Use already_decided only when two independent domains establish that decidable_at was on "
        "or before comment_created_at. Such a statement was never an eligible forecast.",
        "Use sufficient only when decidable_at is after comment_created_at. Use insufficient when "
        "decidable_at or that temporal ordering cannot be established.",
        "Cite only pages you opened through web search and whose publication date you can establish.",
        "If a source date cannot be established, omit that source and mark the evidence insufficient if needed.",
        "Do not decide whether the forecast is correct; produce a neutral outcome dossier.",
        f"Article title: {article.title}",
        f"Article published: {article.published_at or 'Unknown'}",
        "Forecasts:",
        json.dumps([public_claim(claim) for claim in claims], indent=2),
    ])


def build_no_search_research_prompt(article: Article, claims: list[dict], as_of: date) -> str:
    """Build a closed-book outcome request without tools, browsing, or citations."""
    return "\n".join([
        "Assess what happened to each historical forecast below using only facts available in "
        "your pretrained knowledge.",
        "Do not search the web, call tools, invent citations, or claim knowledge you do not have.",
        f"Consider only outcomes publicly decidable on or before {as_of.isoformat()}.",
        "Mark an assessment sufficient only when your existing knowledge confidently establishes "
        "the outcome and when it became publicly decidable. Otherwise mark it insufficient.",
        "For each claim, report decidable_at as the earliest date its outcome could be established "
        "from public facts; this can differ from the event's resolution_date.",
        "When decidable_at is on the same calendar date as comment_created_at, provide a "
        "timezone-aware ISO 8601 timestamp only if your knowledge establishes the ordering; "
        "otherwise mark the assessment insufficient.",
        "Use already_decided only when you confidently know decidable_at was on or before "
        "comment_created_at. Such a statement was never an eligible forecast.",
        "Use sufficient only when decidable_at is after comment_created_at.",
        "Return an empty sources array for every claim.",
        "Do not decide whether the forecast is correct; produce a neutral outcome dossier.",
        f"Article title: {article.title}",
        f"Article published: {article.published_at or 'Unknown'}",
        "Forecasts:",
        json.dumps([public_claim(claim) for claim in claims], indent=2),
    ])


def build_judgment_prompt(article: Article, claims: list[dict], evidence: dict, as_of: date,
                          prior_judgments: list[dict] | None = None) -> str:
    """Build an identity-blind grading or disagreement-adjudication request."""
    lines = [
        "Evaluate each historical forecast only against the supplied evidence dossier.",
        f"The evaluation cutoff is {as_of.isoformat()}.",
        "Use unresolved when evidence is insufficient or the forecast horizon has not elapsed.",
        "Claims whose outcomes were already publicly decidable when written are excluded upstream "
        "and must not be scored.",
        "Judge the claim as written. Do not reward a vague nearby idea or punish a reasonable uncertainty.",
        "Outcome meanings: true, mostly_true, mixed, mostly_false, false, unresolved.",
        f"Article title: {article.title}",
        f"Article published: {article.published_at or 'Unknown'}",
        "Forecasts:",
        json.dumps([public_claim(claim) for claim in claims], indent=2),
        "Evidence dossier:",
        json.dumps(public_evidence(evidence), indent=2),
    ]
    if prior_judgments is not None:
        lines.extend([
            "Independent graders disagreed. Adjudicate from the forecast and evidence, not by voting.",
            "Prior judgments:",
            json.dumps(prior_judgments, indent=2),
        ])
    return "\n".join(lines)


def _lead_years(comment_created_at: str, decidable_at: str | None) -> float | None:
    forecast_date = parse_date_value(comment_created_at, "comment_created_at")
    decision_date = parse_date_value(decidable_at, "decidable_at")
    if not forecast_date or not decision_date or decision_date <= forecast_date:
        return None
    return round((decision_date - forecast_date).days / 365.2425, 2)


def build_consensus(claims: list[dict], evidence: dict, grader_results: list[dict],
                    adjudication: dict | None = None) -> list[dict]:
    """Derive deterministic scores, using adjudication only on disagreements."""
    evidence_by_id = {item["claim_id"]: item for item in evidence["claims"]}
    grader_maps = [
        {item["claim_id"]: item for item in result["judgments"]}
        for result in grader_results
    ]
    adjudication_by_id = {
        item["claim_id"]: item for item in (adjudication or {}).get("judgments", [])
    }

    consensus = []
    for claim in claims:
        claim_id = claim["claim_id"]
        evidence_item = evidence_by_id[claim_id]
        votes = [grader[claim_id] for grader in grader_maps]
        outcomes = {vote["outcome"] for vote in votes}
        if len(outcomes) == 1:
            decision = max(votes, key=lambda vote: vote["confidence"])
            confidence = sum(vote["confidence"] for vote in votes) / len(votes)
            decision_source = "agreement"
        else:
            if claim_id not in adjudication_by_id:
                raise ValueError(f"Missing adjudication for disputed claim {claim_id}")
            decision = adjudication_by_id[claim_id]
            confidence = decision["confidence"]
            decision_source = "adjudication"

        outcome = decision["outcome"]
        is_scorable = evidence_item["research_status"] == "sufficient"
        consensus.append({
            **claim,
            "outcome": outcome,
            "score": OUTCOME_SCORES.get(outcome) if is_scorable else None,
            "confidence": round(float(confidence), 3),
            "resolution_date": decision["resolution_date"],
            "decidable_at": evidence_item.get("decidable_at"),
            "lead_years": (
                _lead_years(claim["comment_created_at"], evidence_item.get("decidable_at"))
                if is_scorable else None
            ),
            "rationale": decision["rationale"],
            "decision_source": decision_source,
            "research_status": evidence_item["research_status"],
            "outcome_summary": evidence_item["outcome_summary"],
            "sources": evidence_item["sources"],
        })
    return consensus


# -----------------------------------------------------------------------------
# Pipeline stages
# -----------------------------------------------------------------------------

def configure_run_paths(run_name: str | None = None) -> None:
    """Select isolated data and output roots for a named comparison run."""
    global DATA_ROOT, OUTPUT_ROOT
    if run_name is None:
        DATA_ROOT = Path("data")
        OUTPUT_ROOT = Path("output")
        return
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", run_name):
        raise ValueError("run name must use lowercase letters, digits, dots, dashes, or underscores")
    run_root = Path("runs") / run_name
    DATA_ROOT = run_root / "data"
    OUTPUT_ROOT = run_root / "output"


def get_data_dir(target_date: str) -> Path:
    """Get the data directory for a given date."""
    return DATA_ROOT / target_date


def get_output_dir(target_date: str | None = None) -> Path:
    """Get the output directory, optionally for a specific date."""
    if target_date:
        return OUTPUT_ROOT / target_date
    return OUTPUT_ROOT


def seed_named_run_from_baseline(target_date: str, limit: int | None) -> None:
    """Copy only immutable source inputs from the baseline into a named run."""
    baseline_dir = Path("data") / target_date
    data_dir = get_data_dir(target_date)
    if data_dir == baseline_dir:
        return
    for filename in ("frontpage.json", "search.json"):
        if not (baseline_dir / filename).exists():
            raise RuntimeError(f"Baseline input is missing: {baseline_dir / filename}")
    records = read_json(baseline_dir / "frontpage.json")
    articles = []
    for record in records:
        record = {**record, "topic": record.get("topic") or infer_story_topic(record.get("title", ""))}
        articles.append(Article(**record))
    selected = stratified_articles(articles, limit) if limit is not None else articles
    data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(baseline_dir / "frontpage.json", data_dir / "frontpage.json")
    shutil.copy2(baseline_dir / "search.json", data_dir / "search.json")

    source_files = ("meta.json", "article.txt", "article_error.txt", "comments.json")
    input_hashes = {}
    for article in selected:
        source_dir = baseline_dir / article.item_id
        destination_dir = data_dir / article.item_id
        if not (source_dir / "meta.json").exists() or not (source_dir / "comments.json").exists():
            raise RuntimeError(f"Baseline story input is incomplete: {source_dir}")
        destination_dir.mkdir(exist_ok=True)
        story_hashes = {}
        for filename in source_files:
            source_file = source_dir / filename
            if not source_file.exists():
                continue
            destination_file = destination_dir / filename
            shutil.copy2(source_file, destination_file)
            story_hashes[filename] = hashlib.sha256(source_file.read_bytes()).hexdigest()
        input_hashes[article.item_id] = story_hashes

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "baseline": str(baseline_dir),
        "story_ids": [article.item_id for article in selected],
        "input_hashes": input_hashes,
        "seeded_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(data_dir / "comparison_input_manifest.json", manifest)
    print(f"Seeded {len(selected)} identical baseline story inputs into {data_dir}")


def read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, value) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    with open(temporary_path, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
    temporary_path.replace(path)


def load_article_comments(article_dir: Path) -> list[Comment]:
    comments_file = article_dir / "comments.json"
    if not comments_file.exists():
        return []
    return [Comment.from_dict(item) for item in read_json(comments_file)]


def comments_have_timestamps(records: list[dict]) -> bool:
    """Return whether a cached comment tree supports forecast lead-time calculations."""
    return all(
        bool(record.get("created_at"))
        and comments_have_timestamps(record.get("children", []))
        for record in records
    )


def cache_matches(path: Path, expected_metadata: dict) -> bool:
    """Reuse a paid API artifact only when its reproducibility fields match."""
    if not path.exists():
        return False
    metadata = read_json(path).get("_meta", {})
    mismatches = {
        key: (metadata.get(key), expected)
        for key, expected in expected_metadata.items()
        if metadata.get(key) != expected
    }
    if mismatches:
        details = ", ".join(
            f"{key}: cached={actual!r}, requested={expected!r}"
            for key, (actual, expected) in mismatches.items()
        )
        raise RuntimeError(f"Stale cache {path}: {details}. Clean this stage before rerunning.")
    return True


def update_run_manifest(data_dir: Path, **updates) -> None:
    manifest_file = data_dir / "run.json"
    manifest = read_json(manifest_file) if manifest_file.exists() else {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest.update(updates)
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    write_json(manifest_file, manifest)


def run_article_jobs(jobs: list[tuple], worker, max_workers: int, label: str,
                     usage_log: Path | None = None, allow_partial: bool = False) -> None:
    """Run independent article jobs, optionally retaining successful partial results."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    failures = []
    started_at = time.perf_counter()
    item_started_at = {}

    def tracked_worker(job_number, job):
        article = job[1]
        item_started_at[article.item_id] = time.perf_counter()
        print(
            f"[{label.lower()} start {job_number}/{len(jobs)}] "
            f"{article.item_id}: {article.title[:70]}",
            flush=True,
        )
        return worker(job)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(tracked_worker, job_number, job): job
            for job_number, job in enumerate(jobs, start=1)
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            article = futures[future][1]
            item_elapsed = format_duration(
                time.perf_counter() - item_started_at[article.item_id]
            )
            try:
                detail = future.result()
                progress = (
                    f"[{label.lower()} done {completed}/{len(jobs)}] {article.item_id}: "
                    f"{detail}; item_elapsed={item_elapsed}; "
                    f"elapsed={format_duration(time.perf_counter() - started_at)}"
                )
                if usage_log is not None:
                    with API_USAGE_LOCK:
                        totals = summarize_api_usage(usage_log)["totals"]
                    progress += (
                        f"; api_responses={totals['responses']} "
                        f"web_searches={totals['web_search_calls']} "
                        f"cost=${totals['estimated_cost_usd']:.6f}"
                    )
                print(progress, flush=True)
            except Exception as exc:
                failures.append((article.item_id, str(exc)))
                print(
                    f"[{label.lower()} failed {completed}/{len(jobs)}] {article.item_id}: "
                    f"{type(exc).__name__}: {exc}; "
                    f"item_elapsed={item_elapsed}; "
                    f"elapsed={format_duration(time.perf_counter() - started_at)}",
                    flush=True,
                )
    if failures and not allow_partial:
        raise RuntimeError(f"{label} failed for {len(failures)} article(s): {failures}")
    if failures:
        print(
            f"{label} retained partial results: {len(jobs) - len(failures)} succeeded, "
            f"{len(failures)} failed and can be retried on resume.",
            flush=True,
        )


def stage_fetch(target_date: str, limit: int | None = None, search_workers: int = 40):
    """Stage 1: Search historical AI stories and fetch their article data."""
    data_dir = get_data_dir(target_date)
    data_dir.mkdir(parents=True, exist_ok=True)

    frontpage_file = data_dir / "frontpage.json"
    search_manifest_file = data_dir / "search.json"
    target = date.fromisoformat(target_date)
    expected_search_metadata = search_cache_metadata(target)

    cache_is_current = (
        frontpage_file.exists()
        and search_manifest_file.exists()
        and read_json(search_manifest_file) == expected_search_metadata
    )
    if cache_is_current:
        print(f"Loading cached search results from {frontpage_file}")
        with open(frontpage_file, encoding="utf-8") as f:
            article_records = json.load(f)
            for record in article_records:
                record.setdefault("topic", infer_story_topic(record.get("title", "")))
            articles = [Article(**record) for record in article_records]
    else:
        if frontpage_file.exists():
            print("Refreshing story index because its search metadata is missing or stale")
        articles = search_hn_stories(target, search_workers)
        with open(frontpage_file, 'w', encoding="utf-8") as f:
            json.dump([asdict(a) for a in articles], f, indent=2)
        write_json(search_manifest_file, expected_search_metadata)
        print(f"Saved frontpage to {frontpage_file}")

    if limit is not None:
        articles = stratified_articles(articles, limit)

    print(f"\nFetching data for {len(articles)} articles...")

    def fetch_one(job):
        article_dir, article = job
        article_dir = data_dir / article.item_id
        article_dir.mkdir(exist_ok=True)

        meta_file = article_dir / "meta.json"
        with open(meta_file, 'w', encoding="utf-8") as f:
            json.dump(asdict(article), f, indent=2)

        # Fetch article content
        article_file = article_dir / "article.txt"
        error_file = article_dir / "article_error.txt"
        if not article_file.exists() and not error_file.exists():
            text, error = fetch_article_content(article.url)
            if error:
                with open(error_file, 'w', encoding="utf-8") as f:
                    f.write(error)
            else:
                with open(article_file, 'w', encoding="utf-8") as f:
                    f.write(text)

        # Fetch comments
        comments_file = article_dir / "comments.json"
        refresh_comments = not comments_file.exists()
        if comments_file.exists() and not comments_have_timestamps(read_json(comments_file)):
            print(f"  Refreshing comments without timestamps: {article.item_id}")
            refresh_comments = True
        if refresh_comments:
            comments = fetch_comments(article.item_id)
            with open(comments_file, 'w', encoding="utf-8") as f:
                json.dump([c.to_dict() for c in comments], f, indent=2)
        return "article and comments cached"

    jobs = [(data_dir / article.item_id, article) for article in articles]
    run_article_jobs(jobs, fetch_one, search_workers, "Fetch")

    print(f"\nFetch complete. Data saved to {data_dir}")


def stage_prompt(target_date: str, max_workers: int = 40):
    """Stage 2: Generate identity-blind extraction prompts."""
    data_dir = get_data_dir(target_date)
    jobs = []

    for article_dir in sorted(data_dir.iterdir()):
        if not article_dir.is_dir():
            continue

        prompt_file = article_dir / "extraction_prompt.md"

        meta_file = article_dir / "meta.json"
        if not meta_file.exists():
            continue

        article = Article(**read_json(meta_file))
        jobs.append((article_dir, article))

    def prompt_one(job):
        article_dir, article = job
        prompt_file = article_dir / "extraction_prompt.md"

        # Load article content
        article_file = article_dir / "article.txt"
        error_file = article_dir / "article_error.txt"
        if article_file.exists():
            article_text = article_file.read_text(encoding="utf-8")
            article_error = None
        elif error_file.exists():
            article_text = ""
            article_error = error_file.read_text(encoding="utf-8")
        else:
            article_text = ""
            article_error = "Not fetched"

        # Load comments
        comments = load_article_comments(article_dir)

        # Generate prompt
        prompt = generate_prompt(article, article_text, article_error, comments)
        with open(prompt_file, 'w', encoding="utf-8") as f:
            f.write(prompt)
        return f"prompt generated ({len(prompt):,} characters)"

    run_article_jobs(jobs, prompt_one, max_workers, "Prompt")
    print(f"\nPrompts generated in {data_dir}")


def stage_extract(target_date: str, model: str = "gpt-5.6-luna", max_workers: int = 40):
    """Stage 3: Extract atomic forecasts without access to hindsight evidence."""
    from dotenv import load_dotenv
    load_dotenv()
    client = create_api_client(model)
    data_dir = get_data_dir(target_date)
    usage_log = data_dir / "api_usage.jsonl"
    prior_responses = latest_api_usage_records(usage_log, "extract", model)
    jobs = []
    for article_dir in sorted(data_dir.iterdir()):
        if not article_dir.is_dir():
            continue

        prompt_file = article_dir / "extraction_prompt.md"
        extraction_file = article_dir / "extraction.json"
        if not prompt_file.exists():
            continue
        prompt = prompt_file.read_text(encoding="utf-8")
        expected_metadata = {
            "requested_model": model,
            "prompt_version": EXTRACTION_PROMPT_VERSION,
            "input_sha256": text_digest(prompt),
            **model_runtime_metadata(model),
        }
        if cache_matches(extraction_file, expected_metadata):
            continue

        article = Article(**read_json(article_dir / "meta.json"))
        jobs.append((article_dir, article, prompt, expected_metadata))

    if not jobs:
        print("No articles to extract.")
        return

    print(f"Extracting forecasts from {len(jobs)} articles with {max_workers} workers...")

    def extract_one(job):
        article_dir, article, prompt, expected_metadata = job
        comments = load_article_comments(article_dir)
        attempt_prompt = prompt
        api_attempts = []
        prior_usage = prior_responses.get(article.item_id)
        if prior_usage:
            try:
                payload, api_metadata = retrieve_structured_response(
                    client, prior_usage, model, include_web_sources=False
                )
                extraction = validate_extraction(
                    payload, comments, article,
                    allow_invalid_insights=True,
                    allow_invalid_claims=True,
                )
                api_attempts.append(api_metadata)
                extraction["_meta"] = {
                    **api_metadata,
                    **expected_metadata,
                    "api_attempts": api_attempts,
                }
                write_json(article_dir / "extraction.json", extraction)
                return (
                    f"{len(extraction['claims'])} forecasts, "
                    f"{len(extraction['insights'])} insights (recovered)"
                )
            except Exception:
                pass
        for attempt in range(2):
            payload, api_metadata = run_structured_response(
                client, model, attempt_prompt, CLAIM_EXTRACTION_SCHEMA, "forecast_extraction",
                usage_log=usage_log,
                usage_context={
                    "stage": "extract",
                    "article_id": article.item_id,
                    "attempt": attempt + 1,
                    "repair": attempt > 0,
                },
            )
            api_attempts.append(api_metadata)
            try:
                extraction = validate_extraction(payload, comments, article)
                break
            except ValueError as exc:
                if attempt == 1:
                    extraction = validate_extraction(
                        payload, comments, article,
                        allow_invalid_insights=True,
                        allow_invalid_claims=True,
                    )
                    break
                attempt_prompt = build_extraction_repair_prompt(prompt, payload, exc)
        extraction["_meta"] = {
            **api_metadata,
            **expected_metadata,
            "api_attempts": api_attempts,
        }
        write_json(article_dir / "extraction.json", extraction)
        return f"{len(extraction['claims'])} forecasts, {len(extraction['insights'])} insights"

    run_article_jobs(
        jobs, extract_one, max_workers, "Extraction", usage_log, allow_partial=True
    )
    update_run_manifest(
        data_dir,
        extraction_model=model,
        extraction_prompt_version=EXTRACTION_PROMPT_VERSION,
    )
    print(f"\nExtraction complete. Results in {data_dir}")


def stage_research(target_date: str, model: str = "gpt-5.6-luna", max_workers: int = 40,
                   as_of: date | None = None, leaderboard_only: bool = False,
                   no_search: bool = False,
                   no_search_model: str = DEFAULT_NO_SEARCH_MODEL):
    """Stage 4: Build a web-grounded or closed-book outcome dossier."""
    from dotenv import load_dotenv
    load_dotenv()
    research_model = no_search_model if no_search else model
    research_method = RESEARCH_METHOD_NO_SEARCH if no_search else RESEARCH_METHOD_WEB
    research_prompt_version = (
        NO_SEARCH_EVIDENCE_PROMPT_VERSION if no_search else EVIDENCE_PROMPT_VERSION
    )
    reasoning_effort = "none" if no_search else None
    client = create_api_client(research_model)
    data_dir = get_data_dir(target_date)
    usage_log = data_dir / "api_usage.jsonl"
    prior_responses = latest_api_usage_records(usage_log, "research", research_model)
    evaluation_date = as_of or date.today()
    research_scope = (
        RESEARCH_SCOPE_LEADERBOARD if leaderboard_only else RESEARCH_SCOPE_ALL
    )
    article_inputs = []
    for article_dir in sorted(data_dir.iterdir()):
        if not article_dir.is_dir() or not (article_dir / "extraction.json").exists():
            continue
        article = Article(**read_json(article_dir / "meta.json"))
        extraction = read_json(article_dir / "extraction.json")
        article_inputs.append((article_dir, article, extraction))

    all_extractions = [extraction for _, _, extraction in article_inputs]
    all_claim_ids = {
        claim["claim_id"]
        for extraction in all_extractions
        for claim in extraction.get("claims", [])
    }
    if leaderboard_only:
        selection = leaderboard_research_selection(all_extractions)
        selected_claim_ids = selection["selected_claim_ids"]
        print(
            "Leaderboard research preselection: "
            f"{len(selection['selected_authors']):,} of {selection['total_authors']:,} authors, "
            f"{len(selected_claim_ids):,} of {selection['total_claims']:,} claims, "
            f"{len(selection['selected_article_ids']):,} articles",
            flush=True,
        )
    else:
        selected_claim_ids = all_claim_ids
        selection = {
            "selected_authors": {
                claim["author"]
                for extraction in all_extractions
                for claim in extraction.get("claims", [])
                if is_attributable_author(claim.get("author"))
            },
            "selected_article_ids": {
                extraction["article_id"]
                for extraction in all_extractions
                if extraction.get("claims")
            },
            "total_authors": len({
                claim["author"]
                for extraction in all_extractions
                for claim in extraction.get("claims", [])
                if is_attributable_author(claim.get("author"))
            }),
            "total_claims": len(all_claim_ids),
        }
    jobs = []
    for article_dir, article, extraction in article_inputs:
        selected_claims = [
            claim for claim in extraction["claims"]
            if claim["claim_id"] in selected_claim_ids
        ]
        prompt = (
            build_no_search_research_prompt(article, selected_claims, evaluation_date)
            if no_search
            else build_research_prompt(article, selected_claims, evaluation_date)
        )
        expected_metadata = {
            "requested_model": research_model,
            "prompt_version": research_prompt_version,
            "evaluation_as_of": evaluation_date.isoformat(),
            "research_scope": research_scope,
            "input_sha256": text_digest(prompt),
            **model_runtime_metadata(research_model),
        }
        if no_search:
            expected_metadata.update({
                "research_method": research_method,
                "reasoning_effort": reasoning_effort,
            })
        evidence_file = article_dir / "evidence.json"
        if cache_matches(evidence_file, expected_metadata):
            continue
        jobs.append((
            article_dir, article, extraction, selected_claims, prompt, expected_metadata,
        ))

    if not jobs:
        print("No articles to research.")
        return

    selected_jobs = sum(bool(job[3]) for job in jobs)
    research_description = "closed-book assessment" if no_search else "web research"
    print(
        f"Preparing evidence for {len(jobs)} articles with {max_workers} workers; "
        f"{selected_jobs} require {research_description} with {research_model}..."
    )

    def research_one(job):
        (
            article_dir, article, extraction, selected_claims, prompt, expected_metadata,
        ) = job
        claims = extraction["claims"]
        if selected_claims:
            evidence = None
            recovery_error = None
            prior_usage = prior_responses.get(article.item_id)
            if prior_usage and prior_usage.get("input_sha256") in {
                None, expected_metadata["input_sha256"]
            }:
                try:
                    payload, api_metadata = retrieve_structured_response(
                        client, prior_usage, research_model,
                        include_web_sources=not no_search,
                    )
                    evidence = validate_evidence(
                        payload, selected_claims, evaluation_date,
                        api_metadata["consulted_sources"],
                        fill_missing=True,
                        require_sources=not no_search,
                    )
                except Exception as exc:
                    recovery_error = f"{type(exc).__name__}: {exc}"
            if evidence is None:
                payload, api_metadata = run_structured_response(
                    client, research_model, prompt, EVIDENCE_SCHEMA, "forecast_evidence",
                    use_web=not no_search,
                    usage_log=usage_log,
                    usage_context={
                        "stage": "research",
                        "article_id": article.item_id,
                        "prompt_version": research_prompt_version,
                        "evaluation_as_of": evaluation_date.isoformat(),
                        "research_method": research_method,
                        "input_sha256": expected_metadata["input_sha256"],
                    },
                    reasoning_effort=reasoning_effort,
                )
                evidence = validate_evidence(
                    payload, selected_claims, evaluation_date,
                    api_metadata["consulted_sources"],
                    require_sources=not no_search,
                )
                if recovery_error:
                    api_metadata["recovery_error"] = recovery_error
        else:
            evidence = {"claims": []}
            api_metadata = {
                "response_id": None,
                "requested_model": research_model,
                "response_model": None,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "consulted_sources": [],
            }
        evidence = complete_research_scope(claims, evidence, research_scope)
        evidence.update({
            "schema_version": SCHEMA_VERSION,
            "article_id": article.item_id,
            "evaluation_as_of": evaluation_date.isoformat(),
            "_meta": {
                **api_metadata,
                **expected_metadata,
            },
        })
        write_json(article_dir / "evidence.json", evidence)
        source_count = sum(len(item["sources"]) for item in evidence["claims"])
        not_researched = sum(
            item["research_status"] == "not_researched" for item in evidence["claims"]
        )
        suffix = f", {not_researched} not researched" if not_researched else ""
        if no_search:
            assessed = len(selected_claims)
            return f"{assessed} closed-book assessments{suffix}"
        return f"{source_count} cited sources{suffix}"

    run_article_jobs(
        jobs, research_one, max_workers, "Research", usage_log, allow_partial=True
    )
    update_run_manifest(
        data_dir,
        research_model=research_model,
        evidence_prompt_version=research_prompt_version,
        evaluation_as_of=evaluation_date.isoformat(),
        research_method=research_method,
        research_reasoning_effort=reasoning_effort,
        research_scope=research_scope,
        research_selected_authors=len(selection["selected_authors"]),
        research_selected_claims=len(selected_claim_ids),
        research_selected_articles=len(selection["selected_article_ids"]),
        research_total_authors=selection["total_authors"],
        research_total_claims=selection["total_claims"],
    )
    print(f"\nResearch complete. Results in {data_dir}")


def _enforce_evidence_status(judgments: dict, evidence: dict) -> None:
    status_by_id = {item["claim_id"]: item["research_status"] for item in evidence["claims"]}
    for judgment in judgments["judgments"]:
        status = status_by_id[judgment["claim_id"]]
        expected_outcome = {
            "insufficient": "unresolved",
            "not_researched": "unresolved",
            "already_decided": "already_decided",
        }.get(status)
        if expected_outcome and judgment["outcome"] != expected_outcome:
            raise ValueError(
                f"Claim with {status} evidence status had outcome "
                f"{judgment['outcome']!r}: {judgment['claim_id']}"
            )


def complete_grader_judgments(graded: dict, claims: list[dict], evidence: dict) -> dict:
    """Add deterministic non-scoring decisions for claims graders must not receive."""
    evidence_by_id = {item["claim_id"]: item for item in evidence["claims"]}
    graded_by_id = {item["claim_id"]: item for item in graded["judgments"]}
    completed = []
    for claim in claims:
        claim_id = claim["claim_id"]
        evidence_item = evidence_by_id[claim_id]
        status = evidence_item["research_status"]
        if status == "sufficient":
            completed.append(graded_by_id[claim_id])
        elif status == "already_decided":
            decidable_at = evidence_item.get("decidable_at")
            completed.append({
                "claim_id": claim_id,
                "outcome": "already_decided",
                "confidence": 1.0,
                "resolution_date": evidence_item.get("resolution_date") or decidable_at,
                "rationale": (
                    f"Excluded from scoring because the outcome was publicly decidable by "
                    f"{decidable_at}, not after this statement was written."
                ),
            })
        elif status == "not_researched":
            completed.append({
                "claim_id": claim_id,
                "outcome": "unresolved",
                "confidence": 1.0,
                "resolution_date": None,
                "rationale": "Not selected by the leaderboard-relevant research scope.",
            })
        else:
            completed.append({
                "claim_id": claim_id,
                "outcome": "unresolved",
                "confidence": 1.0,
                "resolution_date": None,
                "rationale": "Evidence was insufficient at the evaluation cutoff.",
            })
    result = {"judgments": completed}
    if graded.get("warnings"):
        result["warnings"] = graded["warnings"]
    return result


def stage_judge(target_date: str, model: str = "gpt-5.6-luna", max_workers: int = 40,
                graders: int = 2, adjudicator_model: str | None = None,
                as_of: date | None = None):
    """Stage 5: Run independent judges and adjudicate only disagreements."""
    from dotenv import load_dotenv
    if graders < 2:
        raise ValueError("At least two independent graders are required")
    load_dotenv()
    client = create_api_client(model)
    data_dir = get_data_dir(target_date)
    usage_log = data_dir / "api_usage.jsonl"
    prior_judge_usage = load_api_usage_records(usage_log)
    evaluation_date = as_of or date.today()
    adjudicator = adjudicator_model or model
    grader_models = [model] * graders
    judgment_slots = threading.Semaphore(max_workers)
    jobs = []
    for article_dir in sorted(data_dir.iterdir()):
        if not article_dir.is_dir() or not (article_dir / "evidence.json").exists():
            continue
        article = Article(**read_json(article_dir / "meta.json"))
        extraction = read_json(article_dir / "extraction.json")
        evidence = read_json(article_dir / "evidence.json")
        if evidence.get("evaluation_as_of") != evaluation_date.isoformat():
            raise RuntimeError(f"Evidence cutoff mismatch in {article_dir}")
        sufficient_ids = {
            item["claim_id"] for item in evidence["claims"]
            if item["research_status"] == "sufficient"
        }
        gradable_claims = [
            claim for claim in extraction["claims"] if claim["claim_id"] in sufficient_ids
        ]
        gradable_evidence = {
            "claims": [
                item for item in evidence["claims"] if item["claim_id"] in sufficient_ids
            ]
        }
        prompt = build_judgment_prompt(
            article, gradable_claims, gradable_evidence, evaluation_date
        )
        expected_metadata = {
            "grader_models": grader_models,
            "adjudicator_model": adjudicator,
            "prompt_version": JUDGMENT_PROMPT_VERSION,
            "evaluation_as_of": evaluation_date.isoformat(),
            "research_scope": evidence.get("_meta", {}).get(
                "research_scope", RESEARCH_SCOPE_ALL
            ),
            "evaluation_input_sha256": text_digest(json.dumps({
                "claims": [public_claim(claim) for claim in extraction["claims"]],
                "evidence": public_evidence(evidence),
            }, sort_keys=True)),
            "input_sha256": text_digest(prompt),
            **model_runtime_metadata(model),
        }
        judgments_file = article_dir / "judgments.json"
        if cache_matches(judgments_file, expected_metadata):
            continue
        jobs.append((
            article_dir, article, extraction, evidence, gradable_claims,
            gradable_evidence, prompt, expected_metadata,
        ))

    if not jobs:
        print("No articles to judge.")
        return

    print(f"Judging forecasts for {len(jobs)} articles with {graders} graders...")

    def run_judgment_response(article_id, response_model, response_prompt, response_claims,
                              response_evidence, role, grader_index=None):
        input_sha256 = text_digest(response_prompt)
        usage_context = {
            "stage": "judge",
            "role": role,
            "article_id": article_id,
            "prompt_version": JUDGMENT_PROMPT_VERSION,
            "evaluation_as_of": evaluation_date.isoformat(),
            "input_sha256": input_sha256,
        }
        if grader_index is not None:
            usage_context["grader"] = grader_index
        prior_usage = latest_matching_api_usage(
            prior_judge_usage, "judge", response_model,
            **{key: usage_context[key] for key in ("role", "article_id", "grader") if key in usage_context},
        )
        recovery_error = None
        if prior_usage and prior_usage.get("input_sha256") == input_sha256:
            try:
                payload, api_metadata = retrieve_structured_response(
                    client, prior_usage, response_model, include_web_sources=False
                )
                result = validate_judgments(payload, response_claims, evaluation_date)
                _enforce_evidence_status(result, response_evidence)
                return result, api_metadata
            except Exception as exc:
                recovery_error = f"{type(exc).__name__}: {exc}"

        with judgment_slots:
            payload, api_metadata = run_structured_response(
                client, response_model, response_prompt, JUDGMENT_SCHEMA,
                "forecast_adjudication" if role == "adjudicator" else "forecast_judgments",
                usage_log=usage_log,
                usage_context=usage_context,
            )
        result = validate_judgments(payload, response_claims, evaluation_date)
        _enforce_evidence_status(result, response_evidence)
        api_metadata["input_sha256"] = input_sha256
        if recovery_error:
            api_metadata["recovery_error"] = recovery_error
        return result, api_metadata

    def judge_one(job):
        from concurrent.futures import ThreadPoolExecutor

        (
            article_dir, article, extraction, evidence, gradable_claims,
            gradable_evidence, prompt, expected_metadata,
        ) = job
        claims = extraction["claims"]
        grader_results = []
        grader_metadata = []
        if claims:
            def grade_one(grader_job):
                grader_index, grader_model = grader_job
                if gradable_claims:
                    graded, api_metadata = run_judgment_response(
                        article.item_id, grader_model, prompt, gradable_claims,
                        gradable_evidence, "grader", grader_index,
                    )
                else:
                    graded = {"judgments": []}
                    api_metadata = None
                result = complete_grader_judgments(graded, claims, evidence)
                return grader_index, result, api_metadata

            with ThreadPoolExecutor(max_workers=graders) as grader_executor:
                completed_graders = sorted(grader_executor.map(
                    grade_one, enumerate(grader_models, start=1)
                ))
            grader_results = [result for _, result, _ in completed_graders]
            grader_metadata = [metadata for _, _, metadata in completed_graders]

            grader_maps = [
                {item["claim_id"]: item["outcome"] for item in result["judgments"]}
                for result in grader_results
            ]
            disputed_ids = {
                claim["claim_id"]
                for claim in claims
                if len({grader_map[claim["claim_id"]] for grader_map in grader_maps}) > 1
            }
        else:
            disputed_ids = set()

        adjudication = None
        adjudication_metadata = None
        if disputed_ids:
            disputed_claims = [claim for claim in claims if claim["claim_id"] in disputed_ids]
            disputed_evidence = {
                "claims": [item for item in evidence["claims"] if item["claim_id"] in disputed_ids]
            }
            prior_judgments = [
                {
                    "grader": index + 1,
                    "judgments": [
                        item for item in result["judgments"] if item["claim_id"] in disputed_ids
                    ],
                }
                for index, result in enumerate(grader_results)
            ]
            prompt = build_judgment_prompt(
                article, disputed_claims, disputed_evidence, evaluation_date, prior_judgments
            )
            adjudication, adjudication_metadata = run_judgment_response(
                article.item_id, adjudicator, prompt, disputed_claims,
                disputed_evidence, "adjudicator",
            )

        consensus = build_consensus(claims, evidence, grader_results, adjudication)
        result = {
            "schema_version": SCHEMA_VERSION,
            "article_id": article.item_id,
            "evaluation_as_of": evaluation_date.isoformat(),
            "graders": grader_results,
            "adjudication": adjudication,
            "consensus": consensus,
            "_meta": {
                **expected_metadata,
                "grader_models": grader_models,
                "grader_responses": grader_metadata,
                "adjudicator_model": adjudicator,
                "adjudication_response": adjudication_metadata,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        }
        write_json(article_dir / "judgments.json", result)
        return f"{len(consensus)} claims, {len(disputed_ids)} adjudicated"

    run_article_jobs(
        jobs, judge_one, max_workers, "Judging", usage_log, allow_partial=True
    )
    update_run_manifest(
        data_dir,
        grader_models=grader_models,
        adjudicator_model=adjudicator,
        judgment_prompt_version=JUDGMENT_PROMPT_VERSION,
        evaluation_as_of=evaluation_date.isoformat(),
    )
    print(f"\nJudging complete. Results in {data_dir}")


def stage_analyze(target_date: str, model: str = "gpt-5.6-luna", max_workers: int = 40,
                  graders: int = 2, adjudicator_model: str | None = None,
                  as_of: date | None = None, leaderboard_only: bool = False,
                  no_search: bool = False,
                  no_search_model: str = DEFAULT_NO_SEARCH_MODEL):
    """Run the separated extraction, research, and judging stages."""
    stage_extract(target_date, model, max_workers)
    stage_research(
        target_date, model, max_workers, as_of, leaderboard_only,
        no_search, no_search_model,
    )
    stage_judge(target_date, model, max_workers, graders, adjudicator_model, as_of)


def deduplicate_claims(claims: list[dict]) -> list[dict]:
    """Deduplicate cumulative dated snapshots by stable claim identity."""
    by_id = {}
    for claim in claims:
        claim_id = claim["claim_id"]
        existing = by_id.get(claim_id)
        if existing:
            for field_name in ("comment_id", "author", "quote"):
                if existing.get(field_name) != claim.get(field_name):
                    raise ValueError(
                        f"Claim identity changed {field_name} across snapshots: {claim_id}"
                    )
        if not existing or claim.get("evaluation_as_of", "") >= existing.get("evaluation_as_of", ""):
            by_id[claim_id] = claim
    return list(by_id.values())


def is_attributable_author(author: str | None) -> bool:
    """Return whether forecasts can be assigned to a distinct HN account."""
    return bool(author and author != "[deleted]")


def forecast_units(claims: list[dict]) -> list[dict]:
    """Collapse correlated claims from one article/category into one scoring unit."""
    groups = {}
    for claim in deduplicate_claims(claims):
        if claim.get("score") is None or not is_attributable_author(claim.get("author")):
            continue
        key = (claim["author"], claim["article_id"], claim["category"])
        groups.setdefault(key, []).append(claim)

    units = []
    for (author, article_id, category), grouped_claims in groups.items():
        units.append({
            "author": author,
            "article_id": article_id,
            "category": category,
            "score": sum(claim["score"] for claim in grouped_claims) / len(grouped_claims),
            "claim_count": len(grouped_claims),
            "claim_ids": [claim["claim_id"] for claim in grouped_claims],
        })
    return units


def compute_user_stats(claims: list[dict]) -> list[dict]:
    """Compute shrinkage estimates and approximate 95% intervals on bounded scores."""
    unique_claims = deduplicate_claims(claims)
    units = forecast_units(unique_claims)
    if not units:
        return []

    global_probability = sum((unit["score"] + 1.0) / 2.0 for unit in units) / len(units)
    global_probability = min(0.99, max(0.01, global_probability))
    prior_alpha = global_probability * PRIOR_STRENGTH
    prior_beta = (1.0 - global_probability) * PRIOR_STRENGTH

    claims_by_author = {}
    for claim in unique_claims:
        if claim.get("score") is not None and is_attributable_author(claim.get("author")):
            claims_by_author.setdefault(claim["author"], []).append(claim)
    units_by_author = {}
    for unit in units:
        units_by_author.setdefault(unit["author"], []).append(unit)

    stats = []
    for author, author_units in units_by_author.items():
        author_claims = claims_by_author[author]
        probabilities = [(unit["score"] + 1.0) / 2.0 for unit in author_units]
        alpha = prior_alpha + sum(probabilities)
        beta = prior_beta + len(probabilities) - sum(probabilities)
        posterior_probability = alpha / (alpha + beta)
        posterior_variance = alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1.0))
        margin = 1.96 * math.sqrt(posterior_variance)
        lower_probability = max(0.0, posterior_probability - margin)
        upper_probability = min(1.0, posterior_probability + margin)
        article_count = len({unit["article_id"] for unit in author_units})
        topic_count = len({unit["category"] for unit in author_units})
        eligible = (
            len(author_units) >= MIN_RESOLVED_FORECASTS
            and article_count >= MIN_DISTINCT_ARTICLES
            and topic_count >= MIN_DISTINCT_TOPICS
        )
        stats.append({
            "username": author,
            "posterior_score": round(2.0 * posterior_probability - 1.0, 3),
            "lower_bound": round(2.0 * lower_probability - 1.0, 3),
            "upper_bound": round(2.0 * upper_probability - 1.0, 3),
            "raw_score": round(sum(unit["score"] for unit in author_units) / len(author_units), 3),
            "num_forecast_units": len(author_units),
            "num_claims": len(author_claims),
            "num_articles": article_count,
            "num_topics": topic_count,
            "eligible": eligible,
            "claims": author_claims,
        })

    stats.sort(key=lambda item: (
        not item["eligible"],
        -item["lower_bound"],
        -item["posterior_score"],
        -item["num_forecast_units"],
        item["username"].casefold(),
    ))
    return stats


def stage_parse(target_date: str):
    """Stage 6: Materialize validated claim evaluations and a date-level corpus."""
    data_dir = get_data_dir(target_date)
    all_claims = []
    all_insights = []
    evaluation_dates = set()
    seen_claim_ids = set()
    pending_evaluations = []
    stale_evaluations = []

    for article_dir in sorted(data_dir.iterdir()):
        if not article_dir.is_dir():
            continue
        judgments_file = article_dir / "judgments.json"
        if not judgments_file.exists():
            evaluation_file = article_dir / "evaluation.json"
            if evaluation_file.exists():
                stale_evaluations.append(evaluation_file)
            continue

        article = Article(**read_json(article_dir / "meta.json"))
        extraction = read_json(article_dir / "extraction.json")
        judgments = read_json(judgments_file)
        if extraction.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported extraction schema in {article_dir}")
        if judgments.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported judgment schema in {article_dir}")
        if extraction.get("article_id") != article.item_id:
            raise ValueError(f"Extraction article mismatch in {article_dir}")
        if judgments.get("article_id") != article.item_id:
            raise ValueError(f"Judgment article mismatch in {article_dir}")
        evaluation_as_of = judgments["evaluation_as_of"]
        parse_date_value(evaluation_as_of, "evaluation_as_of")
        evaluation_dates.add(evaluation_as_of)

        article_claims = []
        for claim in judgments["consensus"]:
            if claim["claim_id"] in seen_claim_ids:
                raise ValueError(f"Duplicate claim within date corpus: {claim['claim_id']}")
            seen_claim_ids.add(claim["claim_id"])
            record = {
                **claim,
                "article_id": article.item_id,
                "article_title": article.title,
                "hn_url": article.hn_url,
                "snapshot_date": target_date,
                "evaluation_as_of": evaluation_as_of,
            }
            article_claims.append(record)
            all_claims.append(record)

        article_insights = [
            {
                **insight,
                "article_id": article.item_id,
                "article_title": article.title,
                "hn_url": article.hn_url,
                "snapshot_date": target_date,
            }
            for insight in extraction["insights"]
        ]
        all_insights.extend(article_insights)
        evaluation = {
            "schema_version": SCHEMA_VERSION,
            "article_id": article.item_id,
            "evaluation_as_of": evaluation_as_of,
            "summary": extraction["summary"],
            "interestingness": extraction["interestingness"],
            "claims": article_claims,
            "insights": article_insights,
        }
        resolved_count = sum(claim["score"] is not None for claim in article_claims)
        pending_evaluations.append((
            article_dir / "evaluation.json", evaluation, len(article_claims), resolved_count,
        ))

    if len(evaluation_dates) > 1:
        raise ValueError(f"Mixed evaluation cutoffs in {data_dir}: {sorted(evaluation_dates)}")

    for evaluation_file in stale_evaluations:
        evaluation_file.unlink()
    for evaluation_file, evaluation, claim_count, resolved_count in pending_evaluations:
        write_json(evaluation_file, evaluation)
        print(
            f"Materialized {claim_count} claims ({resolved_count} resolved) "
            f"from {evaluation['article_id']}"
        )

    aggregate = {
        "schema_version": SCHEMA_VERSION,
        "evaluation_as_of": next(iter(evaluation_dates), None),
        "claims": all_claims,
        "insights": all_insights,
    }
    aggregate_file = data_dir / "all_claims.json"
    write_json(aggregate_file, aggregate)

    stats = compute_user_stats(all_claims)
    eligible_count = sum(item["eligible"] for item in stats)
    print(f"\nStructured evaluations saved to {aggregate_file}")
    print(f"Resolved track records: {len(stats)} users, {eligible_count} leaderboard-eligible")


def stage_clean(target_date: str, stage: str | None = None, article_id: str | None = None):
    """Clean cached data for a date, optionally filtered by stage or article."""
    data_dir = get_data_dir(target_date)

    if not data_dir.exists():
        print(f"No data directory for {target_date}")
        return

    stage_files = {
        "fetch": ["meta.json", "article.txt", "article_error.txt", "comments.json"],
        "prompt": ["extraction_prompt.md", "prompt.md"],
        "extract": ["extraction.json", "response.md"],
        "research": ["evidence.json"],
        "judge": ["judgments.json"],
        "parse": ["evaluation.json", "grades.json", "score.json"],
    }
    stage_order = ["fetch", "prompt", "extract", "research", "judge", "parse"]
    requested_stage = "extract" if stage == "analyze" else stage

    # Determine which stages to clean
    if requested_stage:
        if requested_stage not in stage_order:
            print(f"Unknown stage: {stage}")
            return
        stage_idx = stage_order.index(requested_stage)
        stages_to_clean = stage_order[stage_idx:]
    else:
        stages_to_clean = stage_order

    files_to_delete = set()
    for s in stages_to_clean:
        files_to_delete.update(stage_files.get(s, []))

    # Get article directories to clean
    if article_id:
        article_dirs = [data_dir / article_id]
        if not article_dirs[0].exists():
            print(f"Article {article_id} not found")
            return
    else:
        article_dirs = [d for d in data_dir.iterdir() if d.is_dir()]

    # Clean files
    deleted_count = 0
    for article_dir in article_dirs:
        for filename in files_to_delete:
            filepath = article_dir / filename
            if filepath.exists():
                filepath.unlink()
                deleted_count += 1

        # If cleaning fetch, remove the entire article directory if empty
        if "fetch" in stages_to_clean:
            if article_dir.exists() and not any(article_dir.iterdir()):
                article_dir.rmdir()

    if not article_id and "fetch" in stages_to_clean:
        for filename in ("frontpage.json", "search.json"):
            search_file = data_dir / filename
            if search_file.exists():
                search_file.unlink()
                deleted_count += 1

    if "parse" in stages_to_clean:
        for filename in ("all_claims.json", "all_grades.json"):
            aggregate_file = data_dir / filename
            if aggregate_file.exists():
                aggregate_file.unlink()
                deleted_count += 1

    for generated_file in (
        data_dir / "run.json",
        data_dir / "summary.html",
        get_output_dir(target_date) / "index.html",
        get_output_dir() / "index.html",
        get_output_dir() / "hall-of-fame.html",
    ):
        if generated_file.exists():
            generated_file.unlink()
            deleted_count += 1

    stage_desc = f"stage '{stage}' and downstream" if stage else "all stages"
    article_desc = f" for article {article_id}" if article_id else ""
    print(f"Cleaned {stage_desc}{article_desc}: {deleted_count} files deleted")


def get_all_output_dates() -> list[str]:
    """Get all dates that have been rendered to output directory."""
    output_base = get_output_dir()
    if not output_base.exists():
        return []
    dates = []
    for d in output_base.iterdir():
        if d.is_dir() and (d / "index.html").exists():
            dates.append(d.name)
    return sorted(dates)


def render_evaluation_html(evaluation: dict) -> str:
    """Render a validated article evaluation with visible source citations."""
    if not evaluation:
        return '<p class="placeholder">No structured evaluation available.</p>'

    parts = [
        f'<p class="evaluation-cutoff">Evaluated through {html.escape(evaluation["evaluation_as_of"])}</p>',
        f'<p class="evaluation-summary">{html.escape(evaluation.get("summary", ""))}</p>',
    ]
    claims = evaluation.get("claims", [])
    if claims:
        parts.append('<h2>Forecasts</h2><div class="claim-list">')
        for claim in claims:
            outcome = claim["outcome"]
            outcome_label = outcome.replace("_", " ").title()
            score = claim.get("score")
            score_text = "unscored" if score is None else f"{score:+.1f}"
            username = html.escape(claim["author"])
            user_url = "https://news.ycombinator.com/user?id=" + urllib.parse.quote(claim["author"])
            comment_url = "https://news.ycombinator.com/item?id=" + urllib.parse.quote(claim["comment_id"])
            source_html = ""
            sources = claim.get("sources", [])
            if sources:
                links = []
                for source in sources:
                    source_url = html.escape(source["url"], quote=True)
                    source_title = html.escape(source["title"] or source["url"])
                    source_date = f' ({html.escape(source["published_at"])})' if source["published_at"] else ""
                    links.append(
                        f'<li><a href="{source_url}" target="_blank" rel="noopener">'
                        f'{source_title}</a>{source_date}</li>'
                    )
                source_html = (
                    f'<details class="sources"><summary>Evidence ({len(sources)})</summary>'
                    f'<ol>{"".join(links)}</ol></details>'
                )
            lead_time = claim.get("lead_years")
            lead_html = f" &middot; {lead_time:.1f} years lead" if lead_time is not None else ""
            parts.append(
                f'<article class="claim-item outcome-{html.escape(outcome)}">'
                f'<div class="claim-head"><span class="outcome">{outcome_label}</span>'
                f'<span class="claim-score">{score_text}</span></div>'
                f'<blockquote><a href="{comment_url}" target="_blank" rel="noopener">'
                f'{html.escape(claim["quote"])}</a></blockquote>'
                f'<p class="normalized-claim">{html.escape(claim["claim"])}</p>'
                f'<p class="claim-result">{html.escape(claim.get("rationale", ""))}</p>'
                f'<div class="claim-meta"><a href="{user_url}" target="_blank" rel="noopener">{username}</a>'
                f' &middot; {html.escape(claim["category"])} &middot; confidence {claim["confidence"]:.0%}'
                f'{lead_html}</div>{source_html}</article>'
            )
        parts.append("</div>")
    else:
        parts.append("<h2>Forecasts</h2><p>No explicit falsifiable forecasts were found.</p>")

    insights = evaluation.get("insights", [])
    if insights:
        parts.append('<h2>Unscored insights</h2><div class="insight-list">')
        for insight in insights:
            comment_url = "https://news.ycombinator.com/item?id=" + urllib.parse.quote(insight["comment_id"])
            parts.append(
                '<article class="insight-item">'
                f'<blockquote><a href="{comment_url}" target="_blank" rel="noopener">'
                f'{html.escape(insight["quote"])}</a></blockquote>'
                f'<p>{html.escape(insight["insight"])}</p>'
                f'<div class="claim-meta">{html.escape(insight["author"])} &middot; '
                f'{html.escape(insight["kind"].replace("_", " "))}</div></article>'
            )
        parts.append("</div>")
    return "".join(parts)


def stage_render(target_date: str, update_index: bool = True):
    """Stage 7: Render HTML summary to output directory."""
    data_dir = get_data_dir(target_date)
    output_dir = get_output_dir(target_date)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load frontpage
    frontpage_file = data_dir / "frontpage.json"
    with open(frontpage_file, encoding="utf-8") as f:
        articles = [Article(**a) for a in json.load(f)]

    # Collect all article data
    articles_data = []
    for article in articles:
        article_dir = data_dir / article.item_id
        if not article_dir.is_dir():
            continue

        evaluation_file = article_dir / "evaluation.json"
        evaluation = read_json(evaluation_file) if evaluation_file.exists() else {}

        # Load prompt if available
        prompt_file = article_dir / "extraction_prompt.md"
        prompt = prompt_file.read_text(encoding="utf-8") if prompt_file.exists() else ""

        score = evaluation.get("interestingness")

        articles_data.append({
            "article": article,
            "prompt": prompt,
            "score": score,
            "evaluation_html": render_evaluation_html(evaluation),
        })

    # Get all dates for navigation
    all_dates = get_all_output_dates()
    # Add current date if not yet in list (we're about to render it)
    if target_date not in all_dates:
        all_dates = sorted(all_dates + [target_date])
    current_idx = all_dates.index(target_date)
    prev_date = all_dates[current_idx - 1] if current_idx > 0 else None
    next_date = all_dates[current_idx + 1] if current_idx < len(all_dates) - 1 else None

    # Build HTML
    html_parts = [f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>HN Time Capsule - {target_date}</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
               margin: 0; padding: 0; line-height: 1.6; height: 100vh; overflow: hidden; }}
        .container {{ display: flex; height: 100vh; }}

        /* Sidebar */
        .sidebar {{ width: 350px; min-width: 350px; background: #f5f5f5; border-right: 1px solid #ddd;
                   overflow-y: auto; padding: 15px; }}
        .sidebar h1 {{ color: #ff6600; font-size: 1.3em; margin: 0 0 5px 0; }}
        .sidebar h1 a {{ color: #ff6600; text-decoration: none; }}
        .sidebar h1 a:hover {{ text-decoration: underline; }}
        .sidebar h2 {{ font-size: 0.95em; color: #666; margin: 0 0 8px 0; font-weight: normal; }}
        .nav {{ display: flex; gap: 10px; margin-bottom: 15px; font-size: 0.85em; }}
        .nav a {{ color: #0066cc; text-decoration: none; }}
        .nav a:hover {{ text-decoration: underline; }}
        .nav .disabled {{ color: #ccc; }}
        .article-item {{ padding: 10px; margin-bottom: 8px; background: #fff; border-radius: 6px;
                        cursor: pointer; border: 2px solid transparent; transition: all 0.15s;
                        display: flex; align-items: flex-start; gap: 10px; }}
        .article-item:hover {{ border-color: #ff6600; }}
        .article-item.selected {{ border-color: #ff6600; background: #fff5f0; }}
        .article-item .score-box {{ width: 36px; height: 36px; border-radius: 6px; display: flex;
                                   align-items: center; justify-content: center; font-weight: bold;
                                   font-size: 0.85em; flex-shrink: 0; }}
        .article-item .score-box.score-10 {{ background: #c2410c; color: white; }}
        .article-item .score-box.score-9 {{ background: #ea580c; color: white; }}
        .article-item .score-box.score-8 {{ background: #f97316; color: white; }}
        .article-item .score-box.score-7 {{ background: #fb923c; color: #333; }}
        .article-item .score-box.score-6 {{ background: #fdba74; color: #333; }}
        .article-item .score-box.score-5 {{ background: #fed7aa; color: #333; }}
        .article-item .score-box.score-4 {{ background: #e5e7eb; color: #666; }}
        .article-item .score-box.score-3 {{ background: #d1d5db; color: #666; }}
        .article-item .score-box.score-2 {{ background: #9ca3af; color: white; }}
        .article-item .score-box.score-1 {{ background: #6b7280; color: white; }}
        .article-item .score-box.score-0 {{ background: #4b5563; color: white; }}
        .article-item .score-box.score-none {{ background: #eee; color: #999; font-size: 0.7em; }}
        .article-item .content {{ flex: 1; min-width: 0; }}
        .article-item .title {{ font-size: 0.9em; font-weight: 500; margin-bottom: 4px; color: #333; }}
        .article-item .meta {{ font-size: 0.75em; color: #888; }}
        .score {{ display: inline-block; padding: 2px 6px; border-radius: 10px; font-weight: bold;
                 font-size: 0.7em; margin-left: 6px; vertical-align: middle; }}
        .score.score-10 {{ background: #c2410c; color: white; }}
        .score.score-9 {{ background: #ea580c; color: white; }}
        .score.score-8 {{ background: #f97316; color: white; }}
        .score.score-7 {{ background: #fb923c; color: #333; }}
        .score.score-6 {{ background: #fdba74; color: #333; }}
        .score.score-5 {{ background: #fed7aa; color: #333; }}
        .score.score-4 {{ background: #e5e7eb; color: #666; }}
        .score.score-3 {{ background: #d1d5db; color: #666; }}
        .score.score-2 {{ background: #9ca3af; color: white; }}
        .score.score-1 {{ background: #6b7280; color: white; }}
        .score.score-0 {{ background: #4b5563; color: white; }}

        /* Main content */
        .main {{ flex: 1; overflow-y: auto; padding: 30px 40px; background: #fff; }}
        .main-inner {{ max-width: 800px; }}
        .main h1 {{ margin-top: 0; font-size: 1.5em; color: #333; }}
        .main .article-meta {{ color: #666; font-size: 0.9em; margin-bottom: 20px; padding-bottom: 15px;
                              border-bottom: 1px solid #eee; }}
        .main .article-meta a {{ color: #0066cc; }}
        .analysis {{ font-size: 0.95em; line-height: 1.5; }}
        .prompt-section {{ margin-top: 20px; }}
        .prompt-section summary {{ cursor: pointer; color: #0066cc; font-size: 0.9em; }}
        .prompt-content {{ white-space: pre-wrap; font-size: 0.85em; background: #f5f5f5;
                          padding: 15px; border-radius: 4px; margin-top: 10px; max-height: 400px; overflow-y: auto; }}
        .placeholder {{ color: #999; text-align: center; margin-top: 100px; }}

        /* Structured evaluation content */
        .analysis h1, .analysis h2, .analysis h3 {{ margin-top: 1.2em; margin-bottom: 0.4em; color: #333; }}
        .analysis h1 {{ font-size: 1.3em; border-bottom: 1px solid #eee; padding-bottom: 0.3em; }}
        .analysis h2 {{ font-size: 1.15em; }}
        .analysis h3 {{ font-size: 1.05em; }}
        .analysis p {{ margin: 0.6em 0; }}
        .analysis ul, .analysis ol {{ margin: 0.6em 0; padding-left: 1.5em; }}
        .analysis li {{ margin: 0.25em 0; }}
        .analysis strong {{ color: #333; }}
        .analysis blockquote {{ border-left: 3px solid #ff6600; margin: 0.8em 0; padding-left: 1em; color: #555; }}
        .analysis code {{ background: #f5f5f5; padding: 0.15em 0.4em; border-radius: 3px; font-size: 0.9em; }}
        .analysis pre {{ background: #f5f5f5; padding: 0.8em; border-radius: 4px; overflow-x: auto; margin: 0.6em 0; }}
        .analysis pre code {{ background: none; padding: 0; }}
        .analysis hr {{ border: none; border-top: 1px solid #eee; margin: 1em 0; }}
        .evaluation-cutoff {{ color: #777; font-size: 0.82em; margin: 0 0 8px; }}
        .evaluation-summary {{ font-size: 1.02em; color: #333; }}
        .claim-list, .insight-list {{ display: flex; flex-direction: column; gap: 12px; }}
        .claim-item, .insight-item {{ border: 1px solid #e5e7eb; border-left: 4px solid #6b7280;
                                    border-radius: 6px; padding: 14px; background: #fff; }}
        .claim-item.outcome-true, .claim-item.outcome-mostly_true {{ border-left-color: #15803d; }}
        .claim-item.outcome-false, .claim-item.outcome-mostly_false {{ border-left-color: #b91c1c; }}
        .claim-head {{ display: flex; align-items: center; gap: 8px; margin-bottom: 8px; }}
        .outcome {{ font-weight: 700; text-transform: uppercase; font-size: 0.78em; }}
        .claim-score {{ margin-left: auto; font-variant-numeric: tabular-nums; font-weight: 700; }}
        .claim-item blockquote, .insight-item blockquote {{ margin: 0 0 8px; padding-left: 10px;
                                                          border-left: 2px solid #d1d5db; color: #555; }}
        .claim-item blockquote a, .insight-item blockquote a {{ color: inherit; text-decoration: none; }}
        .normalized-claim {{ font-weight: 600; }}
        .claim-result {{ color: #444; }}
        .claim-meta {{ color: #777; font-size: 0.8em; }}
        .claim-meta a, .sources a {{ color: #0066cc; }}
        .sources {{ margin-top: 10px; font-size: 0.85em; }}
        @media (max-width: 760px) {{
            body {{ height: auto; overflow: auto; }}
            .container {{ display: block; height: auto; }}
            .sidebar {{ width: 100%; min-width: 0; max-height: 42vh; border-right: 0; border-bottom: 1px solid #ddd; }}
            .main {{ padding: 22px 16px; overflow: visible; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="sidebar">
            <h1><a href="../index.html">HN Time Capsule</a></h1>
            <h2>AI stories through {target_date}</h2>
            <div class="nav">
                {f'<a href="../{prev_date}/index.html">&larr; {prev_date}</a>' if prev_date else '<span class="disabled">&larr; prev</span>'}
                <span>|</span>
                {f'<a href="../{next_date}/index.html">{next_date} &rarr;</a>' if next_date else '<span class="disabled">next &rarr;</span>'}
            </div>
"""]

    # Sidebar items
    for i, data in enumerate(articles_data):
        article = data["article"]
        score = data["score"]
        if score is not None:
            score_class = f"score-{score}"
            score_box = f'<div class="score-box {score_class}">{score}</div>'
        else:
            score_box = '<div class="score-box score-none">--</div>'

        selected = "selected" if i == 0 else ""
        html_parts.append(f"""
            <div class="article-item {selected}" id="article-{article.item_id}" onclick="selectArticle({i})">
                {score_box}
                <div class="content">
                    <div class="title">{article.rank}. {html.escape(article.title)}</div>
                    <div class="meta">{article.points} pts &middot; {article.comment_count} comments</div>
                </div>
            </div>""")

    html_parts.append("""
        </div>
        <div class="main">
            <div class="main-inner" id="main-content">
                <div class="placeholder">Select an article from the sidebar</div>
            </div>
        </div>
    </div>

    <script>
    const articles = [""")

    # JavaScript data
    for i, data in enumerate(articles_data):
        article = data["article"]
        prompt = data["prompt"]
        score = data["score"]
        evaluation_html = data["evaluation_html"]

        # Escape for JS
        title_js = json.dumps(html.escape(article.title))
        url_js = json.dumps(article.url)
        hn_url_js = json.dumps(article.hn_url)
        prompt_js = json.dumps(html.escape(prompt))
        evaluation_html_js = json.dumps(evaluation_html)

        html_parts.append(f"""
        {{
            id: "{article.item_id}",
            title: {title_js},
            url: {url_js},
            hn_url: {hn_url_js},
            points: {article.points},
            comments: {article.comment_count},
            score: {json.dumps(score)},
            prompt: {prompt_js},
            evaluation: {evaluation_html_js}
        }},""")

    html_parts.append("""
    ];

    function selectArticle(idx, updateHash = true) {
        // Update sidebar selection
        document.querySelectorAll('.article-item').forEach((el, i) => {
            el.classList.toggle('selected', i === idx);
        });

        const a = articles[idx];
        const scoreHtml = a.score !== null ?
            `<span class="score score-${a.score}">${a.score}/10</span>` : '';

        document.getElementById('main-content').innerHTML = `
            <h1>${a.title}${scoreHtml}</h1>
            <div class="article-meta">
                ${a.points} points &middot; ${a.comments} comments &middot;
                <a href="${a.url}" target="_blank">Original Article</a> &middot;
                <a href="${a.hn_url}" target="_blank">HN Discussion</a>
            </div>
            <div class="analysis">${a.evaluation}</div>
            ${a.prompt ? `<details class="prompt-section"><summary>View extraction input</summary><div class="prompt-content">${a.prompt}</div></details>` : ''}
        `;

        // Update URL hash without scrolling
        if (updateHash) {
            history.replaceState(null, '', '#article-' + a.id);
        }
    }

    function selectArticleById(id) {
        const idx = articles.findIndex(a => a.id === id);
        if (idx >= 0) {
            selectArticle(idx, false);
            // Scroll sidebar item into view
            document.getElementById('article-' + id)?.scrollIntoView({block: 'nearest'});
        }
    }

    // Handle initial load and hash changes
    function handleHash() {
        const hash = window.location.hash;
        if (hash.startsWith('#article-')) {
            const id = hash.substring(9);  // Remove '#article-'
            selectArticleById(id);
            return true;
        }
        return false;
    }

    // On load: check for hash, otherwise select first
    if (!handleHash() && articles.length > 0) {
        selectArticle(0);
    }

    // Handle hash changes (e.g., back/forward navigation)
    window.addEventListener('hashchange', handleHash);
    </script>
</body>
</html>""")

    output_file = output_dir / "index.html"
    with open(output_file, 'w', encoding="utf-8") as f:
        f.write("\n".join(html_parts))

    print(f"Rendered HTML to {output_file}")

    if update_index:
        stage_render_index()


def stage_render_index():
    """Render the main index page and re-render all day pages to update navigation."""
    output_base = get_output_dir()
    output_base.mkdir(parents=True, exist_ok=True)

    # Find all dates that have data (not just output)
    data_base = Path("data")
    all_dates = []
    if data_base.exists():
        for d in data_base.iterdir():
            if d.is_dir() and (d / "frontpage.json").exists():
                all_dates.append(d.name)
    all_dates = sorted(all_dates)

    if not all_dates:
        print("No dates to index.")
        return

    # Re-render all day pages to update prev/next navigation
    print(f"Re-rendering {len(all_dates)} day pages...")
    for d in all_dates:
        stage_render(d, update_index=False)

    html = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>HN Time Capsule</title>
    <style>
        * { box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
               max-width: 800px; margin: 0 auto; padding: 40px 20px; line-height: 1.6; }
        h1 { color: #ff6600; }
        .intro { color: #666; margin-bottom: 30px; }
        .hall-of-fame-link { display: inline-block; margin-bottom: 30px; padding: 12px 24px;
                            background: linear-gradient(135deg, #fbbf24, #f59e0b); color: white;
                            text-decoration: none; border-radius: 8px; font-weight: 600;
                            transition: transform 0.15s, box-shadow 0.15s; }
        .hall-of-fame-link:hover { box-shadow: 0 4px 12px rgba(251, 191, 36, 0.4); }
        h2 { color: #333; margin-top: 40px; margin-bottom: 20px; font-size: 1.2em; }
        .date-list { list-style: none; padding: 0; }
        .date-list li { margin-bottom: 10px; }
        .date-list a { display: block; padding: 15px 20px; background: #f5f5f5; border-radius: 6px;
                      text-decoration: none; color: #333; transition: all 0.15s; }
        .date-list a:hover { background: #ff6600; color: white; }
        .date-list .date { font-weight: 500; }
        .date-list .desc { font-size: 0.85em; color: #888; margin-top: 3px; }
        .date-list a:hover .desc { color: rgba(255,255,255,0.8); }
    </style>
</head>
<body>
    <h1>HN Time Capsule</h1>
    <p class="intro">
        An LLM revisits Hacker News stories about AI and artificial intelligence, with the benefit of hindsight.
        Explicit forecasts are compared with cited outcomes, then eligible commenters are ranked by
        uncertainty-adjusted track records. Lead time is reported separately from accuracy.
    </p>
    <h2>Browse by User</h2>
    <a href="hall-of-fame.html" class="hall-of-fame-link">Hall of Fame</a>
    <h2>Browse by Date</h2>
    <ul class="date-list">
"""

    for d in reversed(all_dates):  # Most recent first
        html += f"""        <li>
            <a href="{d}/index.html">
                <div class="date">{d}</div>
                <div class="desc">AI story search cutoff</div>
            </a>
        </li>
"""

    html += """    </ul>
</body>
</html>"""

    output_file = output_base / "index.html"
    with open(output_file, 'w', encoding="utf-8") as f:
        f.write(html)

    print(f"Rendered index to {output_file} ({len(all_dates)} dates)")

    # Also render the Hall of Fame
    stage_render_hall_of_fame()


def stage_render_hall_of_fame():
    """Render resolved forecast track records across all dated snapshots."""
    output_base = get_output_dir()
    output_base.mkdir(parents=True, exist_ok=True)
    data_base = Path("data")
    all_claims = []
    if data_base.exists():
        for date_dir in sorted(data_base.iterdir()):
            aggregate_file = date_dir / "all_claims.json"
            if not date_dir.is_dir() or not aggregate_file.exists():
                continue
            aggregate = read_json(aggregate_file)
            if aggregate.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(f"Unsupported claim schema in {aggregate_file}")
            all_claims.extend(aggregate.get("claims", []))

    unique_claims = deduplicate_claims(all_claims)
    user_stats = compute_user_stats(unique_claims)
    eligible_users = [user for user in user_stats if user["eligible"]]
    provisional_users = [user for user in user_stats if not user["eligible"]]
    standout_claims = sorted(
        (
            claim for claim in unique_claims
            if (claim.get("score") or 0) > 0 and is_attributable_author(claim.get("author"))
        ),
        key=lambda claim: (
            -claim["score"],
            -(claim.get("lead_years") or 0),
            -claim.get("confidence", 0),
            claim["claim_id"],
        ),
    )[:20]

    def claim_html(claim: dict) -> str:
        analysis_url = (
            f'{html.escape(claim["snapshot_date"], quote=True)}/index.html'
            f'#article-{html.escape(claim["article_id"], quote=True)}'
        )
        comment_url = "https://news.ycombinator.com/item?id=" + urllib.parse.quote(claim["comment_id"])
        lead_years = claim.get("lead_years")
        lead_text = f"{lead_years:.1f} years early" if lead_years is not None else "lead time unavailable"
        source_links = []
        for source in claim.get("sources", [])[:3]:
            source_links.append(
                f'<a href="{html.escape(source["url"], quote=True)}" target="_blank" rel="noopener">'
                f'{html.escape(source.get("title") or source["url"])}</a>'
            )
        sources_html = " &middot; ".join(source_links) or "No cited sources"
        return (
            '<article class="claim">'
            f'<div class="claim-title"><a href="{analysis_url}">{html.escape(claim["article_title"])}</a>'
            f'<span class="score">{claim["score"]:+.1f}</span></div>'
            f'<blockquote><a href="{comment_url}" target="_blank" rel="noopener">'
            f'{html.escape(claim["quote"])}</a></blockquote>'
            f'<p>{html.escape(claim["rationale"])}</p>'
            f'<div class="meta">{html.escape(claim["author"])} &middot; '
            f'{html.escape(claim["category"])} &middot; {lead_text} &middot; '
            f'{claim["confidence"]:.0%} confidence</div>'
            f'<div class="sources">{sources_html}</div></article>'
        )

    def user_html(user: dict, rank: int) -> str:
        username = html.escape(user["username"])
        user_url = "https://news.ycombinator.com/user?id=" + urllib.parse.quote(user["username"])
        interval = f'{user["lower_bound"]:+.2f} to {user["upper_bound"]:+.2f}'
        return (
            '<article class="user">'
            f'<div class="rank">#{rank}</div><div><h3><a href="{user_url}" target="_blank" '
            f'rel="noopener">{username}</a></h3>'
            f'<p>{user["num_forecast_units"]} independent forecast units across '
            f'{user["num_articles"]} articles and {user["num_topics"]} topics</p></div>'
            f'<div class="rating"><strong>{user["posterior_score"]:+.2f}</strong>'
            f'<span>shrunk score, -1 to +1</span><span>95% interval {interval}</span></div></article>'
        )

    page_html = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Hall of Fame - HN Time Capsule</title>
    <style>
        *{box-sizing:border-box}
        body{font-family:Georgia,'Times New Roman',serif;max-width:1040px;margin:0 auto;padding:40px 20px;line-height:1.55;color:#252525;background:#faf9f6}
        a{color:#b44b18} h1{font-size:2.2rem;margin-bottom:6px} h2{margin-top:42px;border-bottom:1px solid #d8d4cc;padding-bottom:8px}
        .intro,.method{color:#625f58;max-width:780px}.back{font-family:Verdana,sans-serif;font-size:.82rem}.empty{padding:18px;border:1px solid #d8d4cc;background:#fff}
        .user{display:grid;grid-template-columns:56px 1fr auto;gap:16px;align-items:center;padding:16px 0;border-bottom:1px solid #dedbd4}
        .user h3,.user p{margin:0}.user p,.meta,.sources{font-family:Verdana,sans-serif;font-size:.76rem;color:#706d66}.rank{font-size:1.45rem;color:#9a958b}
        .rating{text-align:right}.rating strong{display:block;font-size:1.35rem}.rating span{display:block;font-family:Verdana,sans-serif;font-size:.7rem;color:#706d66}
        .claim{background:#fff;border:1px solid #dedbd4;border-radius:6px;padding:16px;margin:12px 0}.claim-title{display:flex;gap:12px;font-weight:700}.score{margin-left:auto;color:#166534}
        blockquote{margin:12px 0;padding-left:12px;border-left:3px solid #ff6600;color:#4b4944}blockquote a{color:inherit;text-decoration:none}.sources{margin-top:8px}
        table{width:100%;border-collapse:collapse;background:#fff}th,td{text-align:left;padding:9px;border-bottom:1px solid #dedbd4}th{font-family:Verdana,sans-serif;font-size:.72rem;color:#625f58}
        @media(max-width:650px){body{padding:24px 15px}.user{grid-template-columns:38px 1fr}.rating{grid-column:2;text-align:left}table{font-size:.82rem}}
    </style>
</head>
<body>
    <div class="back"><a href="index.html">&larr; Back to dates</a></div>
    <h1>Hall of Fame</h1>
    <p class="intro">
        Resolved, falsifiable forecasts from historical Hacker News discussions. Track records are ranked
        by the lower bound of a shrinkage-adjusted 95% interval; lead time is reported separately.
    </p>
    <p class="method">
        The score ranges from -1 (every resolved forecast was false) to +1 (every resolved forecast was
        true), averaging each forecaster's outcome scores and pulling small samples toward the corpus-wide
        average (Bayesian shrinkage), so one lucky or unlucky call moves it less than a long track record
        does. Rankings use the lower bound of a 95% interval on that score, not the score itself, so a
        forecaster needs both a good average and enough resolved forecasts to rank highly.
    </p>
    <p class="method">
        Eligibility requires at least five resolved forecast units across three articles and three topics.
        Multiple claims by one person in the same article and topic count as one unit. Repeated dated
        snapshots are deduplicated by claim identity.
    </p>
"""

    page_html += "<h2>Qualified track records</h2>"
    if eligible_users:
        page_html += "".join(user_html(user, rank) for rank, user in enumerate(eligible_users, 1))
    else:
        page_html += '<p class="empty">No commenter has enough independent resolved forecasts to qualify yet.</p>'

    page_html += "<h2>Standout individual forecasts</h2>"
    if standout_claims:
        page_html += "".join(claim_html(claim) for claim in standout_claims)
    else:
        page_html += '<p class="empty">No positively resolved forecasts have been materialized yet.</p>'

    page_html += "<h2>Provisional track records</h2>"
    if provisional_users:
        page_html += "<table><thead><tr><th>User</th><th>Score (-1 to +1)</th><th>95% interval</th><th>Units</th><th>Articles</th><th>Topics</th></tr></thead><tbody>"
        for user in provisional_users:
            username = html.escape(user["username"])
            user_url = "https://news.ycombinator.com/user?id=" + urllib.parse.quote(user["username"])
            page_html += (
                f'<tr><td><a href="{user_url}" target="_blank" rel="noopener">{username}</a></td>'
                f'<td>{user["posterior_score"]:+.2f}</td>'
                f'<td>{user["lower_bound"]:+.2f} to {user["upper_bound"]:+.2f}</td>'
                f'<td>{user["num_forecast_units"]}</td><td>{user["num_articles"]}</td>'
                f'<td>{user["num_topics"]}</td></tr>'
            )
        page_html += "</tbody></table>"
    else:
        page_html += '<p class="empty">No resolved commenter track records are available yet.</p>'

    page_html += """</body>
</html>"""

    output_file = output_base / "hall-of-fame.html"
    with open(output_file, 'w', encoding="utf-8") as f:
        f.write(page_html)

    print(
        f"Rendered Hall of Fame to {output_file} "
        f"({len(eligible_users)} qualified, {len(provisional_users)} provisional users)"
    )


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def stage_cost(target_date: str) -> dict:
    """Write and print cumulative metered API usage and disclosures for a dataset."""
    data_dir = get_data_dir(target_date)
    summary = summarize_api_usage(
        data_dir / "api_usage.jsonl", data_dir / "unmetered_api_usage.json"
    )
    write_json(data_dir / "cost.json", summary)
    totals = summary["totals"]
    print(
        f"Metered API cost: ${totals['estimated_cost_usd']:.6f} across "
        f"{totals['responses']} responses and {totals['web_search_calls']} web searches"
    )
    for stage, values in sorted(summary["stages"].items()):
        print(
            f"  {stage}: {values['responses']} responses, "
            f"${values['estimated_cost_usd']:.6f}"
        )
    if totals["unpriced_responses"]:
        print(f"  Warning: {totals['unpriced_responses']} responses use unknown pricing")
    if summary.get("unmetered"):
        unmetered = summary["unmetered"]
        print(
            f"  Unmetered historical use: {unmetered['responses']} responses "
            f"excluded from cost ({unmetered['scope']})"
        )
    return summary


def format_duration(elapsed_seconds: float) -> str:
    """Format wall-clock seconds for compact terminal reporting."""
    total_seconds = max(0, round(elapsed_seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def stage_run_report(target_date: str, elapsed_seconds: float) -> dict:
    """Print high-signal coverage, cost, and leaderboard results after a full run."""
    data_dir = get_data_dir(target_date)
    aggregate = read_json(data_dir / "all_claims.json")
    claims = aggregate.get("claims", [])
    insights = aggregate.get("insights", [])
    resolved_claims = [claim for claim in claims if claim.get("score") is not None]
    already_decided_claims = [
        claim for claim in claims if claim.get("research_status") == "already_decided"
    ]
    not_researched_claims = [
        claim for claim in claims if claim.get("research_status") == "not_researched"
    ]
    eligible_forecasts = (
        len(claims) - len(already_decided_claims) - len(not_researched_claims)
    )
    sufficient_claims = [
        claim for claim in claims if claim.get("research_status") == "sufficient"
    ]
    adjudicated_claims = [
        claim for claim in claims if claim.get("decision_source") == "adjudication"
    ]
    source_urls = {
        source.get("url")
        for claim in claims
        for source in claim.get("sources", [])
        if source.get("url")
    }
    article_dirs = [
        article_dir
        for article_dir in data_dir.iterdir()
        if article_dir.is_dir() and (article_dir / "meta.json").exists()
    ]
    story_count = len(article_dirs)
    readable_articles = sum(
        (article_dir / "article.txt").exists()
        and bool((article_dir / "article.txt").read_text(encoding="utf-8").strip())
        for article_dir in article_dirs
    )
    unreadable_articles = story_count - readable_articles
    comment_only_stories = sum(
        not (
            (article_dir / "article.txt").exists()
            and (article_dir / "article.txt").read_text(encoding="utf-8").strip()
        )
        and (article_dir / "comments.json").exists()
        and bool(read_json(article_dir / "comments.json"))
        for article_dir in article_dirs
    )
    user_stats = compute_user_stats(claims)
    eligible_users = [user for user in user_stats if user["eligible"]]
    provisional_users = [user for user in user_stats if not user["eligible"]]
    usage = summarize_api_usage(
        data_dir / "api_usage.jsonl", data_dir / "unmetered_api_usage.json"
    )
    write_json(data_dir / "cost.json", usage)
    totals = usage["totals"]
    resolution_rate = len(resolved_claims) / eligible_forecasts if eligible_forecasts else 0.0

    print("\n=== Run report ===")
    print(f"Wall-clock time: {format_duration(elapsed_seconds)}")
    print(f"Estimated API cost: ${totals['estimated_cost_usd']:.6f}")
    print(
        f"API usage: {totals['responses']} responses, {totals['web_search_calls']} web searches, "
        f"{totals['input_tokens']:,} input tokens, {totals['output_tokens']:,} output tokens "
        f"({totals['cached_tokens']:,} cached)"
    )
    print(
        f"Coverage: {story_count} stories, {len(claims)} forecasts, "
        f"{len(resolved_claims)} resolved ({resolution_rate:.1%} of eligible), "
        f"{len(already_decided_claims)} already-decided excluded, {len(insights)} "
        f"insight{'s' if len(insights) != 1 else ''}"
    )
    if not_researched_claims:
        print(
            f"Research scope: {len(not_researched_claims)} forecasts intentionally not researched; "
            f"{eligible_forecasts} researched and eligible for resolution"
        )
    print(
        f"Source access: {readable_articles} readable article bodies, "
        f"{unreadable_articles} unavailable ({comment_only_stories} evaluated from HN comments)"
    )
    print(
        f"Evidence: {len(sufficient_claims)} sufficient dossiers, {len(source_urls)} unique citations, "
        f"{len(adjudicated_claims)} adjudications"
    )
    print(
        f"Forecasters: {len(user_stats)} with resolved records, "
        f"{len(eligible_users)} leaderboard-eligible"
    )
    print(
        "\nLeaderboard (qualified) -- score: -1 (all resolved forecasts false) to "
        "+1 (all true), shrunk toward the corpus average by sample size; "
        "[low, high] is the 95% interval used to rank"
    )
    if eligible_users:
        for rank, user in enumerate(eligible_users[:10], start=1):
            print(
                f"  {rank:>2}. {user['username']}: {user['posterior_score']:+.3f} "
                f"[{user['lower_bound']:+.3f}, {user['upper_bound']:+.3f}], "
                f"{user['num_forecast_units']} units / {user['num_articles']} stories"
            )
    else:
        print("  No forecaster meets the qualification thresholds.")
        if provisional_users:
            print("Provisional leaders")
            for rank, user in enumerate(provisional_users[:5], start=1):
                print(
                    f"  {rank:>2}. {user['username']}: {user['posterior_score']:+.3f}, "
                    f"{user['num_forecast_units']} units / {user['num_articles']} stories"
                )
    if totals["unpriced_responses"]:
        print(f"Warning: {totals['unpriced_responses']} API responses could not be priced.")
    if usage.get("unmetered"):
        print(f"Warning: {usage['unmetered']['responses']} historical responses were unmetered.")
    print(f"Reports: {get_output_dir(target_date) / 'index.html'} and output/hall-of-fame.html")
    result = {
        "elapsed_seconds": elapsed_seconds,
        "stories": story_count,
        "readable_articles": readable_articles,
        "unreadable_articles": unreadable_articles,
        "comment_only_stories": comment_only_stories,
        "forecasts": len(claims),
        "resolved": len(resolved_claims),
        "already_decided": len(already_decided_claims),
        "not_researched": len(not_researched_claims),
        "eligible_forecasters": len(eligible_users),
        "usage": usage,
    }
    write_json(data_dir / "run_report.json", result)
    return result


def comparison_snapshot(data_dir: Path) -> dict:
    """Collect model-quality and operational metrics from a completed run."""
    aggregate = read_json(data_dir / "all_claims.json")
    claims = aggregate.get("claims", [])
    insights = aggregate.get("insights", [])
    article_dirs = [
        path for path in data_dir.iterdir()
        if path.is_dir() and (path / "meta.json").exists()
    ]
    extracted_claims = []
    extraction_warning_count = 0
    evidence_warning_count = 0
    for article_dir in article_dirs:
        extraction_file = article_dir / "extraction.json"
        if extraction_file.exists():
            extraction = read_json(extraction_file)
            extracted_claims.extend(extraction.get("claims", []))
            extraction_warning_count += len(extraction.get("warnings", []))
        evidence_file = article_dir / "evidence.json"
        if evidence_file.exists():
            evidence_warning_count += len(read_json(evidence_file).get("warnings", []))
    resolved = [claim for claim in claims if claim.get("score") is not None]
    sufficient = [claim for claim in claims if claim.get("research_status") == "sufficient"]
    already_decided = [
        claim for claim in claims if claim.get("research_status") == "already_decided"
    ]
    not_researched = [
        claim for claim in claims if claim.get("research_status") == "not_researched"
    ]
    adjudicated = [claim for claim in claims if claim.get("decision_source") == "adjudication"]
    citations = [
        source.get("url")
        for claim in claims
        for source in claim.get("sources", [])
        if source.get("url")
    ]
    stats = compute_user_stats(claims)
    usage = summarize_api_usage(data_dir / "api_usage.jsonl")
    run_report_file = data_dir / "run_report.json"
    run_report = read_json(run_report_file) if run_report_file.exists() else {}
    return {
        "stories": len(article_dirs),
        "claims": len(claims),
        "claim_ids": {claim["claim_id"] for claim in claims},
        "insights": len(insights),
        "resolved": len(resolved),
        "sufficient": len(sufficient),
        "already_decided": len(already_decided),
        "not_researched": len(not_researched),
        "citations": len(citations),
        "unique_citations": len(set(citations)),
        "adjudicated": len(adjudicated),
        "extraction_warnings": extraction_warning_count,
        "evidence_warnings": evidence_warning_count,
        "claims_by_id": {claim["claim_id"]: claim for claim in claims},
        "leaderboard": stats,
        "cost_usd": usage["totals"]["estimated_cost_usd"],
        "web_searches": usage["totals"]["web_search_calls"],
        "api_responses": usage["totals"]["responses"],
        "elapsed_seconds": run_report.get("elapsed_seconds"),
    }


def stage_compare(target_date: str) -> dict:
    """Compare a named run with the baseline without treating agreement as truth."""
    baseline_dir = Path("data") / target_date
    candidate_dir = get_data_dir(target_date)
    if candidate_dir == baseline_dir:
        raise ValueError("Comparison requires a named run")
    baseline = comparison_snapshot(baseline_dir)
    candidate = comparison_snapshot(candidate_dir)
    manifest_file = candidate_dir / "comparison_input_manifest.json"
    manifest = read_json(manifest_file)
    input_mismatches = []
    for article_id, expected_hashes in manifest["input_hashes"].items():
        for filename, expected_hash in expected_hashes.items():
            candidate_file = candidate_dir / article_id / filename
            actual_hash = hashlib.sha256(candidate_file.read_bytes()).hexdigest()
            if actual_hash != expected_hash:
                input_mismatches.append(f"{article_id}/{filename}")

    shared_ids = baseline["claim_ids"] & candidate["claim_ids"]
    union_ids = baseline["claim_ids"] | candidate["claim_ids"]
    shared_resolved = []
    shared_evidence_status = []
    for claim_id in shared_ids:
        baseline_claim = baseline["claims_by_id"][claim_id]
        candidate_claim = candidate["claims_by_id"][claim_id]
        shared_evidence_status.append(
            baseline_claim.get("research_status") == candidate_claim.get("research_status")
        )
        if baseline_claim.get("score") is not None and candidate_claim.get("score") is not None:
            shared_resolved.append((baseline_claim, candidate_claim))

    baseline_eligible = [item for item in baseline["leaderboard"] if item["eligible"]]
    candidate_eligible = [item for item in candidate["leaderboard"] if item["eligible"]]
    baseline_top = [item["username"] for item in baseline_eligible[:10]]
    candidate_top = [item["username"] for item in candidate_eligible[:10]]
    outcome_agreement = sum(
        left["outcome"] == right["outcome"] for left, right in shared_resolved
    ) / len(shared_resolved) if shared_resolved else None
    mean_score_delta = sum(
        abs(left["score"] - right["score"]) for left, right in shared_resolved
    ) / len(shared_resolved) if shared_resolved else None

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "baseline": str(baseline_dir),
        "candidate": str(candidate_dir),
        "methodology_note": (
            "Agreement measures stability, not truth. Evidence sufficiency and citation counts "
            "measure validated coverage, not factual correctness."
        ),
        "inputs": {
            "identical": not input_mismatches,
            "stories": len(manifest["story_ids"]),
            "mismatches": input_mismatches,
        },
        "baseline_metrics": {key: value for key, value in baseline.items()
                             if key not in {"claim_ids", "claims_by_id", "leaderboard"}},
        "candidate_metrics": {key: value for key, value in candidate.items()
                              if key not in {"claim_ids", "claims_by_id", "leaderboard"}},
        "paired_metrics": {
            "shared_claims": len(shared_ids),
            "claim_jaccard": len(shared_ids) / len(union_ids) if union_ids else 1.0,
            "shared_resolved_claims": len(shared_resolved),
            "outcome_agreement": outcome_agreement,
            "mean_absolute_score_delta": mean_score_delta,
            "evidence_status_agreement": (
                sum(shared_evidence_status) / len(shared_evidence_status)
                if shared_evidence_status else None
            ),
            "top_10_leader_overlap": len(set(baseline_top) & set(candidate_top)),
            "baseline_top_10": baseline_top,
            "candidate_top_10": candidate_top,
        },
    }
    output_file = get_output_dir() / "comparison.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_file, report)
    print("\n=== Baseline comparison ===")
    print(f"Identical source inputs: {report['inputs']['identical']}")
    print(
        f"Forecasts: baseline={baseline['claims']}, candidate={candidate['claims']}, "
        f"shared={len(shared_ids)} ({report['paired_metrics']['claim_jaccard']:.1%} Jaccard)"
    )
    if outcome_agreement is not None:
        print(f"Shared resolved outcome agreement: {outcome_agreement:.1%}")
    print(
        f"Evidence sufficient: baseline={baseline['sufficient']}, "
        f"candidate={candidate['sufficient']}"
    )
    print(f"Comparison report: {output_file}")
    return report

def main():
    import argparse

    parser = argparse.ArgumentParser(description="HN Time Capsule Pipeline")
    parser.add_argument(
        "stage",
        choices=[
            "fetch", "prompt", "extract", "research", "judge", "analyze",
            "parse", "render", "render-index", "cost", "compare", "all", "clean",
        ],
        help="Pipeline stage to run (analyze runs extract, research, and judge)",
    )
    parser.add_argument("--date", default=SEARCH_END_DATE.isoformat(),
                        help="Inclusive AI story search end date from 2015-02-14 through 2020-02-14")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of articles (for testing)")
    parser.add_argument("--model", default="gpt-5.6-luna", help="OpenAI model for analysis")
    parser.add_argument(
        "--run-name",
        help="Store data and reports under runs/<name> instead of the baseline roots",
    )
    parser.add_argument(
        "--stop-after-cost", type=float,
        help="Stop new API calls once recorded spend reaches this USD amount; in-flight calls may finish",
    )
    parser.add_argument(
        "--analysis-workers", type=int, default=40,
        help="Number of parallel workers for analysis (default: 40)",
    )
    parser.add_argument(
        "--fetch-workers", type=int, default=40,
        help="Number of parallel workers for HN discovery and source fetching (default: 40)",
    )
    parser.add_argument("--graders", type=int, default=2, help="Independent graders per forecast (minimum: 2)")
    parser.add_argument("--adjudicator-model", help="Model used to adjudicate grader disagreements")
    parser.add_argument("--as-of", default=date.today().isoformat(),
                        help="Evidence cutoff date recorded in evaluation artifacts (YYYY-MM-DD)")
    parser.add_argument(
        "--leaderboard-research-only",
        action="store_true",
        help=(
            "Research only claims by authors who could structurally meet the leaderboard "
            "thresholds; preserve all other claims as unresearched and unscored"
        ),
    )
    parser.add_argument(
        "--no-search", "-no-search",
        action="store_true",
        help="Research from model knowledge without web search or citations",
    )
    parser.add_argument(
        "--no-search-model", "-no-search-model",
        default=DEFAULT_NO_SEARCH_MODEL,
        help=(
            "Model used only for --no-search research "
            f"(default: {DEFAULT_NO_SEARCH_MODEL}; reasoning effort: none)"
        ),
    )
    parser.add_argument("--clean-stage",
                        choices=["fetch", "prompt", "extract", "research", "judge", "analyze", "parse"],
                        help="For clean: only clean this stage and downstream (default: all)")
    parser.add_argument("--article", help="For clean: only clean specific article by item_id")

    args = parser.parse_args()

    global STOP_AFTER_COST_USD
    STOP_AFTER_COST_USD = args.stop_after_cost

    try:
        configure_run_paths(args.run_name)
    except ValueError as exc:
        parser.error(str(exc))

    target_date = args.date
    try:
        parsed_target_date = date.fromisoformat(target_date)
        evaluation_date = date.fromisoformat(args.as_of)
    except ValueError as exc:
        parser.error(f"dates must use YYYY-MM-DD: {exc}")
    if not SEARCH_START_DATE <= parsed_target_date <= SEARCH_END_DATE:
        parser.error(
            f"--date must be between {SEARCH_START_DATE.isoformat()} and "
            f"{SEARCH_END_DATE.isoformat()}"
        )
    if evaluation_date < parsed_target_date:
        parser.error("--as-of cannot be earlier than --date")
    if evaluation_date > date.today():
        parser.error("--as-of cannot be in the future")
    if args.analysis_workers < 1:
        parser.error("--analysis-workers must be at least 1")
    if args.fetch_workers < 1:
        parser.error("--fetch-workers must be at least 1")
    if args.graders < 2:
        parser.error("--graders must be at least 2")
    if args.stop_after_cost is not None and args.stop_after_cost <= 0:
        parser.error("--stop-after-cost must be greater than zero")
    if not args.no_search_model.strip():
        parser.error("--no-search-model cannot be empty")

    if args.run_name and args.stage in {"all", "fetch"}:
        seed_named_run_from_baseline(target_date, args.limit)

    print(f"Target date: {target_date}\n")

    if args.stage == "clean":
        stage_clean(target_date, args.clean_stage, args.article)
    elif args.stage == "cost":
        stage_cost(target_date)
    elif args.stage == "render-index":
        stage_render_index()
    elif args.stage == "compare":
        stage_compare(target_date)
    elif args.stage == "fetch":
        stage_fetch(target_date, args.limit, args.fetch_workers)
    elif args.stage == "prompt":
        stage_prompt(target_date, args.analysis_workers)
    elif args.stage == "extract":
        stage_extract(target_date, args.model, args.analysis_workers)
    elif args.stage == "research":
        stage_research(
            target_date, args.model, args.analysis_workers, evaluation_date,
            args.leaderboard_research_only, args.no_search, args.no_search_model,
        )
    elif args.stage == "judge":
        stage_judge(
            target_date, args.model, args.analysis_workers, args.graders,
            args.adjudicator_model, evaluation_date,
        )
    elif args.stage == "analyze":
        stage_analyze(
            target_date, args.model, args.analysis_workers, args.graders,
            args.adjudicator_model, evaluation_date, args.leaderboard_research_only,
            args.no_search, args.no_search_model,
        )
    elif args.stage == "parse":
        stage_parse(target_date)
    elif args.stage == "render":
        stage_render(target_date)
    elif args.stage == "all":
        started_at = time.perf_counter()
        stage_fetch(target_date, args.limit, args.fetch_workers)
        stage_prompt(target_date, args.analysis_workers)
        stage_analyze(
            target_date, args.model, args.analysis_workers, args.graders,
            args.adjudicator_model, evaluation_date, args.leaderboard_research_only,
            args.no_search, args.no_search_model,
        )
        stage_parse(target_date)
        stage_render(target_date)
        stage_run_report(target_date, time.perf_counter() - started_at)
        if args.run_name:
            stage_compare(target_date)


if __name__ == "__main__":
    main()
