import io
import json
import os
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pipeline


@contextmanager
def working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def sample_article(item_id: str = "story-1") -> pipeline.Article:
    return pipeline.Article(
        rank=1,
        title="A historical AI forecast",
        url="https://example.com/article",
        hn_url=f"https://news.ycombinator.com/item?id={item_id}",
        points=500,
        author="submitter",
        comment_count=2,
        item_id=item_id,
        published_at="2018-01-01T00:00:00Z",
        topic="capabilities",
    )


def sample_comments() -> list[pipeline.Comment]:
    return [
        pipeline.Comment(
            id="comment-1",
            author="forecaster",
            text="Within five years, systems will pass this benchmark.",
            created_at="2018-01-02T00:00:00Z",
        )
    ]


def extraction_payload(comment_id: str = "comment-1", claim: str | None = None) -> dict:
    return {
        "summary": "A benchmark discussion.",
        "interestingness": 8,
        "claims": [{
            "comment_id": comment_id,
            "span_ids": ["s1"],
            "claim": claim or "AI systems will pass the benchmark by 2023.",
            "category": "capabilities",
            "horizon": "2023",
        }],
        "insights": [],
    }


def validated_claim() -> dict:
    result = pipeline.validate_extraction(
        extraction_payload(), sample_comments(), sample_article()
    )
    return result["claims"][0]


def evidence_payload(claim_id: str) -> dict:
    return {
        "claims": [{
            "claim_id": claim_id,
            "research_status": "sufficient",
            "outcome_summary": "Two independent reports document the result.",
            "decidable_at": "2023-06-02",
            "resolution_date": "2023-06-01",
            "sources": [
                {
                    "url": "https://one.example/report",
                    "title": "First report",
                    "published_at": "2023-06-01",
                    "excerpt": "The benchmark was passed.",
                },
                {
                    "url": "https://two.example/study",
                    "title": "Independent study",
                    "published_at": "2023-06-02",
                    "excerpt": "The result was reproduced.",
                },
            ],
        }]
    }


def consulted_sources() -> list[dict]:
    return [
        {"url": "https://one.example/report#results", "title": "First report"},
        {"url": "https://two.example/study", "title": "Independent study"},
    ]


def ranking_claim(index: int, article_id: str, category: str, score: float = 1.0) -> dict:
    return {
        "claim_id": f"comment-{index}:claim-{index}",
        "comment_id": f"comment-{index}",
        "author": "forecaster",
        "comment_created_at": "2018-01-01T00:00:00Z",
        "quote": f"Forecast quote {index}",
        "claim": f"Forecast {index}",
        "category": category,
        "horizon": "2025",
        "outcome": "true" if score > 0 else "false",
        "score": score,
        "confidence": 0.9,
        "resolution_date": "2025-01-01",
        "lead_years": 7.0,
        "rationale": "The cited outcome matches the forecast.",
        "decision_source": "agreement",
        "research_status": "sufficient",
        "outcome_summary": "The forecast resolved.",
        "sources": [{
            "url": "https://one.example/report",
            "title": "Outcome report",
            "published_at": "2025-01-01",
            "excerpt": "Resolved.",
        }],
        "article_id": article_id,
        "article_title": f"Article {article_id}",
        "hn_url": f"https://news.ycombinator.com/item?id={article_id}",
        "snapshot_date": "2020-02-14",
        "evaluation_as_of": "2026-01-01",
    }


class ExtractionTests(unittest.TestCase):
    def test_prompt_hides_identity_and_engagement(self):
        prompt = pipeline.generate_prompt(
            sample_article(), "Article text", None, sample_comments()
        )
        self.assertIn("comment_id=comment-1", prompt)
        self.assertIn("span_id=s1", prompt)
        self.assertNotIn("forecaster", prompt)
        self.assertNotIn("submitter", prompt)
        self.assertNotIn("500", prompt)

    def test_extraction_reconstructs_quote_from_ordered_source_spans(self):
        comments = sample_comments()
        comments[0].text = (
            "Context first. An irrelevant aside. "
            "Within five years, systems will pass this benchmark."
        )
        payload = extraction_payload()
        payload["claims"][0]["span_ids"] = ["s1", "s3"]

        result = pipeline.validate_extraction(payload, comments, sample_article())

        self.assertEqual(
            result["claims"][0]["quote"],
            "Context first. [...] Within five years, systems will pass this benchmark.",
        )

    def test_extraction_joins_real_identity_and_uses_source_stable_id(self):
        first = pipeline.validate_extraction(
            extraction_payload(claim="The benchmark will be passed by 2023."),
            sample_comments(),
            sample_article(),
        )
        second = pipeline.validate_extraction(
            extraction_payload(claim="Systems will clear the benchmark before 2024."),
            sample_comments(),
            sample_article(),
        )
        self.assertEqual(first["claims"][0]["author"], "forecaster")
        self.assertEqual(first["claims"][0]["claim_id"], second["claims"][0]["claim_id"])

    def test_extraction_rejects_unknown_comment(self):
        with self.assertRaisesRegex(ValueError, "Unknown comment_id"):
            pipeline.validate_extraction(
                extraction_payload(comment_id="invented"),
                sample_comments(),
                sample_article(),
            )

    def test_extraction_rejects_reused_source_quote(self):
        payload = extraction_payload()
        payload["claims"].append({**payload["claims"][0], "claim": "A second paraphrase."})
        with self.assertRaisesRegex(ValueError, "Duplicate extracted claim"):
            pipeline.validate_extraction(payload, sample_comments(), sample_article())

    def test_extraction_repair_prompt_preserves_error_and_rejected_payload(self):
        payload = extraction_payload()
        repair = pipeline.build_extraction_repair_prompt(
            "original prompt", payload, ValueError("valid span_ids are ['s1']")
        )

        self.assertIn("original prompt", repair)
        self.assertIn("valid span_ids are ['s1']", repair)
        self.assertIn('"comment_id": "comment-1"', repair)
        self.assertIn("Return the complete extraction again", repair)

    def test_extraction_fallback_skips_only_invalid_insights(self):
        payload = extraction_payload()
        payload["insights"] = [{
            "comment_id": "comment-1",
            "span_ids": ["s999"],
            "insight": "Malformed unscored observation.",
            "kind": "other",
        }]

        result = pipeline.validate_extraction(
            payload, sample_comments(), sample_article(), allow_invalid_insights=True
        )

        self.assertEqual(len(result["claims"]), 1)
        self.assertEqual(result["insights"], [])
        self.assertIn("Skipped invalid insight", result["warnings"][0])

    def test_extraction_fallback_skips_only_invalid_claims(self):
        payload = extraction_payload()
        payload["claims"].append({
            **payload["claims"][0],
            "comment_id": "invented",
            "claim": "An unverifiable forecast.",
        })

        result = pipeline.validate_extraction(
            payload, sample_comments(), sample_article(), allow_invalid_claims=True
        )

        self.assertEqual(len(result["claims"]), 1)
        self.assertIn("Skipped invalid claim", result["warnings"][0])


class EvidenceAndJudgmentTests(unittest.TestCase):
    def test_article_jobs_can_retain_partial_results(self):
        jobs = [
            (Path("one"), sample_article("one")),
            (Path("two"), sample_article("two")),
        ]

        def worker(job):
            if job[1].item_id == "two":
                raise ValueError("provider failure")
            return "complete"

        output = io.StringIO()
        with redirect_stdout(output):
            pipeline.run_article_jobs(
                jobs, worker, 1, "Extraction", allow_partial=True
            )

        self.assertIn("1 succeeded, 1 failed", output.getvalue())
        self.assertEqual(output.getvalue().count("item_elapsed="), 2)

    def test_mimo_uses_openrouter_adapter(self):
        model = "xiaomi/mimo-v2.5"

        self.assertTrue(pipeline.is_openrouter_model(model))
        self.assertIsNone(pipeline.create_api_client(model))
        self.assertEqual(
            pipeline.model_runtime_metadata(model),
            {"provider": "openrouter", "web_search_engine": "exa"},
        )

    def test_evidence_recovery_fills_omitted_claim_as_insufficient(self):
        claims = [validated_claim(), {**validated_claim(), "claim_id": "comment-2:missing"}]
        payload = evidence_payload(claims[0]["claim_id"])

        result = pipeline.validate_evidence(
            payload, claims, date(2026, 1, 1), consulted_sources(), fill_missing=True
        )

        missing = next(item for item in result["claims"] if item["claim_id"] == "comment-2:missing")
        self.assertEqual(missing["research_status"], "insufficient")
        self.assertEqual(missing["sources"], [])
        self.assertIn("Filled omitted evidence claim", result["warnings"][0])

    def test_evidence_recovery_discards_duplicate_before_filling_omission(self):
        claims = [validated_claim(), {**validated_claim(), "claim_id": "comment-2:missing"}]
        payload = evidence_payload(claims[0]["claim_id"])
        payload["claims"].append({**payload["claims"][0]})

        result = pipeline.validate_evidence(
            payload, claims, date(2026, 1, 1), consulted_sources(), fill_missing=True
        )

        self.assertEqual(
            [item["claim_id"] for item in result["claims"]],
            [claims[0]["claim_id"], "comment-2:missing"],
        )
        self.assertTrue(any("Discarded duplicate evidence claim" in warning
                            for warning in result["warnings"]))
        self.assertTrue(any("Filled omitted evidence claim" in warning
                            for warning in result["warnings"]))

    def test_closed_book_evidence_can_be_sufficient_without_sources(self):
        claim = validated_claim()
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["sources"] = []

        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), [], require_sources=False
        )

        self.assertEqual(result["claims"][0]["research_status"], "sufficient")
        self.assertEqual(result["claims"][0]["sources"], [])

    def test_structured_response_supports_no_reasoning_without_tools(self):
        class FakeResponse:
            status = "completed"
            id = "response-closed-book"
            model = "gpt-5.6-sol"
            output = []
            output_text = '{"claims":[]}'

            def model_dump(self, warnings=False):
                return {
                    "id": self.id,
                    "status": self.status,
                    "model": self.model,
                    "service_tier": "default",
                    "usage": {},
                    "output": [],
                }

        class FakeResponses:
            def __init__(self):
                self.request = None

            def create(self, **request):
                self.request = request
                return FakeResponse()

        class FakeClient:
            def __init__(self):
                self.responses = FakeResponses()

        client = FakeClient()
        pipeline.run_structured_response(
            client, "gpt-5.6-sol", "closed book", pipeline.EVIDENCE_SCHEMA,
            "forecast_evidence", reasoning_effort="none",
        )

        self.assertEqual(client.responses.request["reasoning"], {"effort": "none"})
        self.assertNotIn("tools", client.responses.request)

    def test_api_usage_cost_includes_cache_writes_and_web_searches(self):
        record = pipeline.api_usage_record({
            "id": "response-1",
            "model": "gpt-5.6-luna",
            "service_tier": "default",
            "usage": {
                "input_tokens": 1000,
                "input_tokens_details": {
                    "cached_tokens": 100,
                    "cache_write_tokens": 200,
                },
                "output_tokens": 300,
                "output_tokens_details": {"reasoning_tokens": 50},
            },
            "output": [
                {"type": "web_search_call"},
                {"type": "web_search_call"},
                {"type": "message"},
            ],
        }, {"stage": "research", "article_id": "story-1"})

        self.assertEqual(record["uncached_input_tokens"], 700)
        self.assertEqual(record["web_search_calls"], 2)
        self.assertAlmostEqual(record["estimated_cost_usd"], 0.020552)

    def test_api_budget_is_a_soft_recorded_spend_limit(self):
        record = {
            "stage": "research",
            "input_tokens": 0,
            "cached_tokens": 0,
            "cache_write_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "web_search_calls": 0,
            "estimated_cost_usd": 0.6,
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            ledger = Path(temporary_directory) / "api_usage.jsonl"
            with patch("pipeline.STOP_AFTER_COST_USD", 1.0):
                pipeline.enforce_api_budget(ledger)
                pipeline.append_api_usage(ledger, record)
                pipeline.enforce_api_budget(ledger)
                pipeline.append_api_usage(ledger, record)
                with self.assertRaisesRegex(RuntimeError, "recorded=\$1.200000"):
                    pipeline.enforce_api_budget(ledger)

    def test_openrouter_usage_uses_reported_cost_and_server_search_count(self):
        record = pipeline.api_usage_record({
            "id": "generation-1",
            "model": "deepseek/deepseek-v4-pro",
            "usage": {
                "input_tokens": 1200,
                "output_tokens": 300,
                "cost": 0.012345,
                "server_tool_use_details": {"web_search_requests": 4},
            },
            "output": [],
        }, {"provider": "openrouter"})

        self.assertEqual(record["web_search_calls"], 4)
        self.assertEqual(record["estimated_cost_usd"], 0.012345)

    def test_openrouter_response_parses_text_and_all_consulted_sources(self):
        raw_response = {
            "output": [
                {
                    "type": "openrouter:web_search",
                    "action": {"sources": [{"url": "https://one.example/a"}]},
                },
                {
                    "type": "message",
                    "content": [{
                        "type": "output_text",
                        "text": '{"value":7}',
                        "annotations": [{
                            "type": "url_citation",
                            "url": "https://two.example/b",
                            "title": "Second source",
                        }],
                    }],
                },
            ],
        }

        self.assertEqual(pipeline.raw_response_output_text(raw_response), '{"value":7}')
        self.assertEqual(
            {source["url"] for source in pipeline.raw_response_consulted_sources(raw_response)},
            {"https://one.example/a", "https://two.example/b"},
        )

    def test_openrouter_formats_malformed_non_web_output(self):
        malformed = {
            "id": "generation-malformed",
            "status": "completed",
            "model": "deepseek/deepseek-v4-pro",
            "usage": {"cost": 0.02},
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "```json\n{value: 7}\n```"}],
            }],
        }
        formatted = {
            "id": "generation-formatted",
            "status": "completed",
            "model": "deepseek/deepseek-v4-pro",
            "usage": {"cost": 0.01},
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": '{"value":7}'}],
            }],
        }
        schema = {
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
            "additionalProperties": False,
        }

        with tempfile.TemporaryDirectory() as temporary_dir:
            usage_log = Path(temporary_dir) / "api_usage.jsonl"
            with patch.object(
                pipeline, "post_openrouter_response", side_effect=[malformed, formatted]
            ) as post_response:
                payload, metadata = pipeline.run_openrouter_structured_response(
                    "deepseek/deepseek-v4-pro", "extract", schema, "sample",
                    False, usage_log, {"stage": "extract", "article_id": "story-1"},
                )
            records = pipeline.load_api_usage_records(usage_log)
            cached = json.loads(Path(records[0]["response_cache"]).read_text())

        self.assertEqual(payload, {"value": 7})
        self.assertEqual(len(records), 2)
        self.assertEqual(records[1]["stage"], "extract_format")
        self.assertEqual(metadata["formatter"]["response_id"], "generation-formatted")
        self.assertEqual(cached["normalized_output_text"], '{"value":7}')
        self.assertFalse(post_response.call_args_list[0].args[0]["stream"])
        self.assertFalse(post_response.call_args_list[1].args[0]["stream"])

    def test_openrouter_ledgers_and_rejects_incomplete_response(self):
        incomplete = {
            "id": "generation-incomplete",
            "status": "incomplete",
            "model": "deepseek/deepseek-v4-pro",
            "usage": {"cost": 0.03},
            "output": [],
        }

        with tempfile.TemporaryDirectory() as temporary_dir:
            usage_log = Path(temporary_dir) / "api_usage.jsonl"
            with patch.object(pipeline, "post_openrouter_response", return_value=incomplete):
                with self.assertRaisesRegex(RuntimeError, "Incomplete OpenRouter response"):
                    pipeline.run_openrouter_structured_response(
                        "deepseek/deepseek-v4-pro", "extract", {}, "sample",
                        False, usage_log, {"stage": "extract", "article_id": "story-1"},
                    )
            record = pipeline.load_api_usage_records(usage_log)[0]
            self.assertEqual(record["estimated_cost_usd"], 0.03)
            with self.assertRaisesRegex(RuntimeError, "Stored OpenRouter response is not complete"):
                pipeline.retrieve_structured_response(
                    None, record, "deepseek/deepseek-v4-pro", include_web_sources=False
                )

    def test_cost_summary_includes_unmetered_disclosure(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            disclosure = {
                "responses": 9,
                "estimated_cost_usd": None,
                "scope": "pre-meter trial",
            }
            (root / "unmetered.json").write_text(json.dumps(disclosure))

            result = pipeline.summarize_api_usage(
                root / "usage.jsonl", root / "unmetered.json"
            )

        self.assertEqual(result["unmetered"], disclosure)

    def test_judgment_prompt_excludes_identity_and_api_metadata(self):
        claim = validated_claim()
        evidence = pipeline.validate_evidence(
            evidence_payload(claim["claim_id"]),
            [claim],
            date(2026, 1, 1),
            consulted_sources(),
        )
        evidence["_meta"] = {"response_id": "must-not-reach-the-grader"}
        prompt = pipeline.build_judgment_prompt(
            sample_article(), [claim], evidence, date(2026, 1, 1)
        )
        self.assertNotIn("forecaster", prompt)
        self.assertNotIn("must-not-reach-the-grader", prompt)
        self.assertIn("Two independent reports", prompt)

    def test_evidence_requires_consulted_independent_dated_sources(self):
        claim = validated_claim()
        sources = consulted_sources()
        sources[1]["url"] = "http://www.two.example/study/"
        result = pipeline.validate_evidence(
            evidence_payload(claim["claim_id"]),
            [claim],
            date(2026, 1, 1),
            sources,
        )
        self.assertEqual(result["claims"][0]["research_status"], "sufficient")
        self.assertEqual(len(result["claims"][0]["sources"]), 2)

    def test_sufficient_evidence_without_decidable_date_is_downgraded(self):
        claim = validated_claim()
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["decidable_at"] = None

        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), consulted_sources()
        )

        self.assertEqual(result["claims"][0]["research_status"], "insufficient")
        self.assertTrue(any("no decidable_at" in warning for warning in result["warnings"]))

    def test_outcome_decidable_before_prediction_is_excluded(self):
        claim = validated_claim()
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["decidable_at"] = "2017-12-31"
        payload["claims"][0]["resolution_date"] = "2017-12-30"

        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), consulted_sources()
        )

        self.assertEqual(result["claims"][0]["research_status"], "already_decided")
        self.assertTrue(any("Excluded" in warning for warning in result["warnings"]))

    def test_same_day_without_precise_ordering_is_insufficient(self):
        claim = validated_claim()
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["decidable_at"] = "2018-01-02"

        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), consulted_sources()
        )

        self.assertEqual(result["claims"][0]["research_status"], "insufficient")
        self.assertTrue(any("same date" in warning for warning in result["warnings"]))

    def test_same_day_precise_decision_before_prediction_is_excluded(self):
        claim = {**validated_claim(), "comment_created_at": "2018-01-02T12:00:00Z"}
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["decidable_at"] = "2018-01-02T08:00:00Z"

        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), consulted_sources()
        )

        self.assertEqual(result["claims"][0]["research_status"], "already_decided")

    def test_same_day_precise_decision_after_prediction_remains_sufficient(self):
        claim = {**validated_claim(), "comment_created_at": "2018-01-02T12:00:00Z"}
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["decidable_at"] = "2018-01-02T18:00:00Z"

        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), consulted_sources()
        )

        self.assertEqual(result["claims"][0]["research_status"], "sufficient")

    def test_invalid_already_decided_status_is_downgraded(self):
        claim = validated_claim()
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["research_status"] = "already_decided"

        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), consulted_sources()
        )

        self.assertEqual(result["claims"][0]["research_status"], "insufficient")
        self.assertTrue(any("after prediction time" in warning for warning in result["warnings"]))

    def test_evidence_accepts_safe_partial_source_dates(self):
        claim = validated_claim()
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["sources"][0]["published_at"] = "2023"
        payload["claims"][0]["sources"][1]["published_at"] = "2023-06"

        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), consulted_sources()
        )

        self.assertEqual(result["claims"][0]["sources"][0]["published_at"], "2023")

    def test_evidence_drops_ambiguous_partial_date_at_cutoff(self):
        claim = validated_claim()
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["sources"][0]["published_at"] = "2026"
        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 6, 1), consulted_sources()
        )

        self.assertEqual(len(result["claims"][0]["sources"]), 1)
        self.assertEqual(result["claims"][0]["research_status"], "insufficient")

    def test_evidence_matches_canonical_slug_by_stable_content_id(self):
        claim = validated_claim()
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["sources"][0]["url"] = (
            "https://apnews.com/article/privacy-7fb3c19fa7f664bde5c5be259f8b23ee"
        )
        consulted = consulted_sources()
        consulted[0]["url"] = (
            "https://apnews.com/article/7fb3c19fa7f664bde5c5be259f8b23ee"
        )

        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), consulted
        )

        self.assertEqual(len(result["claims"][0]["sources"]), 2)

    def test_evidence_repairs_unique_one_character_claim_id(self):
        claim = validated_claim()
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["claim_id"] = claim["claim_id"][:-1] + "0"

        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), consulted_sources()
        )

        self.assertEqual(result["claims"][0]["claim_id"], claim["claim_id"])
        self.assertIn("Repaired claim_id", result["warnings"][0])

    def test_evidence_repairs_unique_two_edit_claim_id(self):
        claim = validated_claim()
        payload = evidence_payload(claim["claim_id"])
        wrong_id = list(claim["claim_id"])
        for index in (-1, -2):
            wrong_id[index] = "0" if wrong_id[index] != "0" else "1"
        payload["claims"][0]["claim_id"] = "".join(wrong_id)

        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), consulted_sources()
        )

        self.assertEqual(result["claims"][0]["claim_id"], claim["claim_id"])

    def test_evidence_repairs_sole_unmatched_id_in_same_comment(self):
        claim = validated_claim()
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["claim_id"] = f"{claim['comment_id']}:ffffffffffffffff"

        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), consulted_sources()
        )

        self.assertEqual(result["claims"][0]["claim_id"], claim["claim_id"])

    def test_one_domain_sufficient_evidence_is_downgraded(self):
        claim = validated_claim()
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["sources"] = payload["claims"][0]["sources"][:1]

        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), consulted_sources()
        )

        self.assertEqual(result["claims"][0]["research_status"], "insufficient")

    def test_latest_api_usage_records_prefers_latest_matching_response(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            ledger = Path(temporary_dir) / "api_usage.jsonl"
            records = [
                {"stage": "research", "article_id": "story-1", "model": "gpt-5.6-luna", "response_id": "old"},
                {"stage": "extract", "article_id": "story-1", "model": "gpt-5.6-luna", "response_id": "other-stage"},
                {"stage": "research", "article_id": "story-1", "model": "gpt-5.6-luna", "response_id": "new"},
            ]
            ledger.write_text("".join(json.dumps(record) + "\n" for record in records))

            result = pipeline.latest_api_usage_records(ledger, "research", "gpt-5.6-luna")

        self.assertEqual(result["story-1"]["response_id"], "new")

    def test_insufficient_claim_gets_deterministic_unresolved_judgments(self):
        claim = validated_claim()
        evidence = evidence_payload(claim["claim_id"])
        evidence["claims"][0]["research_status"] = "insufficient"

        result = pipeline.complete_grader_judgments(
            {"judgments": []}, [claim], evidence
        )

        self.assertEqual(result["judgments"][0]["outcome"], "unresolved")
        self.assertEqual(result["judgments"][0]["confidence"], 1.0)

    def test_unresearched_claim_is_preserved_and_deterministically_unscored(self):
        claim = validated_claim()
        evidence = pipeline.complete_research_scope(
            [claim], {"claims": []}, pipeline.RESEARCH_SCOPE_LEADERBOARD
        )

        completed = pipeline.complete_grader_judgments(
            {"judgments": []}, [claim], evidence
        )
        consensus = pipeline.build_consensus(
            [claim], evidence, [completed, completed]
        )

        self.assertEqual(evidence["claims"][0]["research_status"], "not_researched")
        self.assertEqual(completed["judgments"][0]["outcome"], "unresolved")
        self.assertIsNone(consensus[0]["score"])
        self.assertEqual(consensus[0]["research_status"], "not_researched")

    def test_already_decided_claim_is_deterministically_excluded(self):
        claim = validated_claim()
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["decidable_at"] = "2017-12-31"
        evidence = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), consulted_sources()
        )

        completed = pipeline.complete_grader_judgments(
            {"judgments": []}, [claim], evidence
        )
        consensus = pipeline.build_consensus(
            [claim], evidence, [completed, completed]
        )

        self.assertEqual(completed["judgments"][0]["outcome"], "already_decided")
        self.assertEqual(consensus[0]["outcome"], "already_decided")
        self.assertIsNone(consensus[0]["score"])
        self.assertIsNone(consensus[0]["lead_years"])

    def test_evidence_drops_unconsulted_source(self):
        claim = validated_claim()
        result = pipeline.validate_evidence(
            evidence_payload(claim["claim_id"]),
            [claim],
            date(2026, 1, 1),
            consulted_sources()[:1],
        )

        self.assertEqual(len(result["claims"][0]["sources"]), 1)
        self.assertEqual(result["claims"][0]["research_status"], "insufficient")
        self.assertTrue(any("not returned by web search" in warning for warning in result["warnings"]))

    def test_evidence_drops_source_after_cutoff(self):
        claim = validated_claim()
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["sources"][1]["published_at"] = "2027-01-01"
        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), consulted_sources()
        )

        self.assertEqual(len(result["claims"][0]["sources"]), 1)
        self.assertEqual(result["claims"][0]["research_status"], "insufficient")

    def test_invalid_resolution_date_is_removed_and_downgraded(self):
        claim = validated_claim()
        payload = evidence_payload(claim["claim_id"])
        payload["claims"][0]["resolution_date"] = "2015-2017"

        result = pipeline.validate_evidence(
            payload, [claim], date(2026, 1, 1), consulted_sources()
        )

        self.assertIsNone(result["claims"][0]["resolution_date"])
        self.assertEqual(result["claims"][0]["research_status"], "insufficient")

    def test_resolved_judgment_without_date_becomes_unresolved(self):
        claim = validated_claim()
        payload = {
            "judgments": [{
                "claim_id": claim["claim_id"],
                "outcome": "true",
                "confidence": 0.9,
                "resolution_date": None,
                "rationale": "Resolved.",
            }]
        }
        result = pipeline.validate_judgments(payload, [claim], date(2026, 1, 1))

        self.assertEqual(result["judgments"][0]["outcome"], "unresolved")
        self.assertIn("no resolution date", result["warnings"][0])

    def test_judgment_repairs_sole_unmatched_id_in_same_comment(self):
        claim = validated_claim()
        payload = {
            "judgments": [{
                "claim_id": f"{claim['comment_id']}:ffffffffffffffff",
                "outcome": "true",
                "confidence": 0.9,
                "resolution_date": "2023-06-01",
                "rationale": "Resolved.",
            }]
        }

        result = pipeline.validate_judgments(payload, [claim], date(2026, 1, 1))

        self.assertEqual(result["judgments"][0]["claim_id"], claim["claim_id"])

    def test_consensus_derives_symmetric_score_and_lead_time(self):
        claim = validated_claim()
        evidence = pipeline.validate_evidence(
            evidence_payload(claim["claim_id"]),
            [claim],
            date(2026, 1, 1),
            consulted_sources(),
        )
        judgment_payload = {
            "judgments": [{
                "claim_id": claim["claim_id"],
                "outcome": "true",
                "confidence": 0.8,
                "resolution_date": "2023-06-01",
                "rationale": "The benchmark was passed within the forecast horizon.",
            }]
        }
        judgment = pipeline.validate_judgments(
            judgment_payload, [claim], date(2026, 1, 1)
        )
        result = pipeline.build_consensus([claim], evidence, [judgment, judgment])
        self.assertEqual(result[0]["score"], 1.0)
        self.assertEqual(result[0]["decision_source"], "agreement")
        self.assertGreater(result[0]["lead_years"], 5)


class RankingAndLifecycleTests(unittest.TestCase):
    def test_leaderboard_research_selection_uses_potential_forecast_units(self):
        extractions = []

        def add_article(article_id, records):
            extractions.append({
                "article_id": article_id,
                "claims": [
                    {
                        "claim_id": f"{article_id}:{index}",
                        "author": author,
                        "category": category,
                    }
                    for index, (author, category) in enumerate(records, start=1)
                ],
            })

        add_article("a1", [
            ("qualifier", "capabilities"),
            ("qualifier", "capabilities"),
            ("qualifier", "adoption"),
            ("two-stories", "capabilities"),
            ("two-stories", "adoption"),
            ("two-stories", "labor"),
        ])
        add_article("a2", [
            ("qualifier", "labor"),
            ("qualifier", "economics"),
            ("two-stories", "safety"),
            ("two-stories", "governance"),
        ])
        add_article("a3", [
            ("qualifier", "safety"),
            ("four-units", "capabilities"),
            ("[deleted]", "capabilities"),
        ])
        add_article("a4", [
            ("four-units", "adoption"),
            ("[deleted]", "adoption"),
        ])
        add_article("a5", [
            ("four-units", "labor"),
            ("four-units", "safety"),
            ("[deleted]", "labor"),
            ("[deleted]", "safety"),
            ("[deleted]", "governance"),
        ])

        result = pipeline.leaderboard_research_selection(extractions)

        self.assertEqual(result["selected_authors"], {"qualifier"})
        self.assertEqual(len(result["selected_claim_ids"]), 6)
        self.assertEqual(result["selected_article_ids"], {"a1", "a2", "a3"})
        self.assertEqual(result["total_authors"], 3)

    def test_leaderboard_research_scope_calls_model_only_for_selected_articles(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data" / "2020-02-14"

            def add_article(article_id, records):
                article = sample_article(article_id)
                article_dir = data_dir / article_id
                article_dir.mkdir(parents=True)
                pipeline.write_json(article_dir / "meta.json", pipeline.asdict(article))
                pipeline.write_json(article_dir / "extraction.json", {
                    "schema_version": pipeline.SCHEMA_VERSION,
                    "article_id": article_id,
                    "summary": "Summary",
                    "interestingness": 5,
                    "claims": [
                        {
                            "claim_id": f"{article_id}:{index}",
                            "comment_id": f"comment-{article_id}-{index}",
                            "author": author,
                            "comment_created_at": "2018-01-01T00:00:00Z",
                            "quote": f"Forecast {index}",
                            "claim": f"Normalized forecast {index}",
                            "category": category,
                            "horizon": "2025",
                        }
                        for index, (author, category) in enumerate(records, start=1)
                    ],
                    "insights": [],
                })

            add_article("a1", [
                ("qualifier", "capabilities"),
                ("qualifier", "adoption"),
                ("outsider", "capabilities"),
            ])
            add_article("a2", [
                ("qualifier", "labor"),
                ("qualifier", "economics"),
            ])
            add_article("a3", [("qualifier", "safety")])
            add_article("a4", [("outsider", "adoption")])

            def validate_selected(
                _payload, claims, _as_of, _sources, fill_missing=False,
                require_sources=True,
            ):
                return {"claims": [{
                    "claim_id": claim["claim_id"],
                    "research_status": "insufficient",
                    "outcome_summary": "No sufficient evidence.",
                    "decidable_at": None,
                    "resolution_date": None,
                    "sources": [],
                } for claim in claims]}

            api_metadata = {
                "response_id": "response-1",
                "requested_model": "gpt-5.6-luna",
                "response_model": "gpt-5.6-luna",
                "generated_at": "2026-01-01T00:00:00+00:00",
                "consulted_sources": [],
            }
            with working_directory(root), patch(
                "pipeline.create_api_client", return_value=object()
            ), patch(
                "pipeline.run_structured_response", return_value=({}, api_metadata)
            ) as run_response, patch(
                "pipeline.validate_evidence", side_effect=validate_selected
            ):
                pipeline.stage_research(
                    "2020-02-14", as_of=date(2026, 1, 1), leaderboard_only=True
                )

            self.assertEqual(run_response.call_count, 3)
            mixed_evidence = pipeline.read_json(data_dir / "a1" / "evidence.json")
            self.assertEqual(
                [item["research_status"] for item in mixed_evidence["claims"]],
                ["insufficient", "insufficient", "not_researched"],
            )
            skipped_evidence = pipeline.read_json(data_dir / "a4" / "evidence.json")
            self.assertEqual(
                skipped_evidence["claims"][0]["research_status"], "not_researched"
            )
            manifest = pipeline.read_json(data_dir / "run.json")
            self.assertEqual(manifest["research_scope"], pipeline.RESEARCH_SCOPE_LEADERBOARD)
            self.assertEqual(manifest["research_selected_claims"], 5)
            self.assertEqual(manifest["research_selected_articles"], 3)

    def test_no_search_uses_sol_without_reasoning_or_web_sources(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data" / "2020-02-14"
            article_dir = data_dir / "story-1"
            article_dir.mkdir(parents=True)
            article = sample_article()
            claim = validated_claim()
            pipeline.write_json(article_dir / "meta.json", pipeline.asdict(article))
            pipeline.write_json(article_dir / "extraction.json", {
                "schema_version": pipeline.SCHEMA_VERSION,
                "article_id": article.item_id,
                "summary": "Summary",
                "interestingness": 5,
                "claims": [claim],
                "insights": [],
            })
            payload = evidence_payload(claim["claim_id"])
            payload["claims"][0]["sources"] = []
            api_metadata = {
                "response_id": "response-closed-book",
                "requested_model": pipeline.DEFAULT_NO_SEARCH_MODEL,
                "response_model": pipeline.DEFAULT_NO_SEARCH_MODEL,
                "generated_at": "2026-01-01T00:00:00+00:00",
                "consulted_sources": [],
            }

            with working_directory(root), patch(
                "pipeline.create_api_client", return_value=object()
            ) as create_client, patch(
                "pipeline.run_structured_response", return_value=(payload, api_metadata)
            ) as run_response:
                pipeline.stage_research(
                    "2020-02-14", as_of=date(2026, 1, 1), no_search=True
                )

            create_client.assert_called_once_with(pipeline.DEFAULT_NO_SEARCH_MODEL)
            self.assertEqual(run_response.call_args.args[1], pipeline.DEFAULT_NO_SEARCH_MODEL)
            self.assertFalse(run_response.call_args.kwargs["use_web"])
            self.assertEqual(run_response.call_args.kwargs["reasoning_effort"], "none")
            self.assertIn("Do not search the web", run_response.call_args.args[2])
            evidence = pipeline.read_json(article_dir / "evidence.json")
            self.assertEqual(evidence["claims"][0]["research_status"], "sufficient")
            self.assertEqual(evidence["claims"][0]["sources"], [])
            self.assertEqual(
                evidence["_meta"]["research_method"], pipeline.RESEARCH_METHOD_NO_SEARCH
            )
            manifest = pipeline.read_json(data_dir / "run.json")
            self.assertEqual(manifest["research_model"], pipeline.DEFAULT_NO_SEARCH_MODEL)
            self.assertEqual(manifest["research_method"], pipeline.RESEARCH_METHOD_NO_SEARCH)
            self.assertEqual(manifest["research_reasoning_effort"], "none")

    def test_search_uses_independent_worker_limit_and_reports_progress(self):
        class EmptySearchResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {"hits": [], "nbPages": 1}

        output = io.StringIO()
        with patch("pipeline.SEARCH_TERMS", ("ai",)), patch(
            "pipeline.requests.get", return_value=EmptySearchResponse()
        ) as request, redirect_stdout(output):
            result = pipeline.search_hn_stories(pipeline.SEARCH_START_DATE, max_workers=40)

        self.assertEqual(result, [])
        self.assertEqual(request.call_count, 1)
        self.assertIn("Discovery plan: 1 monthly windows x 1 terms = 1 queries with 40 workers", output.getvalue())
        self.assertIn("[discovery 1/1]", output.getvalue())
        self.assertIn("[discovery done 1/1]", output.getvalue())
        self.assertIn("Discovery complete: 0 unique candidates from 1 pages", output.getvalue())

    def test_search_uses_narrow_ai_terms(self):
        self.assertEqual(pipeline.SEARCH_TERMS, (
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
        ))
        self.assertIsNotNone(
            pipeline.AI_TITLE_PATTERN.search("An artificial intelligence breakthrough")
        )
        for excluded_title in (
            "A general workflow automation service",
            "An autonomous vehicle startup",
            "Advances in computer vision",
            "A new voice cloning service",
            "Detecting deepfakes",
        ):
            self.assertIsNone(pipeline.AI_TITLE_PATTERN.search(excluded_title))

    def test_deleted_accounts_are_not_combined_into_a_ranked_user(self):
        claims = [
            {**ranking_claim(index, f"a{index}", "capabilities"), "author": "[deleted]"}
            for index in range(1, 7)
        ]
        self.assertEqual(pipeline.compute_user_stats(claims), [])

    def test_mixed_cutoffs_fail_before_materialized_files_change(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data" / "2020-02-14"
            for index, cutoff in enumerate(("2025-01-01", "2026-01-01"), start=1):
                article = sample_article(f"story-{index}")
                article_dir = data_dir / article.item_id
                article_dir.mkdir(parents=True)
                pipeline.write_json(article_dir / "meta.json", pipeline.asdict(article))
                pipeline.write_json(article_dir / "extraction.json", {
                    "schema_version": pipeline.SCHEMA_VERSION,
                    "article_id": article.item_id,
                    "summary": "Summary",
                    "interestingness": 5,
                    "claims": [],
                    "insights": [],
                })
                pipeline.write_json(article_dir / "judgments.json", {
                    "schema_version": pipeline.SCHEMA_VERSION,
                    "article_id": article.item_id,
                    "evaluation_as_of": cutoff,
                    "consensus": [],
                })
                (article_dir / "evaluation.json").write_text("sentinel", encoding="utf-8")

            with working_directory(root), self.assertRaisesRegex(ValueError, "Mixed evaluation cutoffs"):
                pipeline.stage_parse("2020-02-14")

            for index in (1, 2):
                evaluation_file = data_dir / f"story-{index}" / "evaluation.json"
                self.assertEqual(evaluation_file.read_text(encoding="utf-8"), "sentinel")
            self.assertFalse((data_dir / "all_claims.json").exists())

    def test_stale_search_index_is_refreshed_once(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data" / "2020-02-14"
            data_dir.mkdir(parents=True)
            (data_dir / "frontpage.json").write_text("[]", encoding="utf-8")

            with working_directory(root), patch(
                "pipeline.search_hn_stories", return_value=[]
            ) as search:
                pipeline.stage_fetch("2020-02-14", limit=0)
                search.assert_called_once_with(date(2020, 2, 14), 40)

            self.assertEqual(
                pipeline.read_json(data_dir / "search.json"),
                pipeline.search_cache_metadata(date(2020, 2, 14)),
            )

            with working_directory(root), patch("pipeline.search_hn_stories") as search:
                pipeline.stage_fetch("2020-02-14", limit=0)
                search.assert_not_called()

    def test_comment_cache_requires_nested_timestamps(self):
        current = [{
            "id": "1",
            "created_at": "2018-01-01T00:00:00Z",
            "children": [{"id": "2", "created_at": "2018-01-02T00:00:00Z", "children": []}],
        }]
        self.assertTrue(pipeline.comments_have_timestamps(current))
        del current[0]["children"][0]["created_at"]
        self.assertFalse(pipeline.comments_have_timestamps(current))

    def test_ranking_deduplicates_snapshots_and_collapses_correlated_claims(self):
        claims = [
            ranking_claim(1, "a1", "capabilities"),
            ranking_claim(2, "a1", "adoption"),
            ranking_claim(3, "a2", "labor"),
            ranking_claim(4, "a2", "economics"),
            ranking_claim(5, "a3", "safety"),
            ranking_claim(6, "a1", "capabilities"),
        ]
        older_duplicate = {**claims[0], "score": -1.0, "evaluation_as_of": "2025-01-01"}
        stats = pipeline.compute_user_stats([older_duplicate, *claims])
        self.assertEqual(len(stats), 1)
        self.assertTrue(stats[0]["eligible"])
        self.assertEqual(stats[0]["num_forecast_units"], 5)
        self.assertEqual(stats[0]["num_claims"], 6)
        self.assertEqual(stats[0]["raw_score"], 1.0)

    def test_cache_rejects_changed_input_hash(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            cache_file = Path(temporary_directory) / "artifact.json"
            pipeline.write_json(cache_file, {"_meta": {"input_sha256": "first"}})
            self.assertTrue(pipeline.cache_matches(cache_file, {"input_sha256": "first"}))
            with self.assertRaisesRegex(RuntimeError, "Stale cache"):
                pipeline.cache_matches(cache_file, {"input_sha256": "second"})

    def test_article_clean_invalidates_aggregate_and_reports(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            article_dir = root / "data" / "2020-02-14" / "story-1"
            article_dir.mkdir(parents=True)
            for filename in ("extraction.json", "evidence.json", "judgments.json", "evaluation.json"):
                (article_dir / filename).write_text("{}", encoding="utf-8")
            data_dir = article_dir.parent
            (data_dir / "all_claims.json").write_text("{}", encoding="utf-8")
            (data_dir / "run.json").write_text("{}", encoding="utf-8")
            output_dir = root / "output" / "2020-02-14"
            output_dir.mkdir(parents=True)
            (output_dir / "index.html").write_text("stale", encoding="utf-8")

            with working_directory(root):
                pipeline.stage_clean("2020-02-14", "research", "story-1")

            self.assertTrue((article_dir / "extraction.json").exists())
            self.assertFalse((article_dir / "evidence.json").exists())
            self.assertFalse((article_dir / "judgments.json").exists())
            self.assertFalse((article_dir / "evaluation.json").exists())
            self.assertFalse((data_dir / "all_claims.json").exists())
            self.assertFalse((output_dir / "index.html").exists())

    def test_hall_of_fame_renders_claim_records_without_legacy_grades(self):
        claims = [
            ranking_claim(1, "a1", "capabilities"),
            ranking_claim(2, "a1", "adoption"),
            ranking_claim(3, "a2", "labor"),
            ranking_claim(4, "a2", "economics"),
            ranking_claim(5, "a3", "safety"),
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data" / "2020-02-14"
            data_dir.mkdir(parents=True)
            (data_dir / "all_claims.json").write_text(json.dumps({
                "schema_version": pipeline.SCHEMA_VERSION,
                "evaluation_as_of": "2026-01-01",
                "claims": claims,
                "insights": [],
            }), encoding="utf-8")

            with working_directory(root):
                pipeline.stage_render_hall_of_fame()

            report = (root / "output" / "hall-of-fame.html").read_text(encoding="utf-8")
            self.assertIn("Qualified track records", report)
            self.assertIn("forecaster", report)
            self.assertIn("95% interval", report)
            self.assertNotIn("age-weighted", report)
            self.assertNotIn("Final grades", report)

    def test_run_report_includes_leaderboard_time_cost_and_coverage(self):
        claims = [
            ranking_claim(index, f"article-{(index - 1) % 3}", category)
            for index, category in enumerate(
                ("capabilities", "adoption", "labor", "safety", "governance"),
                start=1,
            )
        ]
        claims.append({
            **ranking_claim(6, "article-0", "capabilities"),
            "outcome": "already_decided",
            "score": None,
            "resolution_date": "2017-12-31",
            "decidable_at": "2017-12-31",
            "lead_years": None,
            "research_status": "already_decided",
            "rationale": "The outcome was already public when the statement was written.",
        })
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data" / "2020-02-14"
            data_dir.mkdir(parents=True)
            pipeline.write_json(data_dir / "all_claims.json", {
                "schema_version": pipeline.SCHEMA_VERSION,
                "evaluation_as_of": "2026-01-01",
                "claims": claims,
                "insights": [{"insight_id": "insight-1"}],
            })
            for article_id in {claim["article_id"] for claim in claims}:
                article_dir = data_dir / article_id
                article_dir.mkdir()
                pipeline.write_json(article_dir / "meta.json", {"item_id": article_id})
                (article_dir / "article.txt").write_text("Readable article", encoding="utf-8")
                pipeline.write_json(article_dir / "comments.json", [])
            unreadable_dir = data_dir / "article-2"
            (unreadable_dir / "article.txt").write_text("", encoding="utf-8")
            pipeline.write_json(unreadable_dir / "comments.json", [{"text": "HN context"}])
            usage = pipeline.api_usage_record({
                "id": "response-1",
                "model": "gpt-5.6-luna",
                "service_tier": "default",
                "usage": {"input_tokens": 1000, "output_tokens": 100},
                "output": [{"type": "web_search_call"}],
            }, {"stage": "research"})
            pipeline.append_api_usage(data_dir / "api_usage.jsonl", usage)

            output = io.StringIO()
            with working_directory(root), redirect_stdout(output):
                result = pipeline.stage_run_report("2020-02-14", 65.4)

            report = output.getvalue()
            self.assertIn("Wall-clock time: 1m 05s", report)
            self.assertIn("Estimated API cost: $0.010320", report)
            self.assertIn(
                "Coverage: 3 stories, 6 forecasts, 5 resolved (100.0% of eligible), "
                "1 already-decided excluded, 1 insight",
                report,
            )
            self.assertIn(
                "Source access: 2 readable article bodies, 1 unavailable (1 evaluated from HN comments)",
                report,
            )
            self.assertIn("Leaderboard (qualified)", report)
            self.assertIn("1. forecaster", report)
            self.assertEqual(result["eligible_forecasters"], 1)
            self.assertEqual(result["already_decided"], 1)
            self.assertEqual(result["unreadable_articles"], 1)
            self.assertTrue((data_dir / "cost.json").exists())


if __name__ == "__main__":
    unittest.main()
