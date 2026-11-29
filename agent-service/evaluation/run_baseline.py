"""Run the deployed retrieval code against the configured knowledge stores."""

import argparse
import asyncio
import json
import math
import unicodedata
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from statistics import mean, median


STAGES = (
    "effective_version_ms",
    "milvus_recall_rerank_ms",
    "postgres_parent_lookup_ms",
    "total_ms",
)


def normalize(text: str) -> str:
    """Ignore prose punctuation and spacing while preserving numeric notation."""
    text = "".join(
        char for char in unicodedata.normalize("NFKC", text).casefold() if not char.isspace()
    )
    return "".join(
        char
        for index, char in enumerate(text)
        if (
            not unicodedata.category(char).startswith("P")
            or char in "%-"
            or (
                char in "./"
                and 0 < index < len(text) - 1
                and text[index - 1].isdigit()
                and text[index + 1].isdigit()
            )
        )
    )


def score_evidence(case: dict, parents: list[dict]) -> dict | None:
    if case["expected_action"] != "answer":
        return None

    contexts = {
        parent["id"]: normalize(parent["content"])
        for parent in parents
        if parent["product_id"] == case["product_id"]
    }
    items = []
    for evidence in case["evidence"]:
        supporting_ids = set()
        for alternative in evidence["matches"]:
            matches = [
                {parent_id for parent_id, body in contexts.items() if span in body}
                for span in map(normalize, alternative)
            ]
            if matches and all(matches):
                supporting_ids.update(*matches)
        items.append({"id": evidence["id"], "supporting_parent_ids": sorted(supporting_ids)})

    matched = sum(bool(item["supporting_parent_ids"]) for item in items)
    supporting_ids = {parent_id for item in items for parent_id in item["supporting_parent_ids"]}
    first_evidence_rank = next(
        (rank for rank, parent in enumerate(parents, start=1) if parent["id"] in supporting_ids),
        None,
    )
    return {
        "matched_count": matched,
        "expected_count": len(items),
        "recall": matched / len(items),
        "full_coverage": matched == len(items),
        "first_evidence_parent_rank": first_evidence_rank,
        "items": items,
    }


def load_cases(case_file: Path, case_ids: list[str]) -> tuple[list[dict], dict]:
    raw = case_file.read_bytes()
    fixture = json.loads(raw)
    cases = fixture["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Expected a nonempty set of cases with unique IDs.")
    for case in cases:
        if case["expected_action"] not in {"answer", "insufficient_evidence", "clarify"}:
            raise ValueError(f"{case['id']}: unknown expected_action.")
        if case["expected_action"] != "answer":
            continue
        if not case["evidence"]:
            raise ValueError(f"{case['id']}: answerable cases require evidence.")
        for item in case["evidence"]:
            matches = item["matches"]
            if not matches or any(not group or not all(map(normalize, group)) for group in matches):
                raise ValueError(f"{case['id']}: evidence alternatives require nonempty text spans.")
    missing_ids = set(case_ids).difference(case["id"] for case in cases)
    if missing_ids:
        raise ValueError(f"Unknown case IDs: {', '.join(sorted(missing_ids))}")
    selected_cases = [case for case in cases if not case_ids or case["id"] in case_ids]
    source = {
        "file": str(case_file),
        "sha256": sha256(raw).hexdigest(),
        "schema_version": fixture.get("schema_version"),
        "provenance": fixture.get("provenance"),
    }
    return selected_cases, source


def percentile(sorted_values: list[float], proportion: float) -> float:
    index = (len(sorted_values) - 1) * proportion
    lower = int(index)
    upper = math.ceil(index)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (index - lower)


def latency_summary(traces: list[dict]) -> dict:
    summary = {}
    for stage in STAGES:
        values = sorted(
            trace["timing"][stage] for trace in traces if trace["timing"][stage] is not None
        )
        summary[stage] = (
            {
                "n": len(values),
                "min": values[0],
                "mean": mean(values),
                "p50": median(values),
                "p95": percentile(values, 0.95),
                "max": values[-1],
            }
            if values else {"n": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None}
        )
    return summary


def summarize(traces: list[dict]) -> dict:
    measured = [trace for trace in traces if not trace["warmup"]]
    successful = [trace for trace in measured if trace["status"] == "ok"]
    failed = [trace for trace in measured if trace["status"] != "ok"]
    positive = [trace for trace in measured if trace["expected_action"] == "answer"]
    scored = [trace["evidence"] for trace in successful if trace["evidence"] is not None]
    full = sum(score["full_coverage"] for score in scored)
    first_evidence_ranks = [score["first_evidence_parent_rank"] for score in scored]
    hits = sum(rank is not None for rank in first_evidence_ranks)
    negative = [trace for trace in successful if trace["expected_action"] == "insufficient_evidence"]
    return {
        "measured_count": len(measured),
        "success_count": len(successful),
        "failure_count": len(failed),
        "failure_types": dict(Counter(trace["error_type"] for trace in failed)),
        "latency_success_ms": latency_summary(successful),
        "latency_failed_ms": latency_summary(failed),
        "answerable_count": len(positive),
        "answerable_scored_count": len(scored),
        "mean_context_recall": mean(score["recall"] for score in scored) if scored else None,
        "reference_evidence_hit_rate": hits / len(scored) if scored else None,
        "reference_evidence_parent_mrr": (
            mean(1 / rank if rank else 0 for rank in first_evidence_ranks) if scored else None
        ),
        "fully_covered_count": full,
        "full_coverage_rate_of_planned": full / len(positive) if positive else None,
        "insufficient_evidence_success_count": len(negative),
        "insufficient_evidence_with_context_count": sum(bool(trace["parent_ids"]) for trace in negative),
        "foreign_product_context_count": sum(bool(trace["foreign_parent_ids"]) for trace in successful),
    }


async def run(args: argparse.Namespace, cases: list[dict], source: dict) -> dict:
    from app.infra.database import close_database
    from app.rag.legacy import close_rag, retriever
    from app.rag.retriever import RetrievalTiming

    traces = []
    parent_contexts = {}
    started = datetime.now(timezone.utc)

    async def request(case: dict, k: int, iteration: int, *, warmup: bool = False) -> None:
        timing = RetrievalTiming()
        trace = {
            "case_id": case["id"],
            "category": case["category"],
            "product_id": case["product_id"],
            "expected_action": case["expected_action"],
            "top_k": k,
            "iteration": iteration,
            "warmup": warmup,
            "status": "ok",
            "error_type": None,
            "parent_ids": [],
            "missing_parent_ids": [],
            "foreign_parent_ids": [],
            "evidence": None,
        }
        try:
            returned = await asyncio.wait_for(
                retriever.retrieve(case["query"], k, case["product_id"], timing=timing),
                timeout=args.request_timeout,
            )
            parents = [
                {
                    "id": str(parent.id),
                    "product_id": parent.product_id,
                    "clause_name": parent.clause_name,
                    "section_path": parent.section_path,
                    "content": parent.content,
                }
                for parent in returned
                if parent is not None
            ]
            parent_contexts.update((parent["id"], parent) for parent in parents)
            parent_ids = trace["parent_ids"] = [parent["id"] for parent in parents]
            trace["foreign_parent_ids"] = [
                parent["id"] for parent in parents if parent["product_id"] != case["product_id"]
            ]
            if len(parents) != len(returned):
                trace["missing_parent_ids"] = list(dict.fromkeys(
                    parent_id for parent_id in timing.ranked_child_parent_ids
                    if parent_id not in parent_ids
                ))
                trace["status"] = "error"
                trace["error_type"] = "MissingParentChunk"
                timing.error_stage = "parent_mapping"
            else:
                trace["evidence"] = score_evidence(case, parents)
        except Exception as error:
            trace["status"] = "timeout" if isinstance(error, TimeoutError) else "error"
            trace["error_type"] = type(error).__name__
        trace["timing"] = asdict(timing)
        traces.append(trace)

    try:
        for warmup in range(args.warmups):
            for k in args.top_k:
                await request(cases[warmup % len(cases)], k, warmup + 1, warmup=True)
        for iteration in range(args.repeats):
            for case_index, case in enumerate(cases):
                offset = (iteration + case_index) % len(args.top_k)
                for k in args.top_k[offset:] + args.top_k[:offset]:
                    await request(case, k, iteration + 1)
    finally:
        try:
            close_rag()
        finally:
            await close_database()

    return {
        "schema_version": 1,
        "started_at": started.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "fixture": source,
        "configuration": {
            "top_k": args.top_k,
            "warmups_per_k": args.warmups,
            "repeats": args.repeats,
            "request_timeout_seconds": args.request_timeout,
            "effective_version": None,
            "effective_version_status": "not_implemented",
        },
        "cases": cases,
        "summary_by_top_k": {
            str(k): summarize([trace for trace in traces if trace["top_k"] == k]) for k in args.top_k
        },
        "traces": traces,
        "parent_contexts": parent_contexts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("gold_cases.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--request-timeout", type=float, default=45)
    parser.add_argument("--case-id", action="append", default=[])
    args = parser.parse_args()
    if min(args.top_k) < 1 or len(set(args.top_k)) != len(args.top_k):
        parser.error("--top-k requires unique positive integers")
    if args.warmups < 0 or args.repeats < 1:
        parser.error("--warmups requires a nonnegative count and --repeats requires a positive count")
    if not math.isfinite(args.request_timeout) or args.request_timeout <= 0:
        parser.error("--request-timeout requires a positive finite value")

    cases, source = load_cases(args.cases, args.case_id)
    report = asyncio.run(run(args, cases, source))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    for k, summary in report["summary_by_top_k"].items():
        print(f"k={k}: {summary['success_count']}/{summary['measured_count']} successful requests")
    return int(not any(summary["success_count"] for summary in report["summary_by_top_k"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
