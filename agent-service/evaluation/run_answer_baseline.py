"""Evaluate the production chat stream using isolated, in-memory conversation checkpoints."""

import argparse
import asyncio
import json
import math
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4

from evaluation.run_baseline import latency_summary, load_cases, percentile, score_evidence


def statement_evidence(traces: list[dict]) -> list[dict]:
    parents = {}
    for trace in traces:
        for citation in trace.get("evidence", []):
            if not citation.get("parent_id") or not citation.get("quote"):
                continue
            parent_id = str(citation["parent_id"])
            parent = parents.setdefault(parent_id, {
                "id": parent_id, "product_id": trace["product_id"], "content": "",
            })
            parent["content"] += "\0" + citation["quote"]
    return list(parents.values())


def summarize(results: list[dict]) -> dict:
    completed = [result for result in results if result.get("error_type") is None]
    answerable = [result for result in results if result["expected_action"] == "answer"]
    retrieval_attempted = [result for result in answerable if result.get("retrieved_product_ids")]
    expected_only = [
        result for result in retrieval_attempted
        if set(result["retrieved_product_ids"]) == {result["expected_product_id"]}
    ]
    answered = [result for result in answerable if "answered" in result.get("decision_statuses", [])]
    negative = [result for result in results if result["expected_action"] == "insufficient_evidence"]
    traces = [trace for result in completed for trace in result["clause_traces"]]
    return {
        "turns": len(results),
        "completed": len(completed),
        "exceptions": dict(Counter(result["error_type"] for result in results if result.get("error_type"))),
        "answerable_turns": len(answerable),
        "answerable_retrieval_attempted": len(retrieval_attempted),
        "answerable_only_expected_product_retrieved": len(expected_only),
        "answerable_wrong_product_retrieved": len(retrieval_attempted) - len(expected_only),
        "answerable_status_answered": len(answered),
        "answerable_full_returned_reference_coverage": sum(
            bool((result.get("returned_reference_evidence") or {}).get("full_coverage"))
            for result in answerable
        ),
        "answerable_full_cited_reference_coverage": sum(
            bool((result.get("cited_reference_evidence") or {}).get("full_coverage"))
            for result in answerable
        ),
        "insufficient_evidence_turns": len(negative),
        "insufficient_evidence_abstained": sum(
            result.get("decision_statuses") == ["insufficient_evidence"] for result in negative
        ),
        "workflow_counts": dict(Counter(result.get("workflow") for result in completed)),
        "decision_counts": dict(
            Counter(status for result in completed for status in result["decision_statuses"])
        ),
        "resolution_counts": dict(Counter(
            result["product_resolution"]["status"]
            for result in completed if result.get("product_resolution")
        )),
        "stream_answer_mismatch": sum(
            not result["stream_matches_answer"] for result in completed if result["answer"]
        ),
        "agent_ms": summarize_ms([result["agent_ms"] for result in completed]),
        "first_visible_ms": summarize_ms([
            result["first_visible_ms"] for result in completed if "first_visible_ms" in result
        ]),
        "product_resolution_ms": summarize_ms([
            result["product_resolution"]["elapsed_ms"]
            for result in completed
            if (result.get("product_resolution") or {}).get("elapsed_ms") is not None
        ]),
        "retrieval_ms": latency_summary([
            trace for trace in traces if trace.get("timing", {}).get("total_ms") is not None
        ]),
        "generation_ms": {
            key: summarize_ms([trace[key] for trace in traces if trace.get(key) is not None])
            for key in ("answer_ms", "verification_ms")
        },
    }


def summarize_ms(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "p50": median(ordered) if ordered else None,
        "p95": percentile(ordered, 0.95) if ordered else None,
    }


async def evaluate_case(graph, chat, case: dict, iteration: int, timeout: float) -> dict:
    from langchain_core.messages import AIMessage, ToolMessage

    from app.modules.chat.schema import ChatRequest

    request = ChatRequest(thread_id=uuid4(), message=case["query"])
    result = {
        "case_id": case["id"],
        "iteration": iteration,
        "expected_action": case["expected_action"],
        "expected_product_id": case["product_id"],
    }
    started = perf_counter()
    visible_chunks = []

    async def stream_and_read_state():
        async for event in chat.chat_stream(request):
            if event.event == "message" and event.data:
                if "first_visible_ms" not in result:
                    result["first_visible_ms"] = round((perf_counter() - started) * 1000, 3)
                visible_chunks.append(event.data)
            elif event.event == "done":
                result["stream_done"] = True
        result["agent_ms"] = round((perf_counter() - started) * 1000, 3)
        snapshot = await graph.aget_state({"configurable": {"thread_id": str(request.thread_id)}})
        return snapshot.values

    try:
        state = await asyncio.wait_for(stream_and_read_state(), timeout=timeout)
    except Exception as error:
        result["error_type"] = type(error).__name__
        result.setdefault("agent_ms", round((perf_counter() - started) * 1000, 3))
    else:
        messages = state["messages"]
        traces = state.get("clause_traces") or []
        if isinstance(traces, dict):
            traces = [traces]
        final = messages[-1].text if isinstance(messages[-1], AIMessage) else ""
        tools = [call for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]
        decision_statuses = [trace["status"] for trace in traces if trace.get("status")]
        contexts = [parent for trace in traces for parent in trace.get("contexts", [])]
        citations = statement_evidence(traces)
        attempted = {
            trace["product_id"] for trace in traces
            if trace.get("top_k") and isinstance(trace.get("product_id"), int)
        }
        attempted.update(
            call["args"]["product_id"] for call in tools
            if call["name"] == "retrieve_insurance_clause" and isinstance(call["args"].get("product_id"), int)
        )
        result.update(
            workflow=state.get("active_workflow"),
            answer=final,
            product_resolution=state.get("product_resolution"),
            decision_statuses=decision_statuses,
            retrieved_product_ids=sorted(attempted),
            tool_calls=tools,
            clause_traces=traces,
            clause_contexts=[
                {"tool_call_id": message.tool_call_id, "status": message.status, "content": message.content}
                for message in messages
                if isinstance(message, ToolMessage) and message.name == "retrieve_insurance_clause"
            ],
            returned_reference_evidence=score_evidence(case, contexts),
            cited_reference_evidence=score_evidence(case, citations),
            stream_matches_answer="".join(visible_chunks) == final,
        )
    result["visible_chunks"] = visible_chunks
    return result


class TraceEnabledGraph:
    """Let the unchanged ChatService request full evidence for this evaluation."""

    def __init__(self, graph):
        self.graph = graph

    async def astream_events(self, data, config, **kwargs):
        config = {**config, "configurable": {**config["configurable"], "evaluation_trace": True}}
        return await self.graph.astream_events(data, config, **kwargs)


async def evaluate(cases: list[dict], args: argparse.Namespace) -> tuple[str, list[dict]]:
    from langgraph.checkpoint.memory import InMemorySaver

    from app.agents.orchestrator import init_insurance_agent
    from app.core.config import settings
    from app.infra.database import close_database
    from app.modules.chat.service import ChatService

    semaphore = asyncio.Semaphore(args.concurrency)
    try:
        graph = await init_insurance_agent(InMemorySaver())
        chat = ChatService(TraceEnabledGraph(graph))

        async def run(case, iteration):
            async with semaphore:
                result = await evaluate_case(graph, chat, case, iteration, args.timeout)
                print(
                    f"{case['id']} #{iteration}: "
                    f"{result.get('error_type') or result.get('decision_statuses') or result.get('workflow')}",
                    flush=True,
                )
                return result

        results = await asyncio.gather(
            *(run(case, iteration) for iteration in range(1, args.repeats + 1) for case in cases)
        )
        return settings.llm.chat_model, results
    finally:
        await close_database()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("gold_cases.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-id", nargs="+", default=[])
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()
    if args.concurrency < 1 or args.repeats < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("concurrency, repeats and timeout must be positive")

    cases, fixture = load_cases(args.cases, args.case_id)
    root = Path(__file__).resolve().parents[1]
    source_files = (
        "app/agents/clause_qa.py",
        "app/agents/insurance_advisor.py",
        "app/agents/intent_router.py",
        "app/agents/orchestrator.py",
        "app/agents/schemas.py",
        "app/modules/chat/service.py",
        "app/modules/product/repository.py",
        "app/modules/product/resolution.py",
        "app/modules/product/service.py",
        "app/rag/retriever.py",
        "evaluation/run_answer_baseline.py",
        "evaluation/run_baseline.py",
    )
    source_sha256 = {
        path: sha256((root / path).read_bytes()).hexdigest()
        for path in source_files if (root / path).is_file()
    }
    started = datetime.now(UTC).isoformat()
    model, results = asyncio.run(evaluate(cases, args))
    summary = summarize(results)
    report = {
        "started_at_utc": started,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "fixture": fixture,
        "source_sha256": source_sha256,
        "model": model,
        "entrypoint": "ChatService.chat_stream",
        "case_count": len(cases),
        "concurrency": args.concurrency,
        "repeats": args.repeats,
        "timeout_seconds": args.timeout,
        "summary": summary,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return int(not summary["completed"])


if __name__ == "__main__":
    raise SystemExit(main())
