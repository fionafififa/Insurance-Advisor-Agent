"""Verify archived source, stored chunks, and retrieval for one candidate version."""

from asyncio import to_thread
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import unicodedata
from typing import Literal
from uuid import UUID

from langchain_ollama import OllamaEmbeddings
from pydantic import BaseModel, Field, PositiveInt, model_validator
from pymilvus import MilvusClient
from pypdf import PdfReader
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.infra.clause_artifacts import ClauseArtifactStore
from app.infra.clause_vectors import CLAUSE_VERSION_COLLECTION, clause_version_search_requests
from app.modules.product.models import Product
from app.rag.chunking import split_clause_markdown
from app.rag.models import ClauseVersion, ParentChunk
from app.rag.retriever import create_cross_encoder_ranker
from app.rag.versioned_build import locked_candidate_session


class CandidateVerificationError(RuntimeError):
    """A candidate failed a source, inventory, or retrieval check."""


def _normalize(text: str) -> str:
    text = "".join(char for char in unicodedata.normalize("NFKC", text) if not char.isspace())
    return "".join(
        char for index, char in enumerate(text)
        if not unicodedata.category(char).startswith("P") or char in "%-"
        or (
            char in ".,/" and 0 < index < len(text) - 1
            and text[index - 1].isdigit() and text[index + 1].isdigit()
        )
    )


class SourceProvenance(BaseModel):
    pdf_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ClauseEvidence(BaseModel):
    id: str = Field(min_length=1)
    page: PositiveInt
    section_path: list[str] = Field(min_length=1)
    matches: list[list[str]] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_evidence(self):
        if any(not _normalize(title) for title in self.section_path):
            raise ValueError("Each evidence heading needs text.")
        if any(not group or any(not _normalize(quote) for quote in group) for group in self.matches):
            raise ValueError("Each evidence alternative needs at least one quote with text.")
        return self


class ClauseVerificationCase(BaseModel):
    id: str = Field(min_length=1)
    product_id: PositiveInt
    query: str = Field(min_length=1)
    expected_action: Literal["answer"]
    reference_answer: str = ""
    evidence: list[ClauseEvidence] = Field(min_length=1)


class ClauseVerificationFixture(BaseModel):
    schema_version: Literal[1]
    provenance: SourceProvenance
    cases: list[ClauseVerificationCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_fixture(self):
        case_ids = {case.id for case in self.cases}
        evidence_ids = [item.id for case in self.cases for item in case.evidence]
        if len(case_ids) != len(self.cases) or len(set(evidence_ids)) != len(evidence_ids):
            raise ValueError("Case IDs and evidence IDs must be unique.")
        if any(not case.query.strip() for case in self.cases):
            raise ValueError("Each case must contain a question.")
        return self


_CHILD_FIELDS = ("pk", "product_id", "version_id", "parent_id", "text")


def _child_inventory(client: MilvusClient, version_id: UUID) -> list[dict]:
    # Scope by version alone here so misplaced product IDs are detected, too.
    with closing(client.query_iterator(
        CLAUSE_VERSION_COLLECTION,
        filter=f'version_id == "{version_id}"',
        output_fields=list(_CHILD_FIELDS),
        consistency_level="Strong",
        batch_size=256,
        timeout=30,
    )) as iterator:
        children = []
        while batch := iterator.next():
            children.extend(batch)
        return children


def _inventory_difference(expected: dict, actual: dict, row_count: int) -> dict:
    missing = expected.keys() - actual.keys()
    unexpected = actual.keys() - expected.keys()
    mismatched = [key for key in expected.keys() & actual.keys() if expected[key] != actual[key]]
    return {
        "expected": len(expected),
        "observed": row_count,
        "duplicate_count": row_count - len(actual),
        "missing_ids": sorted(map(str, missing)),
        "unexpected_ids": sorted(map(str, unexpected)),
        "mismatched_ids": sorted(map(str, mismatched)),
        "passed": not (missing or unexpected or mismatched or row_count != len(actual)),
    }


def _parent_values(parents: list[ParentChunk]) -> dict[str, tuple]:
    return {
        str(parent.id): (parent.product_id, parent.version_id, parent.clause_name, parent.section_path, parent.content)
        for parent in parents
    }


def _matches(text: str, alternatives: list[list[str]]) -> bool:
    text = _normalize(text)
    return any(all(_normalize(quote) in text for quote in group) for group in alternatives)


def _pdf_evidence(pdf: bytes, cases: list[ClauseVerificationCase]) -> dict[str, bool]:
    reader = PdfReader(BytesIO(pdf))
    pages = {
        page: reader.pages[page - 1].extract_text()
        for page in {evidence.page for case in cases for evidence in case.evidence}
        if page <= len(reader.pages)
    }
    return {
        evidence.id: _matches(pages.get(evidence.page, ""), evidence.matches)
        for case in cases for evidence in case.evidence
    }


def _search_parent_ids(
    client: MilvusClient, dense: list[float], case: ClauseVerificationCase,
    version_id: UUID, children: dict[str, dict],
) -> list[str]:
    requests = clause_version_search_requests(case.query, dense, case.product_id, version_id, fetch_k=10)
    hits = client.hybrid_search(
        CLAUSE_VERSION_COLLECTION,
        requests,
        ranker=create_cross_encoder_ranker(case.query),
        limit=5,
        output_fields=["parent_id", "product_id", "version_id"],
        consistency_level="Strong",
        timeout=30,
    )[0]
    parent_ids = []
    for hit in hits:
        child = children.get(hit.id)
        if child is None or any(hit.entity.get(field) != child[field] for field in _CHILD_FIELDS[1:4]):
            raise CandidateVerificationError("A hybrid search returned a child outside the verified candidate inventory.")
        parent_ids.append(child["parent_id"])
    return list(dict.fromkeys(parent_ids))


def _case_evidence(case: ClauseVerificationCase, parents: list[ParentChunk], pdf_matches: dict[str, bool]) -> dict:
    items = []
    for evidence in case.evidence:
        headings = [_normalize(title) for title in evidence.section_path]
        matched = [
            str(parent.id) for parent in parents
            if [_normalize(title) for title in parent.section_path[-len(headings):]] == headings
            and _matches(parent.content, evidence.matches)
        ]
        items.append({
            "id": evidence.id,
            "pdf_page": evidence.page,
            "pdf_match": pdf_matches[evidence.id],
            "section_path": evidence.section_path,
            "matching_parent_ids": matched,
        })
    supporting_ids = {parent_id for item in items for parent_id in item["matching_parent_ids"]}
    return {
        "case_id": case.id,
        "query": case.query,
        "reference_answer": case.reference_answer,
        "checks": items,
        "parent_hits": [
            {
                "id": str(parent.id), "section_path": parent.section_path,
                **({"content": parent.content} if str(parent.id) in supporting_ids else {}),
            }
            for parent in parents
        ],
        "passed": all(item["pdf_match"] and item["matching_parent_ids"] for item in items),
    }


async def check_candidate_archive(
    artifacts: ClauseArtifactStore,
    candidate: ClauseVersion,
    report: dict,
    *,
    expected_pdf_sha256: str | None = None,
) -> tuple[bytes, bytes]:
    report["stage"] = "archive"
    if not candidate.markdown_object_key or not candidate.markdown_sha256:
        raise CandidateVerificationError("The candidate does not have an archived Markdown baseline.")
    pdf = await to_thread(artifacts.read_bytes, candidate.pdf_object_key)
    markdown = await to_thread(artifacts.read_bytes, candidate.markdown_object_key)
    pdf_hash = sha256(pdf).hexdigest()
    markdown_hash = sha256(markdown).hexdigest()
    report["archive"] = {
        "pdf_key": candidate.pdf_object_key,
        "pdf_sha256": pdf_hash,
        "pdf_matches_record": pdf_hash == candidate.pdf_sha256,
        "markdown_key": candidate.markdown_object_key,
        "markdown_sha256": markdown_hash,
        "markdown_matches_record": markdown_hash == candidate.markdown_sha256,
    }
    if expected_pdf_sha256 is not None:
        report["archive"]["pdf_matches_case_fixture"] = pdf_hash == expected_pdf_sha256
    if pdf_hash != candidate.pdf_sha256 or markdown_hash != candidate.markdown_sha256:
        raise CandidateVerificationError("Archived artifact hashes do not match the candidate.")
    if expected_pdf_sha256 is not None and pdf_hash != expected_pdf_sha256:
        raise CandidateVerificationError("Archived PDF hash does not match the case fixture.")
    return pdf, markdown


async def check_candidate_inventory(
    session: AsyncSession,
    vectors: MilvusClient,
    candidate: ClauseVersion,
    markdown: bytes,
    report: dict,
) -> tuple[dict[str, ParentChunk], dict[str, dict]]:
    report["stage"] = "inventory"
    product_id, version_id = candidate.product_id, candidate.id
    clause_name = await session.scalar(select(Product.clause_name).where(Product.id == product_id))
    expected_parents, expected_children = split_clause_markdown(
        markdown.decode("utf-8-sig"), product_id, clause_name, version_id=version_id,
    )
    actual_parents = (await session.scalars(select(ParentChunk).where(
        ParentChunk.product_id == product_id, ParentChunk.version_id == version_id,
    ))).all()
    actual_children = await to_thread(_child_inventory, vectors, version_id)
    parent_by_id = {str(parent.id): parent for parent in actual_parents}
    child_by_id = {child["pk"]: child for child in actual_children}
    expected_by_id = {
        child.metadata["pk"]: {**child.metadata, "text": child.page_content}
        for child in expected_children
    }
    parent_report = _inventory_difference(
        _parent_values(expected_parents), _parent_values(actual_parents), len(actual_parents),
    )
    child_report = _inventory_difference(
        expected_by_id,
        {key: {field: child[field] for field in _CHILD_FIELDS} for key, child in child_by_id.items()},
        len(actual_children),
    )
    dangling = sorted({child["parent_id"] for child in actual_children} - parent_by_id.keys())
    report["inventory"] = {"parents": parent_report, "children": child_report, "missing_parent_links": dangling}
    if not (expected_parents and expected_children and parent_report["passed"] and child_report["passed"] and not dangling):
        raise CandidateVerificationError("Candidate chunks do not match the archived Markdown and parent links.")
    return parent_by_id, child_by_id


async def verify_candidate(
    sessions: async_sessionmaker[AsyncSession],
    artifacts: ClauseArtifactStore,
    vectors: MilvusClient,
    embeddings: OllamaEmbeddings,
    *,
    product_id: int,
    version_id: UUID,
    fixture: ClauseVerificationFixture,
    report: dict,
) -> None:
    report["stage"] = "version"
    if any(case.product_id != product_id for case in fixture.cases):
        raise CandidateVerificationError("Every case must target the requested product.")

    async with locked_candidate_session(sessions, version_id) as session:
        candidate = await session.scalar(select(ClauseVersion).where(
            ClauseVersion.product_id == product_id, ClauseVersion.id == version_id,
        ))
        if candidate is None:
            raise CandidateVerificationError("No clause version found for the requested product.")
        report["status_before"] = report["status_after"] = candidate.status

        pdf, markdown = await check_candidate_archive(
            artifacts, candidate, report, expected_pdf_sha256=fixture.provenance.pdf_sha256,
        )
        parent_by_id, child_by_id = await check_candidate_inventory(session, vectors, candidate, markdown, report)
        if candidate.status not in {"building", "ready"}:
            raise CandidateVerificationError("Resume the failed build before verification can mark the candidate ready.")

        report["stage"] = "retrieval"
        report["search"] = {"ranker": "gte-rerank-v2", "consistency": "Strong", "top_k": 5, "cases": []}
        pdf_matches = await to_thread(_pdf_evidence, pdf, fixture.cases)
        for case in fixture.cases:
            dense = await embeddings.aembed_query(case.query)
            parent_ids = await to_thread(_search_parent_ids, vectors, dense, case, version_id, child_by_id)
            report["search"]["cases"].append(_case_evidence(
                case, [parent_by_id[parent_id] for parent_id in parent_ids], pdf_matches,
            ))
        if not all(result["passed"] for result in report["search"]["cases"]):
            raise CandidateVerificationError("Some expected evidence was absent from the PDF page or retrieved parents.")

        report["stage"] = "ready"
        if candidate.status == "building":
            candidate.status = "ready"
            await session.commit()
        report["status_after"] = "ready"
