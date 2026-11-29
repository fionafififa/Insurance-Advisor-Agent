from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Literal

from langchain_milvus import Milvus
from pymilvus import Function, FunctionType

from app.infra.database import AsyncSessionFactory
from .repository import ParentChunkRepository


@dataclass(slots=True)
class RetrievalTiming:
    """One call's timing and retrieval diagnostics. Unexecuted stages stay None."""

    effective_version_ms: float | None = None
    milvus_recall_rerank_ms: float | None = None
    postgres_parent_lookup_ms: float | None = None
    total_ms: float | None = None
    error_stage: str | None = None
    child_count: int | None = None
    unique_parent_count: int | None = None
    parent_count: int | None = None
    ranked_child_parent_ids: tuple[str | None, ...] = ()
    version_id: str | None = None
    release_revision: int | None = None


@contextmanager
def _measure(
    timing: RetrievalTiming | None,
    stage: Literal["total", "effective_version", "milvus_recall_rerank", "postgres_parent_lookup"],
) -> Iterator[None]:
    if timing is None:
        yield
        return

    start = perf_counter_ns()
    try:
        yield
    except BaseException:
        if timing.error_stage is None:
            timing.error_stage = stage
        raise
    finally:
        setattr(timing, f"{stage}_ms", (perf_counter_ns() - start) / 1_000_000)


def create_cross_encoder_ranker(query: str):
    return Function(
        name="dashscope_semantic_ranker",  # ranker名词，唯一即可
        input_field_names=["text"],  # 原始文档字段
        function_type=FunctionType.RERANK,  # ranker类型，这里是固定值
        params={
            "reranker": "model",  # rerank类型，基于模型rerank，也就是cross-encoder
            "provider": "ali",  # rerank模型提供者
            "model_name": "gte-rerank-v2",  # rerank模型名称
            "queries": [query],  # 查询条件
            "max_client_batch_size": 5,  # 向模型发送请求时的批处理限制
        },
    )


class ParentChunkRetriever:

    def __init__(self, vector_store: Milvus):
        self._vector_store = vector_store

    async def retrieve(
        self,
        query: str,
        k: int,
        product_id: int,
        *,
        timing: RetrievalTiming | None = None,
    ):
        with _measure(timing, "total"):
            reranker = create_cross_encoder_ranker(query)
            with _measure(timing, "milvus_recall_rerank"):
                child_chunks = await self._vector_store.asimilarity_search(
                    query,
                    k=k,
                    fetch_k=10,
                    expr=f"product_id == {product_id}",
                    reranker=reranker,
                )

            child_parent_ids = tuple(child.metadata.get("parent_id") for child in child_chunks)
            parent_ids = list(dict.fromkeys(child_parent_ids))
            if timing is not None:
                timing.ranked_child_parent_ids = child_parent_ids
                timing.child_count = len(child_parent_ids)
                timing.unique_parent_count = len(parent_ids)

            if not parent_ids:
                if timing is not None:
                    timing.parent_count = 0
                return []

            with _measure(timing, "postgres_parent_lookup"):
                async with AsyncSessionFactory() as session:
                    repo = ParentChunkRepository(session)
                    parents = await repo.query_by_ids(parent_ids)

            parents_by_id = {str(parent.id): parent for parent in parents}
            if timing is not None:
                timing.parent_count = len(parents_by_id)
            return [parents_by_id.get(parent_id) for parent_id in parent_ids]


