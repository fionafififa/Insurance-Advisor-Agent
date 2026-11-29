"""Schema for clause vectors addressed by product and version."""

import json
from uuid import UUID

from pymilvus import AnnSearchRequest, CollectionSchema, DataType, Function, FunctionType, MilvusClient
from pymilvus.client.types import LoadState


CLAUSE_VERSION_COLLECTION = "insurance_clause_versions"
_UUID_LENGTH = 36
_EMBEDDING_DIMENSIONS = 1024
_TEXT_MAX_BYTES = 65535
_ANALYZER = {"type": "chinese"}

_FIELDS = (
    ("pk", DataType.VARCHAR, {"max_length": _UUID_LENGTH}),
    ("product_id", DataType.INT64, {}),
    ("version_id", DataType.VARCHAR, {"max_length": _UUID_LENGTH}),
    ("parent_id", DataType.VARCHAR, {"max_length": _UUID_LENGTH}),
    ("text", DataType.VARCHAR, {"max_length": _TEXT_MAX_BYTES}),
    ("dense", DataType.FLOAT_VECTOR, {"dim": _EMBEDDING_DIMENSIONS}),
    ("sparse", DataType.SPARSE_FLOAT_VECTOR, {}),
)
_INDEXES = {
    "dense": {"index_type": "AUTOINDEX", "metric_type": "L2"},
    "sparse": {"index_type": "AUTOINDEX", "metric_type": "BM25"},
    "product_id": {"index_type": "INVERTED"},
    "version_id": {"index_type": "INVERTED"},
}


class ClauseCollectionSchemaError(RuntimeError):
    """The selected collection has a schema incompatible with versioned clauses."""


def clause_version_search_requests(
    query: str, dense: list[float], product_id: int, version_id: UUID, *, fetch_k: int,
) -> list[AnnSearchRequest]:
    scope = f'product_id == {product_id} and version_id == "{version_id}"'
    return [
        AnnSearchRequest([dense], "dense", {"metric_type": "L2"}, fetch_k, expr=scope),
        AnnSearchRequest([query], "sparse", {"metric_type": "BM25"}, fetch_k, expr=scope),
    ]


def _collection_schema() -> CollectionSchema:
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    for name, dtype, params in _FIELDS:
        options = params.copy()
        if name == "pk":
            options["is_primary"] = True
        if name == "text":
            options.update(enable_analyzer=True, analyzer_params=_ANALYZER)
        schema.add_field(name, dtype, **options)

    schema.add_function(
        Function(
            name="clause_bm25",
            function_type=FunctionType.BM25,
            input_field_names=["text"],
            output_field_names=["sparse"],
        )
    )
    return schema


def _validate_schema(description: dict) -> None:
    if description["auto_id"] or description["enable_dynamic_field"]:
        raise ClauseCollectionSchemaError("Expected explicit primary keys and fixed fields.")

    fields = {field["name"]: field for field in description["fields"]}
    if fields.keys() != {name for name, _, _ in _FIELDS}:
        raise ClauseCollectionSchemaError("Unexpected set of fields.")

    for name, dtype, params in _FIELDS:
        field = fields[name]
        if (
            field["type"] != dtype
            or field.get("nullable", False)
            or field.get("is_primary", False) != (name == "pk")
            or any(field["params"].get(key) != value for key, value in params.items())
        ):
            raise ClauseCollectionSchemaError(f"Incompatible field {name!r}.")

    params = fields["text"]["params"]
    analyzer = params.get("analyzer_params", {})
    if isinstance(analyzer, str):
        analyzer = json.loads(analyzer)
    if analyzer != _ANALYZER or str(params.get("enable_analyzer")).lower() != "true":
        raise ClauseCollectionSchemaError("Expected the Chinese analyzer on 'text'.")

    functions = description.get("functions", [])
    if len(functions) != 1 or (
        functions[0]["type"],
        functions[0]["input_field_names"],
        functions[0]["output_field_names"],
    ) != (FunctionType.BM25, ["text"], ["sparse"]):
        raise ClauseCollectionSchemaError("Expected BM25 from 'text' to 'sparse'.")


def ensure_clause_collection(client: MilvusClient, *, timeout: float = 60.0) -> bool:
    """Provision the versioned collection in the client's database. Return whether it was created."""
    name = CLAUSE_VERSION_COLLECTION
    created = not client.has_collection(name, timeout=timeout)
    if created:
        client.create_collection(name, schema=_collection_schema(), timeout=timeout)

    _validate_schema(client.describe_collection(name, timeout=timeout))

    existing_indexes = {}
    for index_name in client.list_indexes(name, timeout=timeout):
        index = client.describe_index(name, index_name, timeout=timeout)
        existing_indexes[index["field_name"]] = index

    missing_indexes = client.prepare_index_params()
    for field_name, expected in _INDEXES.items():
        index = existing_indexes.get(field_name)
        if index is None:
            missing_indexes.add_index(field_name=field_name, **expected)
        elif any(index.get(key) != value for key, value in expected.items()):
            raise ClauseCollectionSchemaError(f"Incompatible index on {field_name!r}.")

    if missing_indexes:
        client.create_index(name, missing_indexes, timeout=timeout)
    if client.get_load_state(name, timeout=timeout)["state"] != LoadState.Loaded:
        client.load_collection(name, timeout=timeout)

    return created
