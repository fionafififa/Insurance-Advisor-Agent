"""Store the exact PDF and Markdown bytes used to build a clause version."""

from contextlib import closing

import boto3
from botocore.client import BaseClient
from botocore.config import Config
from botocore.exceptions import ClientError
from pydantic import Field, SecretStr
from pydantic_settings import SettingsConfigDict

from app.core.database_config import EnvSettings


class ClauseArtifactSettings(EnvSettings):
    model_config = SettingsConfigDict(hide_input_in_errors=True)

    endpoint_url: str = Field(alias="CLAUSE_MINIO_ENDPOINT_URL", default="http://127.0.0.1:9000")
    access_key: SecretStr = Field(alias="CLAUSE_MINIO_ACCESS_KEY")
    secret_key: SecretStr = Field(alias="CLAUSE_MINIO_SECRET_KEY")


class ArtifactConflictError(RuntimeError):
    """The same object key is already bound to different bytes."""


class ClauseArtifactStore:
    def __init__(self, client: BaseClient, bucket: str) -> None:
        self.client = client
        self.bucket = bucket

    def put_immutable(self, key: str, data: bytes, content_type: str) -> None:
        try:
            self.client.put_object(
                Bucket=self.bucket, Key=key, Body=data, ContentType=content_type, IfNoneMatch="*",
            )
        except ClientError as exc:
            if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
                raise
            if self.read_bytes(key) != data:
                raise ArtifactConflictError(f"Object already contains different bytes: {key}") from exc

    def read_bytes(self, key: str) -> bytes:
        obj = self.client.get_object(Bucket=self.bucket, Key=key)
        with closing(obj["Body"]) as body:
            return body.read()


def create_artifact_store(bucket: str) -> ClauseArtifactStore:
    settings = ClauseArtifactSettings()
    client = boto3.client(
        "s3",
        endpoint_url=settings.endpoint_url,
        aws_access_key_id=settings.access_key.get_secret_value(),
        aws_secret_access_key=settings.secret_key.get_secret_value(),
        region_name="us-east-1",
        config=Config(
            signature_version="s3v4", s3={"addressing_style": "path"},
            connect_timeout=5, read_timeout=45, retries={"mode": "standard", "total_max_attempts": 3},
        ),
    )
    return ClauseArtifactStore(client, bucket)
