"""Web app settings, from environment variables prefixed with ``FERMENT_``."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FERMENT_", env_file=".env", extra="ignore")

    # Uploaded videos, analysis jobs and their results.
    data_dir: str = "data"
    max_upload_mb: int = Field(2048, gt=0)
    # Analyses running at the same time (each uses about one CPU core).
    workers: int = Field(1, ge=1, le=16)
    # Default URL proposed for the "remote engine" detector.
    engine_url: str = "http://localhost:8000"
    # Also serve the detection engine API (/engine/v1/detect, /engine/ui/) with the
    # bubble detector, for single images and other clients.
    mount_engine: bool = True
    cors_origins: Annotated[list[str], NoDecode] = []

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split(cls, value: object) -> object:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
