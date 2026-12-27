"""One Gemini configuration and the existing local retrieval settings."""
import os
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "storage/chroma_db"


class Settings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True, frozen=True)
    google_api_key: SecretStr = Field(default=SecretStr(""), repr=False, exclude=True)
    gemini_model: Literal["gemini-3.5-flash-lite"] = "gemini-3.5-flash-lite"
    retrieval_top_k: int = Field(default=5, gt=0)
    min_similarity: float = Field(default=0.62, ge=-1, le=1)
    chunk_size: int = Field(default=800, ge=50, le=1500)
    chunk_overlap: int = Field(default=120, ge=0)

    @model_validator(mode="after")
    def check_overlap(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self


def load_settings(path=ROOT / ".env"):
    env = {**dotenv_values(path, interpolate=False), **os.environ}
    values = {key: env[key.upper()] for key in Settings.model_fields if key.upper() in env}
    # Accept the existing three-role .env without silently switching models.
    settings = Settings(**values)
    for role in ("RESEARCH", "ANALYSIS", "REVIEW"):
        if env.get(role + "_PROVIDER", "gemini") != "gemini" or (
            env.get(role + "_MODEL", settings.gemini_model) != settings.gemini_model
        ):
            raise ValueError("Use the same approved Gemini model for every role.")
    return settings
