import os
import tomllib
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

BACKEND = Path(__file__).resolve().parents[2]


class ModelConfig(BaseModel):
    provider: Literal["gemini", "groq", "ollama"]
    model: str
    kind: Literal["chat", "embedding"] = "chat"
    rpm: int = Field(gt=0)
    tpm: int = Field(gt=0)
    rpd: int = Field(gt=0)
    tpd: int | None = Field(default=None, gt=0)


class Settings(BaseModel):
    timeout_seconds: float = Field(default=30, gt=0)
    retries: int = Field(default=2, ge=0)
    retry_delay_seconds: float = Field(default=1, ge=0)
    token_overhead: int = Field(default=32, ge=0)


class GatewayConfig(BaseModel):
    settings: Settings = Field(default_factory=Settings)
    models: dict[str, ModelConfig]
    fallbacks: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_fallbacks(self) -> "GatewayConfig":
        for role, alternatives in self.fallbacks.items():
            if role not in self.models:
                raise ValueError(f"Unknown fallback role {role}")
            if self.models[role].kind != "chat" and alternatives:
                raise ValueError("Embedding fallback is not supported")
            for alternative in alternatives:
                if alternative not in self.models or self.models[alternative].kind != "chat":
                    raise ValueError(f"Invalid fallback role {alternative}")
        return self


def load_config(path: Path = BACKEND / "config" / "llm.toml") -> GatewayConfig:
    load_dotenv(BACKEND.parent / ".env", override=False)
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    if os.getenv("OLLAMA_MODEL") and "local_chat" in data["models"]:
        data["models"]["local_chat"]["model"] = os.environ["OLLAMA_MODEL"]
    return GatewayConfig.model_validate(data)
