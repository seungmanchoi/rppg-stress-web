from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RPPG_", env_file=None, extra="ignore")

    duration_s: float = 30.0
    target_fps: int = 30
    min_acceptable_fps: int = 24
    sqi_floor: float = 0.3
    face_lost_grace_s: float = 5.0
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:5174"]


settings = Settings()
