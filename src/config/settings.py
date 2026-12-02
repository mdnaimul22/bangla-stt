from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .paths import PROJECT_ROOT


class Settings(BaseSettings):
    PROJECT_NAME: str = "Whisper STT Service"
    VERSION: str = "1.0.0"
    ENV: str = Field(default="development", validation_alias="APP_ENV")

    RAW_LOG_DIR: str = Field(default="logs", validation_alias="LOG_DIR")
    RAW_DATA_DIR: str = Field(default="data", validation_alias="DATA_DIR")
    RAW_MODEL_DIR: str = Field(default="data/models", validation_alias="MODEL_CACHE_DIR")

    API_HOST: str = Field(default="0.0.0.0", validation_alias="API_HOST")
    API_PORT: int = Field(default=8020, validation_alias="API_PORT")
    API_RELOAD: bool = Field(default=False, validation_alias="API_RELOAD")

    API_KEY: str = Field(default="sk-whisper-bn-secret", validation_alias="API_KEY")

    DEFAULT_MODEL: str = Field(default="shhossain/whisper-base-bn", validation_alias="DEFAULT_MODEL")
    DEFAULT_LANGUAGE: str = Field(default="bn", validation_alias="DEFAULT_LANGUAGE")
    NOISE_REDUCTION_DEFAULT: bool = Field(default=True, validation_alias="NOISE_REDUCTION_DEFAULT")
    MAX_CHUNK_SECONDS: float = Field(default=28.0, validation_alias="MAX_CHUNK_SECONDS")
    HF_DEACTIVATE_ASYNC_LOAD: bool = Field(default=True, validation_alias="HF_DEACTIVATE_ASYNC_LOAD")

    PUBLIC_URL: str = Field(default="", validation_alias="PUBLIC_URL")
    TAILSCALE_FUNNEL_PORT: int = Field(default=10000, validation_alias="TAILSCALE_FUNNEL_PORT")
    ENABLE_TAILSCALE: bool = Field(default=False, validation_alias="ENABLE_TAILSCALE")

    def _resolve(self, val: str) -> Path:
        val = val.strip()
        if val.startswith("/."):
            val = "~/" + val[2:] if val.startswith("/./") else "~/" + val[1:]
        if val.startswith(".") and not val.startswith("./") and not val.startswith("../"):
            val = "~/" + val
        p = Path(val).expanduser()
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def LOG_DIR(self) -> Path:
        return self._resolve(self.RAW_LOG_DIR)

    @property
    def DATA_DIR(self) -> Path:
        return self._resolve(self.RAW_DATA_DIR)

    @property
    def model_cache_dir(self) -> Path:
        return self._resolve(self.RAW_MODEL_DIR)

    @property
    def is_production(self) -> bool:
        return self.ENV.lower() == "production"

    @property
    def is_development(self) -> bool:
        return self.ENV.lower() == "development"

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


Settings = Settings()