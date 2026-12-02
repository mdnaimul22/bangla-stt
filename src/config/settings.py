from pathlib import Path

from pydantic import Field, model_validator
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

    SYSTEM_CONFIG_FILE: str = Field(default="env/.system", validation_alias="SYSTEM_CONFIG_FILE")
    SYSTEM_TELEMETRY_POLL_INTERVAL_SEC: float = Field(default=2.0, ge=0.5, le=30.0, validation_alias="SYSTEM_TELEMETRY_POLL_INTERVAL_SEC")
    SYSTEM_TELEMETRY_CACHE_TTL_SEC: float = Field(default=2.0, ge=0.5, le=30.0, validation_alias="SYSTEM_TELEMETRY_CACHE_TTL_SEC")
    SYSTEM_HEARTBEAT_INTERVAL_SEC: float = Field(default=60.0, ge=5.0, le=600.0, validation_alias="SYSTEM_HEARTBEAT_INTERVAL_SEC")
    SYSTEM_REAPER_INTERVAL_SEC: float = Field(default=30.0, ge=1.0, le=300.0, validation_alias="SYSTEM_REAPER_INTERVAL_SEC")
    SYSTEM_DEFAULT_LEASE_TTL_SEC: float = Field(default=300.0, ge=10.0, validation_alias="SYSTEM_DEFAULT_LEASE_TTL_SEC")
    SYSTEM_CPU_EWMA_ALPHA: float = Field(default=0.4, gt=0.0, le=1.0, validation_alias="SYSTEM_CPU_EWMA_ALPHA")
    SYSTEM_LOAD_RECOVERY_STREAK: int = Field(default=3, ge=1, le=20, validation_alias="SYSTEM_LOAD_RECOVERY_STREAK")
    SYSTEM_LOAD_HYSTERESIS_PCT: float = Field(default=5.0, ge=0.0, le=20.0, validation_alias="SYSTEM_LOAD_HYSTERESIS_PCT")

    SYSTEM_MAX_CPU_USAGE_PERCENT: float = Field(default=90.0, ge=10.0, le=100.0, validation_alias="SYSTEM_MAX_CPU_USAGE_PERCENT")
    SYSTEM_RESERVED_CPU_CORES: int = Field(default=1, ge=0, validation_alias="SYSTEM_RESERVED_CPU_CORES")
    SYSTEM_MAX_RAM_USAGE_PERCENT: float = Field(default=90.0, ge=20.0, le=98.0, validation_alias="SYSTEM_MAX_RAM_USAGE_PERCENT")
    SYSTEM_MIN_FREE_RAM_MB: int = Field(default=1024, ge=128, validation_alias="SYSTEM_MIN_FREE_RAM_MB")

    SYSTEM_CPU_ELEVATED_PCT: float = Field(default=75.0, ge=10.0, le=99.0, validation_alias="SYSTEM_CPU_ELEVATED_PCT")
    SYSTEM_CPU_CRITICAL_PCT: float = Field(default=88.0, ge=10.0, le=99.5, validation_alias="SYSTEM_CPU_CRITICAL_PCT")
    SYSTEM_CPU_EMERGENCY_PCT: float = Field(default=95.0, ge=10.0, le=100.0, validation_alias="SYSTEM_CPU_EMERGENCY_PCT")
    SYSTEM_RAM_ELEVATED_PCT: float = Field(default=80.0, ge=10.0, le=99.0, validation_alias="SYSTEM_RAM_ELEVATED_PCT")
    SYSTEM_RAM_CRITICAL_PCT: float = Field(default=90.0, ge=10.0, le=99.5, validation_alias="SYSTEM_RAM_CRITICAL_PCT")
    SYSTEM_RAM_EMERGENCY_PCT: float = Field(default=95.0, ge=10.0, le=100.0, validation_alias="SYSTEM_RAM_EMERGENCY_PCT")
    SYSTEM_RAM_ELEVATED_FREE_MB: int = Field(default=1536, ge=64, validation_alias="SYSTEM_RAM_ELEVATED_FREE_MB")
    SYSTEM_RAM_CRITICAL_FREE_MB: int = Field(default=768, ge=64, validation_alias="SYSTEM_RAM_CRITICAL_FREE_MB")
    SYSTEM_RAM_EMERGENCY_FREE_MB: int = Field(default=384, ge=64, validation_alias="SYSTEM_RAM_EMERGENCY_FREE_MB")

    SYSTEM_GPU_ENABLED: bool = Field(default=True, validation_alias="SYSTEM_GPU_ENABLED")
    SYSTEM_GPU_LIB_DIRS: str = Field(default="/usr/lib/wsl/lib", validation_alias="SYSTEM_GPU_LIB_DIRS")
    SYSTEM_GPU_DRM_DEVICE: str = Field(default="/dev/dri/renderD128", validation_alias="SYSTEM_GPU_DRM_DEVICE")
    SYSTEM_GPU_PROBE_TIMEOUT_SEC: float = Field(default=2.0, ge=0.5, le=10.0, validation_alias="SYSTEM_GPU_PROBE_TIMEOUT_SEC")
    SYSTEM_GPU_MAX_VRAM_USAGE_PERCENT: float = Field(default=95.0, ge=20.0, le=99.0, validation_alias="SYSTEM_GPU_MAX_VRAM_USAGE_PERCENT")
    SYSTEM_GPU_MIN_FREE_VRAM_MB: int = Field(default=256, ge=64, validation_alias="SYSTEM_GPU_MIN_FREE_VRAM_MB")
    SYSTEM_GPU_MAX_TEMP_C: int = Field(default=83, ge=50, le=95, validation_alias="SYSTEM_GPU_MAX_TEMP_C")
    SYSTEM_GPU_MAX_UTIL_PERCENT: float = Field(default=95.0, ge=50.0, le=100.0, validation_alias="SYSTEM_GPU_MAX_UTIL_PERCENT")
    SYSTEM_GPU_MAX_SESSIONS: int = Field(default=2, ge=1, le=16, validation_alias="SYSTEM_GPU_MAX_SESSIONS")
    SYSTEM_GPU_HOST_CPU_THREADS: int = Field(default=2, ge=1, le=8, validation_alias="SYSTEM_GPU_HOST_CPU_THREADS")
    SYSTEM_GPU_DEFAULT_VRAM_MB: int = Field(default=512, ge=128, validation_alias="SYSTEM_GPU_DEFAULT_VRAM_MB")
    SYSTEM_GPU_ML_VRAM_MB: int = Field(default=256, ge=64, validation_alias="SYSTEM_GPU_ML_VRAM_MB")

    SYSTEM_MAX_COMPUTE_SLOTS: int = Field(default=4, ge=1, validation_alias="SYSTEM_MAX_COMPUTE_SLOTS")
    SYSTEM_MAX_IO_SLOTS: int = Field(default=4, ge=1, validation_alias="SYSTEM_MAX_IO_SLOTS")
    SYSTEM_MAX_AUDIO_SLOTS: int = Field(default=4, ge=1, validation_alias="SYSTEM_MAX_AUDIO_SLOTS")
    SYSTEM_MAX_ML_SLOTS: int = Field(default=1, ge=1, validation_alias="SYSTEM_MAX_ML_SLOTS")
    SYSTEM_COMPUTE_MAX_THREADS: int = Field(default=8, ge=1, validation_alias="SYSTEM_COMPUTE_MAX_THREADS")
    SYSTEM_TIER_GUEST_CPU_RATIO: float = Field(default=0.50, gt=0.0, le=1.0, validation_alias="SYSTEM_TIER_GUEST_CPU_RATIO")
    SYSTEM_TIER_REGISTERED_CPU_RATIO: float = Field(default=0.75, gt=0.0, le=1.0, validation_alias="SYSTEM_TIER_REGISTERED_CPU_RATIO")
    SYSTEM_TIER_PREMIUM_CPU_RATIO: float = Field(default=1.00, gt=0.0, le=1.0, validation_alias="SYSTEM_TIER_PREMIUM_CPU_RATIO")
    SYSTEM_TIER_GUEST_RAM_MB: int = Field(default=256, ge=64, validation_alias="SYSTEM_TIER_GUEST_RAM_MB")
    SYSTEM_TIER_REGISTERED_RAM_MB: int = Field(default=512, ge=64, validation_alias="SYSTEM_TIER_REGISTERED_RAM_MB")
    SYSTEM_TIER_PREMIUM_RAM_MB: int = Field(default=2048, ge=64, validation_alias="SYSTEM_TIER_PREMIUM_RAM_MB")
    SYSTEM_GPU_ALLOWED_TIERS: str = Field(default="guest,registered,premium", validation_alias="SYSTEM_GPU_ALLOWED_TIERS")

    SYSTEM_BREAKER_FAILURE_THRESHOLD: int = Field(default=3, ge=1, validation_alias="SYSTEM_BREAKER_FAILURE_THRESHOLD")
    SYSTEM_BREAKER_COOLDOWN_SEC: float = Field(default=600.0, ge=1.0, validation_alias="SYSTEM_BREAKER_COOLDOWN_SEC")
    SYSTEM_BREAKER_HALF_OPEN_TIMEOUT_SEC: float = Field(default=15.0, ge=1.0, validation_alias="SYSTEM_BREAKER_HALF_OPEN_TIMEOUT_SEC")

    @model_validator(mode="after")
    def validate_system_thresholds(self) -> "Settings":
        if not (self.SYSTEM_CPU_ELEVATED_PCT < self.SYSTEM_CPU_CRITICAL_PCT < self.SYSTEM_CPU_EMERGENCY_PCT):
            raise ValueError("CPU pressure thresholds must strictly ascend (ELEVATED < CRITICAL < EMERGENCY)")
        if not (self.SYSTEM_RAM_ELEVATED_PCT < self.SYSTEM_RAM_CRITICAL_PCT < self.SYSTEM_RAM_EMERGENCY_PCT):
            raise ValueError("RAM pressure thresholds must strictly ascend (ELEVATED < CRITICAL < EMERGENCY)")
        if not (self.SYSTEM_RAM_ELEVATED_FREE_MB > self.SYSTEM_RAM_CRITICAL_FREE_MB > self.SYSTEM_RAM_EMERGENCY_FREE_MB):
            raise ValueError("RAM free floors must strictly descend (ELEVATED > CRITICAL > EMERGENCY)")
        return self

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
        env_file=(
            str(PROJECT_ROOT / ".env"),
            str(PROJECT_ROOT / "env" / ".system"),
        ),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


Settings = Settings()
