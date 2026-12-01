"""
app/config.py

Central configuration for the Multi-Agent Document Query System.

This module contains only application-wide configuration values.
No database connections or business logic should be placed here.
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application configuration loaded from environment variables.

    Environment variables can be stored in a .env file.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ==========================================================
    # Application
    # ==========================================================

    APP_NAME: str = "Multi-Agent Document Query System"
    APP_VERSION: str = "1.0.0"
    APP_DEBUG: bool = Field(default=False, validation_alias="APP_DEBUG")

    @property
    def DEBUG(self) -> bool:
        return self.APP_DEBUG


    # ==========================================================
    # Upload Limits
    # ==========================================================

    MAX_FILES_PER_SESSION: int = Field(default=5, ge=1)
    MAX_FILE_SIZE_MB: int = Field(default=20, ge=1)
    MAX_TABLE_ROWS: int = Field(default=5000, ge=1)

    # ==========================================================
    # Supported File Types
    # ==========================================================

    SUPPORTED_DOCUMENT_EXTENSIONS: tuple[str, ...] = (
        ".pdf",
        ".pptx",
        ".docx",
        ".html",
        ".xml",
        ".csv",
        ".xls",
        ".xlsx",
        ".las",
    )

    # ==========================================================
    # Paths
    # ==========================================================

    PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

    DATA_DIR: Path = PROJECT_ROOT / "data"
    TEMP_DIR: Path = PROJECT_ROOT / "temp"
    UPLOAD_DIR: Path = PROJECT_ROOT / "uploads"

    # ==========================================================
    # PostgreSQL
    # ==========================================================

    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "document_query"
    POSTGRES_USER: str = "app_user"
    POSTGRES_PASSWORD: str = "app_password"

    POSTGRES_CONNECT_TIMEOUT_SECONDS: int = Field(default=10, ge=1)
    POSTGRES_POOL_MIN_SIZE: int = Field(default=1, ge=1)
    POSTGRES_POOL_MAX_SIZE: int = Field(default=5, ge=1)
    POSTGRES_POOL_TIMEOUT_SECONDS: float = Field(default=10.0, gt=0)

    # ==========================================================
    # Ollama
    # ==========================================================

    OLLAMA_BASE_URL: str = Field(default="http://localhost:11434", validation_alias="OLLAMA_BASE_URL")
    CHAT_MODEL: str = Field(default="llama3.2:3b", validation_alias="CHAT_MODEL")
    GROQ_API_KEY: str = Field(default="", validation_alias="GROQ_API_KEY")
    GROQ_API_KEY_2: str = Field(default="", repr=False)
    GROQ_API_KEY_3: str = Field(default="", repr=False)
    GROQ_API_KEY_4: str = Field(default="", repr=False)
    GROQ_API_KEY_5: str = Field(default="", repr=False)
    GROQ_CHAT_MODEL: str = Field(default="qwen/qwen3.8-27b", validation_alias="GROQ_CHAT_MODEL")
    EMBEDDING_MODEL: str = Field(default="nomic-embed-text:v1.5", validation_alias="EMBEDDING_MODEL")
    EMBEDDING_DIMENSION: int = Field(default=768, ge=1)
    SYNTHESIS_MODE: str = Field(default="llm", pattern="^(llm|deterministic)$")

    # ==========================================================
    # Chunking & Retrieval
    # ==========================================================

    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    RETRIEVAL_MINIMUM_SCORE: float = Field(default=0.30, ge=0.0, le=1.0)
    
    # ==========================================================
    # Agent Guardrails
    # ==========================================================
    
    CHAT_HISTORY_TRUNCATION_LIMIT: int = Field(default=1000, ge=0)

    # ==========================================================
    # Parsing
    # ==========================================================

    PDF_TABLE_EXTRACTION: bool = True
    PPT_INCLUDE_NOTES: bool = True
    DOCX_INCLUDE_TABLES: bool = True

    # ==========================================================
    # Health Checks
    # ==========================================================

    ENABLE_HEALTH_CHECKS: bool = True

    # ==========================================================
    # Logging
    # ==========================================================

    LOG_LEVEL: str = Field(default="INFO")


settings = Settings()

# ==========================================================
# Create required directories automatically
# ==========================================================

for directory in (
    settings.DATA_DIR,
    settings.TEMP_DIR,
    settings.UPLOAD_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)


# ==========================================================
# Graph Execution Limits  (charter Section 1.1 "Bounded execution")
# Defined here (not in graph.py) so that agent modules can import
# them without creating a circular dependency on graph.py.
# ==========================================================

MAX_LLM_CALLS: int = 8          # total LLM calls across the entire pipeline
MAX_REFORMULATIONS: int = 2     # document-evidence query reformulation attempts
MAX_SYNTHESIS_REVISIONS: int = 1  # synthesis revision attempts after REVISE
MAX_PLANNER_RESTARTS: int = 1   # planner restart attempts
