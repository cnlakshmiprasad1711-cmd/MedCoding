"""
Configuration Management
Environment-based settings for production deployment
"""

from pydantic_settings import BaseSettings
from typing import Optional, List
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings with environment variable support"""

    # Application
    APP_NAME: str = "Medical Coding RAG"
    DEBUG: bool = False
    VERSION: str = "1.0.0"

    # CORS
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:3001",
    ]

    # Database
    DATABASE_URL: str = "sqlite:///./medical_coding.db"
    # For PostgreSQL: "postgresql://user:password@localhost/medical_coding"

    # Vector Database
    VECTOR_DB_TYPE: str = "chromadb"  # chromadb, faiss, pinecone
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"

    # Embedding Model
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    # For medical-specific: "pritamdeka/S-PubMedBert-MS-MARCO"
    EMBEDDING_DIMENSION: int = 384

    # LLM Configuration
    LLM_PROVIDER: str = "tinyllama"  # tinyllama, openai, gemini

    # TinyLlama
    TINYLLAMA_MODEL: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    TINYLLAMA_MAX_LENGTH: int = 2048
    TINYLLAMA_TEMPERATURE: float = 0.1

    # OpenAI
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4-turbo-preview"
    OPENAI_TEMPERATURE: float = 0.1

    # Gemini
    GEMINI_API_KEY: Optional[str] = "AIzaSyBxgLyWRX-YUqcgf6RAzQxgxXMqNDuGAaY"
    GEMINI_MODEL: str = "models/gemini-2.5-flash-lite"

    # Retrieval Settings
    TOP_K_RETRIEVAL: int = 10
    RERANK_TOP_K: int = 5
    CONFIDENCE_THRESHOLD: float = 0.75

    # Medical Code Databases
    ICD10_DATA_PATH: str = "./data/icd10cm_codes.csv"
    CPT_DATA_PATH: str = "./data/cpt_codes.csv"
    HCPCS_DATA_PATH: str = "./data/hcpcs_codes.csv"

    # File Upload
    MAX_UPLOAD_SIZE: int = 10 * 1024 * 1024  # 10MB
    ALLOWED_EXTENSIONS: List[str] = [".pdf", ".docx", ".txt"]
    UPLOAD_DIR: str = "./data/uploads"

    # Audit
    AUDIT_EXPORT_DIR: str = "./data/exports"

    # Security
    SECRET_KEY: str = "your-secret-key-change-in-production"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()


settings = get_settings()
