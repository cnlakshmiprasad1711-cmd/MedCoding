"""
SQLAlchemy Database Models
Schema for EHR records, coding results, and audit trail
"""

from sqlalchemy import (
    Column,
    String,
    Integer,
    Text,
    DateTime,
    Float,
    ForeignKey,
    JSON,
)
from sqlalchemy.orm import relationship
from datetime import datetime
import uuid

from .connection import Base


def generate_uuid():
    """Generate UUID for primary keys"""
    return str(uuid.uuid4())


class EHRRecord(Base):
    """Electronic Health Record document storage"""

    __tablename__ = "ehr_records"

    id = Column(String, primary_key=True, default=generate_uuid)
    filename = Column(String, nullable=False)
    original_format = Column(String)  # pdf, docx, txt
    extracted_text = Column(Text, nullable=False)
    raw_content = Column(Text)  # Store original if needed
    file_size = Column(Integer)
    upload_timestamp = Column(DateTime, default=datetime.utcnow)
    processing_status = Column(
        String, default="pending"
    )  # pending, processed, error
    doc_metadata = Column(
        JSON
    )  # Store additional document metadata (renamed from `metadata`)

    # Relationships
    coding_results = relationship(
        "CodingResult",
        back_populates="ehr_record",
        cascade="all, delete-orphan",
    )

    def __repr__(self):
        return f"<EHRRecord(id={self.id}, filename={self.filename})>"


class CodingResult(Base):
    """Medical coding analysis results"""

    __tablename__ = "coding_results"

    id = Column(String, primary_key=True, default=generate_uuid)
    ehr_id = Column(String, ForeignKey("ehr_records.id"), nullable=False)

    # Retrieved codes (from RAG)
    retrieved_codes = Column(JSON, nullable=False)  # List of code objects

    # User-confirmed codes
    confirmed_codes = Column(JSON)  # List of confirmed code IDs
    rejected_codes = Column(JSON)  # List of rejected code IDs
    edited_codes = Column(JSON)  # List of user-edited codes

    # Metadata
    analysis_timestamp = Column(DateTime, default=datetime.utcnow)
    confirmation_timestamp = Column(DateTime)
    user_id = Column(String)  # Who confirmed the codes
    status = Column(String, default="pending")  # pending, confirmed, rejected

    # Quality metrics
    average_confidence = Column(Float)
    low_confidence_count = Column(Integer, default=0)
    rule_violations = Column(JSON)  # Track Excludes1/Excludes2 violations

    # LLM details
    llm_provider = Column(String)
    llm_model = Column(String)
    processing_time_ms = Column(Integer)

    # Relationships
    ehr_record = relationship("EHRRecord", back_populates="coding_results")

    def __repr__(self):
        return f"<CodingResult(id={self.id}, ehr_id={self.ehr_id})>"


class AuditLog(Base):
    """Audit trail for compliance and tracking"""

    __tablename__ = "audit_logs"

    id = Column(String, primary_key=True, default=generate_uuid)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Reference data
    ehr_id = Column(String, ForeignKey("ehr_records.id"))
    coding_result_id = Column(String, ForeignKey("coding_results.id"))

    # Action details
    action_type = Column(
        String, nullable=False
    )  # upload, analyze, confirm, edit, export
    user_id = Column(String)
    user_action = Column(String)  # What the user did

    # Data snapshot
    filename = Column(String)
    retrieved_codes_snapshot = Column(JSON)
    confirmed_codes_snapshot = Column(JSON)

    # System info
    ip_address = Column(String)
    user_agent = Column(String)

    def __repr__(self):
        return f"<AuditLog(id={self.id}, action={self.action_type})>"


class MedicalCodeCache(Base):
    """Cache for medical codes to improve retrieval performance"""

    __tablename__ = "medical_code_cache"

    id = Column(String, primary_key=True, default=generate_uuid)
    code = Column(String, nullable=False, unique=True, index=True)
    code_system = Column(
        String, nullable=False, index=True
    )  # ICD-10-CM, CPT, HCPCS
    description = Column(Text, nullable=False)
    chapter = Column(String)
    category = Column(String)
    subcategory = Column(String)

    # Metadata for filtering
    laterality = Column(String)  # left, right, bilateral, N/A
    age_group = Column(String)  # pediatric, adult, geriatric
    gender_specific = Column(String)  # male, female, N/A

    # Rules
    includes = Column(JSON)  # List of included conditions
    excludes1 = Column(JSON)  # Cannot be coded together
    excludes2 = Column(JSON)  # Not included here but can be coded separately

    # Versioning
    code_version = Column(String, default="2024")
    effective_date = Column(DateTime)
    last_updated = Column(DateTime, default=datetime.utcnow)

    # Embedding for vector search
    embedding_id = Column(String)  # Reference to vector DB

    def __repr__(self):
        return (
            f"<MedicalCodeCache(code={self.code}, system={self.code_system})>"
        )
