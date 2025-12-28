"""
Pydantic schemas for request/response validation
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


# -----------------------------
# Code Result Schemas
# -----------------------------
class CodeResult(BaseModel):
    code: str
    description: str
    confidence: Optional[float] = None  # Optional confidence score


# -----------------------------
# EHR Schemas
# -----------------------------
class EHRUploadResponse(BaseModel):
    """Response for EHR upload"""

    ehr_id: str
    filename: str
    extracted_text: str
    metadata: Dict[str, Any]
    status: str


class EHRTextInput(BaseModel):
    """Schema for pasted text input"""

    text: str = Field(..., min_length=10, description="Clinical text")
    filename: Optional[str] = Field(
        default="pasted_text.txt", description="Optional filename"
    )


class EHREntryResponse(BaseModel):
    """Schema for fetching EHR record"""

    ehr_id: str
    filename: str
    extracted_text: str
    metadata: Dict[str, Any]
    upload_timestamp: datetime
    status: str


# -----------------------------
# Coding Schemas
# -----------------------------
class CodeSuggestion(BaseModel):
    """Individual code suggestion"""

    code: str
    code_system: str
    description: str
    evidence: Optional[str] = None
    source: Optional[str] = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: Optional[str] = None
    chapter: Optional[str] = None
    category: Optional[str] = None


class CodingAnalyzeRequest(BaseModel):
    """Request for code analysis"""

    ehr_id: str
    text: Optional[str] = None  # Override extracted text if needed
    code_systems: Optional[List[str]] = Field(
        default=["ICD-10-CM", "CPT", "HCPCS"]
    )
    confidence_threshold: Optional[float] = Field(default=0.75, ge=0.0, le=1.0)


class CodingAnalyzeResponse(BaseModel):
    """Response for code analysis"""

    ehr_id: str
    suggested_codes: List[CodeSuggestion]
    low_confidence_codes: List[CodeSuggestion]
    rule_violations: Dict[str, List[Dict[str, Any]]]
    average_confidence: float
    processing_time_ms: int
    llm_provider: str
    llm_model: str


class CodeConfirmation(BaseModel):
    """Code confirmation from user"""

    code: str
    action: str = Field(..., pattern="^(confirm|edit|reject)$")
    edited_description: Optional[str] = None
    notes: Optional[str] = None


class CodingConfirmRequest(BaseModel):
    """Request for confirming codes"""

    ehr_id: str
    coding_result_id: Optional[str] = None
    confirmations: List[CodeConfirmation]
    user_id: Optional[str] = Field(default="system")


class CodingConfirmResponse(BaseModel):
    """Response for code confirmation"""

    coding_result_id: str
    confirmed_count: int
    rejected_count: int
    edited_count: int
    status: str


# -----------------------------
# Audit Schemas
# -----------------------------
class AuditEntry(BaseModel):
    """Audit log entry"""

    timestamp: datetime
    file_name: str
    retrieved_codes: List[str]
    confirmed_codes: List[str]
    user_id: str
    status: str
    ehr_id: str
    coding_result_id: Optional[str] = None


class AuditExportResponse(BaseModel):
    """Response for audit export"""

    export_path: str
    record_count: int
    export_timestamp: datetime


# -----------------------------
# Preprocessing Schemas
# -----------------------------
class PreprocessingResponse(BaseModel):
    """Response for text preprocessing"""

    cleaned_text: str
    sections: List[Dict[str, str]]
    entities: Dict[str, List[str]]
    status: str
