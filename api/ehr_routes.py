"""
EHR Management Routes
Upload, text input, and preprocessing endpoints
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from sqlalchemy.orm import Session
from fastapi.encoders import jsonable_encoder
import logging
from pathlib import Path
import shutil
from datetime import datetime
import uuid
from typing import Dict

from .schemas import EHRUploadResponse, EHRTextInput, EHREntryResponse
from ..database import get_db, models
from ..services import text_extraction_service, preprocessing_service
from backend.config.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter()


def create_audit_log(
    db: Session, ehr_id: str, action_type: str, user_action: str, filename: str
):
    """Centralized audit log creation"""
    log = models.AuditLog(
        ehr_id=ehr_id,
        action_type=action_type,
        user_action=user_action,
        filename=filename,
    )
    db.add(log)
    db.commit()


@router.post("/upload", response_model=EHRUploadResponse)
async def upload_ehr(
    file: UploadFile = File(...), db: Session = Depends(get_db)
):
    """
    Upload an EHR document (PDF, DOCX, TXT)
    - Validates file format
    - Extracts text content
    - Stores in database
    - Returns extracted text
    """
    try:
        # Validate file extension
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in settings.ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file format. Allowed: {', '.join(settings.ALLOWED_EXTENSIONS)}",
            )

        # Check file size
        file.file.seek(0, 2)  # Seek to end
        file_size = file.file.tell()
        file.file.seek(0)
        if file_size > settings.MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Maximum size: {settings.MAX_UPLOAD_SIZE / 1024 / 1024} MB",
            )

        # Generate unique ID and save file
        ehr_id = str(uuid.uuid4())
        Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
        file_path = Path(settings.UPLOAD_DIR) / f"{ehr_id}{file_ext}"

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        logger.info(f"File saved: {file_path}")

        # Extract text
        extraction_result = await text_extraction_service.extract_text(
            str(file_path), file_ext.lstrip(".")
        )
        if extraction_result["status"] != "success":
            raise HTTPException(
                status_code=500,
                detail=f"Text extraction failed: {extraction_result.get('error', 'Unknown error')}",
            )

        extracted_text = extraction_result["extracted_text"]
        metadata: Dict = extraction_result.get("metadata", {})

        # Save EHR record
        ehr_record = models.EHRRecord(
            id=ehr_id,
            filename=file.filename,
            original_format=file_ext.lstrip("."),
            extracted_text=extracted_text,
            file_size=file_size,
            processing_status="processed",
            doc_metadata=metadata,
        )
        db.add(ehr_record)
        db.commit()
        db.refresh(ehr_record)

        create_audit_log(
            db,
            ehr_id,
            action_type="upload",
            user_action="Uploaded EHR document",
            filename=file.filename,
        )

        return EHRUploadResponse(
            ehr_id=ehr_id,
            filename=file.filename,
            extracted_text=extracted_text,
            metadata=metadata,
            status="success",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading EHR: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/text", response_model=EHRUploadResponse)
async def submit_text(input_data: EHRTextInput, db: Session = Depends(get_db)):
    """
    Submit clinical text directly (no file upload)
    - Accepts pasted text
    - Stores in database
    - Returns with generated ID
    """
    try:
        ehr_id = str(uuid.uuid4())
        ehr_record = models.EHRRecord(
            id=ehr_id,
            filename=input_data.filename,
            original_format="txt",
            extracted_text=input_data.text,
            file_size=len(input_data.text),
            processing_status="processed",
            doc_metadata={"source": "direct_input"},
        )
        db.add(ehr_record)
        db.commit()
        db.refresh(ehr_record)

        create_audit_log(
            db,
            ehr_id,
            action_type="upload",
            user_action="Submitted text input",
            filename=input_data.filename,
        )

        return EHRUploadResponse(
            ehr_id=ehr_id,
            filename=input_data.filename,
            extracted_text=input_data.text,
            metadata={"source": "direct_input"},
            status="success",
        )

    except Exception as e:
        logger.error(f"Error submitting text: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{ehr_id}", response_model=EHREntryResponse)
async def get_ehr(ehr_id: str, db: Session = Depends(get_db)):
    """
    Get EHR record by ID
    """
    ehr_record = (
        db.query(models.EHRRecord)
        .filter(models.EHRRecord.id == ehr_id)
        .first()
    )
    if not ehr_record:
        raise HTTPException(status_code=404, detail="EHR record not found")
    # Coerce doc_metadata to a JSON-serializable dict; SQLAlchemy JSON columns
    # may produce SQLAlchemy-specific types depending on the driver.
    from fastapi.encoders import jsonable_encoder

    metadata_obj = ehr_record.doc_metadata or {}
    try:
        metadata_serializable = jsonable_encoder(metadata_obj)
        if not isinstance(metadata_serializable, dict):
            metadata_serializable = {"value": metadata_serializable}
    except Exception:
        metadata_serializable = {}

    # Ensure upload_timestamp is present; fall back to current time if missing
    upload_ts = ehr_record.upload_timestamp or datetime.utcnow()

    # Map database fields to the response schema
    return EHREntryResponse(
        ehr_id=ehr_record.id,
        filename=ehr_record.filename,
        extracted_text=ehr_record.extracted_text,
        metadata=metadata_serializable,
        upload_timestamp=upload_ts,
        status=(ehr_record.processing_status or "unknown"),
    )


@router.get("/{ehr_id}/preprocess")
async def preprocess_ehr(ehr_id: str, db: Session = Depends(get_db)):
    """
    Preprocess EHR text - detect sections and entities
    """
    ehr_record = (
        db.query(models.EHRRecord)
        .filter(models.EHRRecord.id == ehr_id)
        .first()
    )
    if not ehr_record:
        raise HTTPException(status_code=404, detail="EHR record not found")

    try:
        result = await preprocessing_service.preprocess(
            ehr_record.extracted_text
        )
        return jsonable_encoder(result)
    except Exception as e:
        logger.error(f"Error preprocessing EHR: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
