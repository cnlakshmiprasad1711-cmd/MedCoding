"""
Medical Coding Routes
Production-safe code analysis and confirmation endpoints
"""

from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
import logging
from datetime import datetime
from fastapi.encoders import jsonable_encoder

from .schemas import (
    CodingAnalyzeRequest,
    CodingAnalyzeResponse,
    CodingConfirmRequest,
    CodingConfirmResponse,
    CodeSuggestion,
)
from ..database import get_db, models
from ..services import get_retrieval_service, get_llm_service
from backend.config.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/analyze", response_model=CodingAnalyzeResponse)
async def analyze_codes(
    request: CodingAnalyzeRequest, db: Session = Depends(get_db)
):
    """
    Analyze clinical text and suggest medical codes safely
    """
    try:
        # Fetch EHR record
        ehr_record = (
            db.query(models.EHRRecord)
            .filter(models.EHRRecord.id == request.ehr_id)
            .first()
        )
        if not ehr_record:
            raise HTTPException(status_code=404, detail="EHR record not found")

        # Use provided text or extracted text
        clinical_text = request.text or ehr_record.extracted_text
        if not clinical_text:
            raise HTTPException(
                status_code=400, detail="No clinical text available"
            )

        logger.info(
            f"Analyzing EHR {request.ehr_id} with {len(clinical_text)} characters"
        )

        # Step 1: Retrieve relevant codes
        retrieval_service = get_retrieval_service()
        retrieved_results = await retrieval_service.retrieve_codes(
            query_text=clinical_text,
            code_systems=request.code_systems,
            top_k=settings.TOP_K_RETRIEVAL,
            confidence_threshold=0.0,
        )
        if not retrieved_results:
            raise HTTPException(
                status_code=404,
                detail="No relevant codes found. Vector DB may not be initialized.",
            )
        logger.info(f"Retrieved {len(retrieved_results)} potential codes")

        # Step 2: Prepare context for LLM
        retrieved_context = [
            {
                "code": r.code,
                "code_system": r.code_system,
                "description": r.description,
                "chapter": r.chapter,
                "category": r.category,
                "confidence": r.confidence,
                "excludes1": r.metadata.get("excludes1", []),
                "excludes2": r.metadata.get("excludes2", []),
            }
            for r in retrieved_results
        ]

        # Step 3: Use LLM to suggest codes
        llm_service = get_llm_service()
        llm_response = await llm_service.suggest_codes(
            clinical_text=clinical_text,
            retrieved_context=retrieved_context,
            temperature=0.1,
        )

        # Step 4: Separate high/low confidence
        high_confidence, low_confidence = [], []
        for code_dict in llm_response.suggested_codes:
            code_suggestion = CodeSuggestion(**code_dict)
            if code_suggestion.confidence >= request.confidence_threshold:
                high_confidence.append(code_suggestion)
            else:
                low_confidence.append(code_suggestion)

        # Step 5: Check rule violations
        rule_violations = {"excludes1": [], "excludes2": [], "warnings": []}
        if len(high_confidence) > 1:
            primary_code = high_confidence[0].code
            other_codes = [c.code for c in high_confidence[1:]]
            violations = await retrieval_service.check_code_rules(
                primary_code=primary_code,
                additional_codes=other_codes,
                code_system=high_confidence[0].code_system,
            )
            rule_violations.update(violations)

        # Step 6: Calculate average confidence
        all_codes = high_confidence + low_confidence
        avg_confidence = (
            sum(c.confidence for c in all_codes) / len(all_codes)
            if all_codes
            else 0.0
        )

        # Step 7: Store results in DB
        coding_result = models.CodingResult(
            ehr_id=request.ehr_id,
            retrieved_codes=jsonable_encoder([c.dict() for c in all_codes]),
            average_confidence=avg_confidence,
            low_confidence_count=len(low_confidence),
            rule_violations=rule_violations,
            llm_provider=llm_response.provider,
            llm_model=llm_response.model,
            processing_time_ms=llm_response.processing_time_ms,
            status="pending",
        )
        db.add(coding_result)
        db.commit()
        db.refresh(coding_result)

        # Audit log
        audit_log = models.AuditLog(
            ehr_id=request.ehr_id,
            coding_result_id=coding_result.id,
            action_type="analyze",
            user_action="Analyzed clinical text for coding",
            filename=ehr_record.filename,
            retrieved_codes_snapshot=jsonable_encoder(
                [c.dict() for c in all_codes]
            ),
        )
        db.add(audit_log)
        db.commit()

        return CodingAnalyzeResponse(
            ehr_id=request.ehr_id,
            suggested_codes=jsonable_encoder(
                [c.dict() for c in high_confidence]
            ),
            low_confidence_codes=jsonable_encoder(
                [c.dict() for c in low_confidence]
            ),
            rule_violations=rule_violations,
            average_confidence=avg_confidence,
            processing_time_ms=llm_response.processing_time_ms,
            llm_provider=llm_response.provider,
            llm_model=llm_response.model,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error analyzing codes: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/confirm", response_model=CodingConfirmResponse)
async def confirm_codes(
    request: CodingConfirmRequest, db: Session = Depends(get_db)
):
    """
    Confirm, edit, or reject suggested codes safely
    """
    try:
        ehr_record = (
            db.query(models.EHRRecord)
            .filter(models.EHRRecord.id == request.ehr_id)
            .first()
        )
        if not ehr_record:
            return {
                        "ehr_id": ehr_id,
                        "codes": results or [],
                        "message": "Analysis completed",
                        "confidence": max_score if results else 0.0
                    }

        # Get coding result
        coding_result = None
        if request.coding_result_id:
            coding_result = (
                db.query(models.CodingResult)
                .filter(models.CodingResult.id == request.coding_result_id)
                .first()
            )
        else:
            coding_result = (
                db.query(models.CodingResult)
                .filter(models.CodingResult.ehr_id == request.ehr_id)
                .order_by(models.CodingResult.analysis_timestamp.desc())
                .first()
            )

        if not coding_result:
            raise HTTPException(
                status_code=404, detail="Coding result not found"
            )

        confirmed_codes, rejected_codes, edited_codes = [], [], []

        for conf in request.confirmations:
            if conf.action == "confirm":
                confirmed_codes.append(conf.code)
            elif conf.action == "reject":
                rejected_codes.append(conf.code)
            elif conf.action == "edit":
                edited_codes.append(
                    {
                        "code": conf.code,
                        "edited_description": conf.edited_description,
                        "notes": conf.notes,
                    }
                )

        # Update coding result
        coding_result.confirmed_codes = confirmed_codes
        coding_result.rejected_codes = rejected_codes
        coding_result.edited_codes = jsonable_encoder(edited_codes)
        coding_result.confirmation_timestamp = datetime.utcnow()
        coding_result.user_id = request.user_id
        coding_result.status = "confirmed"

        db.commit()
        db.refresh(coding_result)

        # Audit log
        audit_log = models.AuditLog(
            ehr_id=request.ehr_id,
            coding_result_id=coding_result.id,
            action_type="confirm",
            user_action="Confirmed coding results",
            user_id=request.user_id,
            filename=ehr_record.filename,
            confirmed_codes_snapshot=confirmed_codes,
        )
        db.add(audit_log)
        db.commit()

        return CodingConfirmResponse(
            coding_result_id=coding_result.id,
            confirmed_count=len(confirmed_codes),
            rejected_count=len(rejected_codes),
            edited_count=len(edited_codes),
            status="success",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error confirming codes: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/results/{ehr_id}", response_model=list)
async def get_coding_results(ehr_id: str, db: Session = Depends(get_db)):
    """
    Get all coding results safely for an EHR record
    """
    results = (
        db.query(models.CodingResult)
        .filter(models.CodingResult.ehr_id == ehr_id)
        .order_by(models.CodingResult.analysis_timestamp.desc())
        .all()
    )

    if not results:
        raise HTTPException(status_code=404, detail="No coding results found")

    safe_results = []
    for r in results:
        safe_results.append(
            {
                "id": r.id,
                "ehr_id": r.ehr_id,
                "retrieved_codes": r.retrieved_codes,
                "confirmed_codes": r.confirmed_codes,
                "rejected_codes": r.rejected_codes,
                "edited_codes": r.edited_codes,
                "analysis_timestamp": r.analysis_timestamp,
                "confirmation_timestamp": r.confirmation_timestamp,
                "status": r.status,
                "average_confidence": r.average_confidence,
                "low_confidence_count": r.low_confidence_count,
            }
        )

    return jsonable_encoder(safe_results)
