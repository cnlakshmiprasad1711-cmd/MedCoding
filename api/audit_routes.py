"""
Audit and Export Routes
Export audit logs and generate CSV reports
"""

from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
import logging
from datetime import datetime
import csv
import io
from typing import List

from .schemas import AuditExportResponse
from ..database import get_db, models

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/logs")
async def get_audit_logs(
    skip: int = 0, limit: int = 100, db: Session = Depends(get_db)
):
    """
    Get audit logs with pagination
    """
    logs = (
        db.query(models.AuditLog)
        .order_by(models.AuditLog.timestamp.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )

    return [
        {
            "id": log.id,
            "timestamp": log.timestamp,
            "action_type": log.action_type,
            "ehr_id": log.ehr_id,
            "coding_result_id": log.coding_result_id,
            "user_id": log.user_id,
            "user_action": log.user_action,
            "filename": log.filename,
        }
        for log in logs
    ]


def generate_csv_string(rows: List[List[str]], header: List[str]) -> str:
    """Helper to generate CSV string from rows"""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue()


@router.get("/export")
async def export_audit_csv(db: Session = Depends(get_db)):
    """
    Export coding results with EHR info as CSV
    """
    try:
        query = (
            db.query(models.CodingResult, models.EHRRecord)
            .join(
                models.EHRRecord,
                models.CodingResult.ehr_id == models.EHRRecord.id,
            )
            .all()
        )

        header = [
            "timestamp",
            "file_name",
            "ehr_id",
            "coding_result_id",
            "retrieved_codes",
            "confirmed_codes",
            "rejected_codes",
            "user_id",
            "status",
            "average_confidence",
            "llm_provider",
            "processing_time_ms",
        ]

        rows = []
        for coding_result, ehr_record in query:
            retrieved_codes = ", ".join(
                [
                    c.get("code", "")
                    for c in (coding_result.retrieved_codes or [])
                ]
            )
            confirmed_codes = ", ".join(coding_result.confirmed_codes or [])
            rejected_codes = ", ".join(coding_result.rejected_codes or [])

            rows.append(
                [
                    (
                        coding_result.analysis_timestamp.isoformat()
                        if coding_result.analysis_timestamp
                        else ""
                    ),
                    ehr_record.filename,
                    coding_result.ehr_id,
                    coding_result.id,
                    retrieved_codes,
                    confirmed_codes,
                    rejected_codes,
                    coding_result.user_id or "",
                    coding_result.status,
                    (
                        f"{coding_result.average_confidence:.3f}"
                        if coding_result.average_confidence
                        else ""
                    ),
                    coding_result.llm_provider or "",
                    coding_result.processing_time_ms or "",
                ]
            )

        csv_content = generate_csv_string(rows, header)
        filename = (
            f"medical_coding_audit_{datetime.utcnow():%Y%m%d_%H%M%S}.csv"
        )

        return StreamingResponse(
            iter([csv_content]),
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename={filename}"
            },
        )
    except Exception as e:
        logger.error(f"Error exporting audit CSV: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/export/detailed")
async def export_detailed_audit(db: Session = Depends(get_db)):
    """
    Export detailed audit with all metadata as JSON-formatted CSV
    """
    try:
        query = (
            db.query(models.AuditLog, models.EHRRecord, models.CodingResult)
            .outerjoin(
                models.EHRRecord, models.AuditLog.ehr_id == models.EHRRecord.id
            )
            .outerjoin(
                models.CodingResult,
                models.AuditLog.coding_result_id == models.CodingResult.id,
            )
            .order_by(models.AuditLog.timestamp.desc())
            .all()
        )

        header = [
            "audit_id",
            "timestamp",
            "action_type",
            "user_id",
            "user_action",
            "file_name",
            "ehr_id",
            "coding_result_id",
            "retrieved_codes_snapshot",
            "confirmed_codes_snapshot",
            "ip_address",
            "status",
        ]

        rows = []
        for audit_log, ehr_record, coding_result in query:
            rows.append(
                [
                    audit_log.id,
                    (
                        audit_log.timestamp.isoformat()
                        if audit_log.timestamp
                        else ""
                    ),
                    audit_log.action_type,
                    audit_log.user_id or "",
                    audit_log.user_action or "",
                    audit_log.filename
                    or (ehr_record.filename if ehr_record else ""),
                    audit_log.ehr_id or "",
                    audit_log.coding_result_id or "",
                    str(audit_log.retrieved_codes_snapshot or []),
                    str(audit_log.confirmed_codes_snapshot or []),
                    audit_log.ip_address or "",
                    coding_result.status if coding_result else "",
                ]
            )

        csv_content = generate_csv_string(rows, header)
        filename = f"detailed_audit_{datetime.utcnow():%Y%m%d_%H%M%S}.csv"

        return StreamingResponse(
            iter([csv_content]),
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename={filename}"
            },
        )

    except Exception as e:
        logger.error(f"Error exporting detailed audit: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats")
async def get_audit_stats(db: Session = Depends(get_db)):
    """
    Get audit statistics
    """
    try:
        from sqlalchemy import func

        total_records = db.query(models.EHRRecord).count()
        total_analyses = db.query(models.CodingResult).count()
        confirmed_analyses = (
            db.query(models.CodingResult)
            .filter(models.CodingResult.status == "confirmed")
            .count()
        )
        pending_analyses = (
            db.query(models.CodingResult)
            .filter(models.CodingResult.status == "pending")
            .count()
        )
        avg_confidence = (
            db.query(func.avg(models.CodingResult.average_confidence)).scalar()
            or 0.0
        )
        total_audit_logs = db.query(models.AuditLog).count()

        return {
            "total_ehr_records": total_records,
            "total_analyses": total_analyses,
            "confirmed_analyses": confirmed_analyses,
            "pending_analyses": pending_analyses,
            "average_confidence": round(avg_confidence, 3),
            "total_audit_logs": total_audit_logs,
        }
    except Exception as e:
        logger.error(f"Error getting audit stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))
