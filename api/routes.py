from .ehr_routes import router as ehr_router
from .coding_routes import router as coding_router
from .audit_routes import router as audit_router

__all__ = ["ehr_router", "coding_router", "audit_router"]
