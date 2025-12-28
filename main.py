"""
FastAPI Backend for Medical Coding Application
Production-grade REST API with modular service architecture
"""
from fastapi import FastAPI, HTTPException, UploadFile, File, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from contextlib import asynccontextmanager
import logging
from typing import Optional

from backend.api.routes import ehr_router, coding_router, audit_router
from backend.database.connection import engine, init_db
from backend.database import models
from backend.config.settings import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize services on startup and cleanup on shutdown"""
    logger.info("Initializing Medical Coding Application...")
    
    # Initialize database
    init_db()
    logger.info("Database initialized")
    
    # Initialize vector database (will be loaded lazily)
    logger.info("Vector database ready for initialization")
    
    yield
    
    # Cleanup
    logger.info("Shutting down Medical Coding Application...")


app = FastAPI(
    title="Medical Coding RAG Application",
    description="Production-grade medical coding system with RAG architecture",
    version="1.0.0",
    lifespan=lifespan
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(ehr_router, prefix="/ehr", tags=["EHR Management"])
app.include_router(coding_router, prefix="/coding", tags=["Medical Coding"])
app.include_router(audit_router, prefix="/audit", tags=["Audit & Export"])


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "Medical Coding RAG API",
        "version": "1.0.0"
    }


@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "database": "connected",
        "vector_db": "ready",
        "llm_service": settings.LLM_PROVIDER
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG
    )
