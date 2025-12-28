"""
Retrieval Service
Semantic search and code retrieval with metadata filtering and reranking
"""

import logging
from typing import List, Dict, Optional
from dataclasses import dataclass
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Represents a retrieval result"""

    code: str
    code_system: str
    description: str
    evidence: str
    distance: float
    confidence: float
    metadata: Dict
    chapter: Optional[str] = None
    category: Optional[str] = None


class RetrievalService:
    """Service for retrieving relevant medical codes"""

    def __init__(self, vector_db_service, embedding_service):
        """
        Initialize retrieval service

        Args:
            vector_db_service: Vector database service instance
            embedding_service: Embedding service instance
        """
        self.vector_db = vector_db_service
        self.embedding_service = embedding_service

    async def retrieve_codes(
        self,
        query_text: str,
        code_systems: Optional[List[str]] = None,
        top_k: int = 10,
        confidence_threshold: float = 0.75,
        metadata_filters: Optional[Dict] = None,
    ) -> List[RetrievalResult]:
        """
        Retrieve relevant medical codes

        Args:
            query_text: Clinical text to search
            code_systems: List of code systems to search (ICD-10-CM, CPT, HCPCS)
            top_k: Number of results to retrieve
            confidence_threshold: Minimum confidence score
            metadata_filters: Additional metadata filters

        Returns:
            List of RetrievalResult objects
        """
        code_systems = code_systems or ["ICD-10-CM", "CPT", "HCPCS"]
        all_results = []

        for system in code_systems:
            try:
                # Prepare metadata filter
                where_filter = {"code_system": system}
                if metadata_filters:
                    where_filter.update(metadata_filters)

                # Query vector database
                results = self.vector_db.query(
                    collection_name="medical_codes",
                    query_text=query_text,
                    n_results=top_k,
                    where=where_filter,
                )

                # Convert to RetrievalResult objects
                for i, doc in enumerate(results["documents"]):
                    metadata = results["metadatas"][i]
                    distance = results["distances"][i]

                    # Convert distance to confidence (0-1 scale)
                    # Lower distance = higher confidence
                    confidence = self._distance_to_confidence(distance)

                    if confidence >= confidence_threshold:
                        result = RetrievalResult(
                            code=metadata.get("code", ""),
                            code_system=metadata.get("code_system", system),
                            description=metadata.get("description", doc),
                            evidence=doc,
                            distance=distance,
                            confidence=confidence,
                            metadata=metadata,
                            chapter=metadata.get("chapter"),
                            category=metadata.get("category"),
                        )
                        all_results.append(result)

            except Exception as e:
                logger.error(f"Error retrieving codes from {system}: {e}")

        # Sort by confidence
        all_results.sort(key=lambda x: x.confidence, reverse=True)

        return all_results[:top_k]

    async def rerank_results(
        self, query_text: str, results: List[RetrievalResult], top_k: int = 5
    ) -> List[RetrievalResult]:
        """
        Rerank results using cross-encoder or advanced scoring

        Args:
            query_text: Original query
            results: Initial retrieval results
            top_k: Number of top results to return

        Returns:
            Reranked results
        """
        # For now, use a simple reranking based on text overlap
        # In production, use a cross-encoder model

        query_terms = set(query_text.lower().split())

        for result in results:
            desc_terms = set(result.description.lower().split())
            overlap = len(query_terms.intersection(desc_terms))

            # Boost confidence based on term overlap
            result.confidence = min(1.0, result.confidence + (overlap * 0.01))

        # Sort by adjusted confidence
        results.sort(key=lambda x: x.confidence, reverse=True)

        return results[:top_k]

    def _distance_to_confidence(self, distance: float) -> float:
        """
        Convert distance metric to confidence score

        Args:
            distance: Distance from query (lower is better)

        Returns:
            Confidence score (0-1, higher is better)
        """
        # ChromaDB uses L2 (Euclidean) distance by default
        # Convert to 0-1 scale where 0 distance = 1.0 confidence
        # Using exponential decay: confidence = e^(-distance)
        confidence = np.exp(-distance)
        return min(1.0, max(0.0, confidence))

    async def check_code_rules(
        self,
        primary_code: str,
        additional_codes: List[str],
        code_system: str = "ICD-10-CM",
    ) -> Dict:
        """
        Check for rule violations (Excludes1, Excludes2)

        Args:
            primary_code: Primary code to check
            additional_codes: Additional codes to check against
            code_system: Code system

        Returns:
            Dict with violations
        """
        violations = {
            "excludes1": [],  # Cannot be coded together
            "excludes2": [],  # Not included but can be coded separately
            "warnings": [],
        }

        try:
            # Query for the primary code's metadata
            results = self.vector_db.query(
                collection_name="medical_codes",
                query_text=primary_code,
                n_results=1,
                where={"code": primary_code, "code_system": code_system},
            )

            if results["metadatas"]:
                metadata = results["metadatas"][0]
                excludes1 = metadata.get("excludes1", [])
                excludes2 = metadata.get("excludes2", [])

                # Check for violations
                for code in additional_codes:
                    if code in excludes1:
                        violations["excludes1"].append(
                            {
                                "code": code,
                                "message": (
                                    f"{code} cannot be coded with {primary_code} "
                                    f"(Excludes1)"
                                ),
                            }
                        )
                    if code in excludes2:
                        violations["excludes2"].append(
                            {
                                "code": code,
                                "message": (
                                    f"{code} is not included in {primary_code} but"
                                    f" can be coded separately (Excludes2)"
                                ),
                            }
                        )

        except Exception as e:
            logger.error(f"Error checking code rules: {e}")
            violations["warnings"].append({
                "code": primary_code,
                "message": str(e)
            })

        return violations


# Factory function
def get_retrieval_service():
    """Get retrieval service instance"""
    from ..services.vector_db import get_vector_db_service
    from ..services.embedding import get_embedding_service

    vector_db = get_vector_db_service()
    embedding = get_embedding_service()

    return RetrievalService(vector_db, embedding)
