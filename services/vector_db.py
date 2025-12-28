"""
Vector Database Service
Manages vector storage and retrieval using ChromaDB
"""

import logging
from typing import List, Dict, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class VectorDatabaseService:
    """Service for vector database operations using ChromaDB"""

    def __init__(self, persist_directory: str = "./data/chroma_db"):
        """
        Initialize vector database

        Args:
            persist_directory: Directory to persist the database
        """
        # Resolve persist directory relative to the backend package root so
        # the vector DB uses the same persisted files regardless of the
        # current working directory used to start the process.
        try:
            p = Path(persist_directory)
            if not p.is_absolute():
                # backend/ is two levels up from this file
                project_root = Path(__file__).resolve().parents[2]
                p = (project_root / persist_directory).resolve()
        except Exception:
            p = Path(persist_directory).resolve()

        self.persist_directory = str(p)
        self.client = None
        self.collections = {}
        self._initialize_client()

    def _initialize_client(self):
        """Initialize ChromaDB client"""
        try:
            # Some versions of downstream packages expect `np.float_` which
            # was removed in NumPy 2.0. Provide a compatibility alias so
            # those packages (e.g., chromadb or its dependencies) can import
            # cleanly when running against NumPy 2.x.
            try:
                import numpy as _np

                if not hasattr(_np, "float_"):
                    _np.float_ = _np.float64
            except Exception:
                # If numpy isn't available yet, continue and let import errors surface
                pass

            import chromadb
            from chromadb.config import Settings

            Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(anonymized_telemetry=False),
            )
            logger.info(f"ChromaDB initialized at {self.persist_directory}")
        except ImportError:
            logger.error(
                "chromadb not installed. Install with: pip install chromadb"
            )
            self.client = None
        except Exception as e:
            logger.error(f"Error initializing ChromaDB: {e}")
            self.client = None

    def create_collection(self, name: str, metadata: Optional[Dict] = None):
        """
        Create or get a collection

        Args:
            name: Collection name
            metadata: Optional metadata
        """
        if self.client is None:
            raise RuntimeError("Vector database not initialized")

        try:
            collection = self.client.get_or_create_collection(
                name=name, metadata=metadata or {}
            )
            self.collections[name] = collection
            logger.info(f"Collection '{name}' ready")
            return collection
        except Exception as e:
            logger.error(f"Error creating collection: {e}")
            raise

    def add_documents(
        self,
        collection_name: str,
        documents: List[str],
        metadatas: List[Dict],
        ids: List[str],
    ):
        """
        Add documents to a collection

        Args:
            collection_name: Name of the collection
            documents: List of text documents
            metadatas: List of metadata dicts
            ids: List of unique IDs
        """
        if collection_name not in self.collections:
            self.create_collection(collection_name)

        collection = self.collections[collection_name]

        try:
            collection.add(documents=documents, metadatas=metadatas, ids=ids)
            logger.info(
                f"Added {len(documents)} documents to '{collection_name}'"
            )
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            raise

    def query(
        self,
        collection_name: str,
        query_text: str,
        n_results: int = 10,
        where: Optional[Dict] = None,
        where_document: Optional[Dict] = None,
    ) -> Dict:
        """
        Query the vector database

        Args:
            collection_name: Name of the collection
            query_text: Query text
            n_results: Number of results to return
            where: Metadata filter
            where_document: Document content filter

        Returns:
            Query results with documents, metadatas, and distances
        """
        # Ensure collection is available in this client instance. If another
        # process created the collection, fetch it via the client so we can
        # query it.
        if collection_name not in self.collections:
            try:
                collection = self.client.get_or_create_collection(
                    name=collection_name
                )
                self.collections[collection_name] = collection
            except Exception as e:
                logger.error(
                    f"Failed to get or create collection '{collection_name}': {e}"
                )
                raise ValueError(
                    f"Collection '{collection_name}' not found: {e}"
                )

        collection = self.collections[collection_name]

        try:
            results = collection.query(
                query_texts=[query_text],
                n_results=n_results,
                where=where,
                where_document=where_document,
            )

            return {
                "documents": (
                    results["documents"][0] if results["documents"] else []
                ),
                "metadatas": (
                    results["metadatas"][0] if results["metadatas"] else []
                ),
                "distances": (
                    results["distances"][0] if results["distances"] else []
                ),
                "ids": results["ids"][0] if results["ids"] else [],
            }
        except Exception as e:
            logger.error(f"Error querying collection: {e}")
            raise

    def get_collection_count(self, collection_name: str) -> int:
        """Get number of documents in a collection"""
        try:
            if collection_name not in self.collections:
                # Try to fetch existing collection from client
                coll = self.client.get_or_create_collection(
                    name=collection_name
                )
                self.collections[collection_name] = coll

            return int(self.collections[collection_name].count())
        except Exception as e:
            logger.error(f"Error getting collection count: {e}")
            return 0

    def delete_collection(self, collection_name: str):
        """Delete a collection"""
        if self.client is None:
            return

        try:
            self.client.delete_collection(name=collection_name)
            if collection_name in self.collections:
                del self.collections[collection_name]
            logger.info(f"Deleted collection '{collection_name}'")
        except Exception as e:
            logger.error(f"Error deleting collection: {e}")


# Singleton instance
vector_db_service = None


def get_vector_db_service(
    persist_directory: Optional[str] = None,
) -> VectorDatabaseService:
    """Get or create vector database service instance"""
    global vector_db_service
    if vector_db_service is None:
        from backend.config.settings import settings

        persist_dir = persist_directory or settings.CHROMA_PERSIST_DIR
        vector_db_service = VectorDatabaseService(persist_dir)
    return vector_db_service
