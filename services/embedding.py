"""
Embedding Service
Generates embeddings for medical text using sentence transformers
"""

import logging
from typing import List, Optional
import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating text embeddings"""

    def __init__(
        self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        """
        Initialize embedding service

        Args:
            model_name: Name of the sentence transformer model
        """
        self.model_name = model_name
        self.model = None
        self._initialize_model()

    def _initialize_model(self):
        """Lazily initialize the embedding model"""
        try:
            from sentence_transformers import SentenceTransformer

            logger.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded successfully")
        except ImportError:
            logger.error(
                "sentence-transformers not installed. Install with: pip install sentence-transformers"
            )
            self.model = None
        except Exception as e:
            logger.error(f"Error loading embedding model: {e}")
            self.model = None

    def embed_text(self, text: str) -> Optional[np.ndarray]:
        """
        Generate embedding for a single text

        Args:
            text: Input text

        Returns:
            Embedding vector as numpy array
        """
        if self.model is None:
            raise RuntimeError("Embedding model not initialized")

        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            return None

    def embed_batch(
        self, texts: List[str], batch_size: int = 32
    ) -> Optional[np.ndarray]:
        """
        Generate embeddings for multiple texts

        Args:
            texts: List of input texts
            batch_size: Batch size for encoding

        Returns:
            Array of embeddings
        """
        if self.model is None:
            raise RuntimeError("Embedding model not initialized")

        try:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=True,
            )
            return embeddings
        except Exception as e:
            logger.error(f"Error generating batch embeddings: {e}")
            return None

    def get_dimension(self) -> int:
        """Get embedding dimension"""
        if self.model is None:
            return 384  # Default dimension
        return self.model.get_sentence_embedding_dimension()


# Singleton instance - will be initialized with config settings
embedding_service = None


def get_embedding_service(
    model_name: Optional[str] = None,
) -> EmbeddingService:
    """Get or create embedding service instance"""
    global embedding_service
    if embedding_service is None:
        from backend.config.settings import settings

        model = model_name or settings.EMBEDDING_MODEL
        embedding_service = EmbeddingService(model)
    return embedding_service
