from backend.services.vector_db import get_vector_db_service
from backend.services.embedding import get_embedding_service
from backend.config.settings import settings
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('seed')

# Recreate minimal sample codes (copy from scripts/init_vector_db.py)
from backend.scripts import init_vector_db as seed_module

if __name__ == '__main__':
    seed_module.initialize_vector_db()
