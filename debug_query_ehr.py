from ..database.connection import SessionLocal
from ..database import models
from ..services.vector_db import get_vector_db_service

def main(ehr_id):
    db = SessionLocal()
    ehr = db.query(models.EHRRecord).filter(models.EHRRecord.id==ehr_id).first()
    if not ehr:
        print('EHR not found')
        return
    text = ehr.extracted_text
    print('EHR text length:', len(text))
    v = get_vector_db_service()
    print('Collection count:', v.get_collection_count('medical_codes'))
    try:
        res = v.query('medical_codes', text, n_results=10, where={'code_system':'ICD-10-CM'})
        print('documents:', len(res.get('documents', [])))
        for i, doc in enumerate(res.get('documents', [])):
            print('--- doc', i)
            print(doc[:200])
        print('metadatas count:', len(res.get('metadatas', [])))
        print('distances:', res.get('distances'))
    except Exception as e:
        import traceback; traceback.print_exc()

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print('Usage: python debug_query_ehr.py <ehr_id>')
    else:
        main(sys.argv[1])
