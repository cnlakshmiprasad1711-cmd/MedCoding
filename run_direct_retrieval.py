import asyncio
from ..database.connection import SessionLocal
from ..database import models
from ..services.retrieval import get_retrieval_service

def main(ehr_id):
    db = SessionLocal()
    ehr = db.query(models.EHRRecord).filter(models.EHRRecord.id==ehr_id).first()
    if not ehr:
        print('EHR not found')
        return

    text = ehr.extracted_text
    print('Text length:', len(text))

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    svc = get_retrieval_service()
    results = loop.run_until_complete(svc.retrieve_codes(query_text=text, code_systems=['ICD-10-CM'], top_k=10, confidence_threshold=0.5))
    print('Retrieved:', len(results))
    for r in results:
        print(r.code, r.description, r.confidence)

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print('Usage: python run_direct_retrieval.py <ehr_id>')
    else:
        main(sys.argv[1])
