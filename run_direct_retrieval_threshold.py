import asyncio
from ..database.connection import SessionLocal
from ..database import models
from ..services.retrieval import get_retrieval_service

def main(ehr_id, threshold=0.0):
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
    results = loop.run_until_complete(svc.retrieve_codes(query_text=text, code_systems=['ICD-10-CM','CPT','HCPCS'], top_k=20, confidence_threshold=threshold))
    print('Retrieved count:', len(results))
    for r in results:
        print(f"{r.code} | {r.code_system} | distance={r.distance:.4f} | confidence={r.confidence:.4f} | desc={r.description}")

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print('Usage: python run_direct_retrieval_threshold.py <ehr_id> [threshold]')
    else:
        ehr_id = sys.argv[1]
        threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
        main(ehr_id, threshold)
