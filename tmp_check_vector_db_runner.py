from backend.services.vector_db import get_vector_db_service

v = get_vector_db_service()
print('persist_dir:', v.persist_directory)
print('collections:', list(v.collections.keys()))
try:
    count = v.get_collection_count('medical_codes')
    print('medical_codes count:', count)
    res = v.query('medical_codes', 'heartburn reflux dysphagia', n_results=5, where={'code_system':'ICD-10-CM'})
    print('query docs:', res.get('documents'))
    print('metadatas:', res.get('metadatas'))
    print('distances:', res.get('distances'))
except Exception as e:
    import traceback; traceback.print_exc()
