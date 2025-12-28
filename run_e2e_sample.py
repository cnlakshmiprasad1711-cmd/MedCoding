import json
import requests
from pathlib import Path

sample = Path(__file__).resolve().parents[1] / 'data' / 'sample_ehr_note.txt'
text = sample.read_text()

base = 'http://127.0.0.1:8000'

print('Submitting text to /ehr/text...')
resp = requests.post(f'{base}/ehr/text', json={'text': text, 'filename': 'sample_ehr_note.txt'}, timeout=30)
print('UPLOAD STATUS', resp.status_code)
print(json.dumps(resp.json(), indent=2))

ehr_id = resp.json().get('ehr_id')
print('EHR_ID:', ehr_id)

print('Requesting /coding/analyze...')
resp2 = requests.post(f'{base}/coding/analyze', json={'ehr_id': ehr_id}, timeout=120)
print('ANALYZE STATUS', resp2.status_code)
try:
    print(json.dumps(resp2.json(), indent=2))
except Exception:
    print(resp2.text)
