import requests
from pathlib import Path
base = 'http://127.0.0.1:8000'
text = (Path(__file__).resolve().parents[1] / 'data' / 'sample_ehr_note.txt').read_text(encoding='utf-8')
print('Posting text...')
resp = requests.post(f'{base}/ehr/text', json={'text': text, 'filename': 'sample_ehr_note.txt'}, timeout=30)
print('POST status', resp.status_code)
print(resp.json())
ehr_id = resp.json().get('ehr_id')
print('Calling preprocess for', ehr_id)
resp2 = requests.get(f'{base}/ehr/{ehr_id}/preprocess', timeout=30)
print('PREPROCESS status', resp2.status_code)
try:
    print(resp2.json())
except Exception:
    print(resp2.text)
