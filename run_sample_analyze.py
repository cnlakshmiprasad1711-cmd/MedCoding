import json
import requests
from pathlib import Path

sample = Path(__file__).resolve().parents[1] / 'data' / 'sample_ehr_note.txt'
text = sample.read_text()

url = 'http://127.0.0.1:8000/coding/analyze'
resp = requests.post(url, json={'text': text}, timeout=60)
print('STATUS:', resp.status_code)
try:
    print(json.dumps(resp.json(), indent=2))
except Exception:
    print(resp.text)
