import requests
import json
import sys

if len(sys.argv) < 3:
    print("Usage: python run_analyze_with_threshold.py <EHR_ID> <threshold>")
    sys.exit(1)

ehr_id = sys.argv[1]
threshold = float(sys.argv[2])

url = 'http://127.0.0.1:8000/coding/analyze'
payload = {
    'ehr_id': ehr_id,
    'confidence_threshold': threshold
}

resp = requests.post(url, json=payload, timeout=120)
print('STATUS:', resp.status_code)
try:
    print(json.dumps(resp.json(), indent=2))
except Exception:
    print(resp.text)
